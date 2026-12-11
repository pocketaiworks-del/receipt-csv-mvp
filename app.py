import io
import json
import re
import time
from typing import List, Literal

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from google.genai.errors import APIError
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

# HEIC対応（環境により未導入でもアプリが落ちないようにする）
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIC_SUPPORTED = True
except ImportError:
    HEIC_SUPPORTED = False

# ==============================================================================
# 定数・設定（モデル候補・思考レベル・上限はここで一元管理）
# ==============================================================================
# (モデル名, thinking_level) の順で試行。503/429/404時は次候補へ自動切替
MODEL_PROFILES = {
    "高速モード（推奨：Flash-Lite優先）": [
        ("gemini-3.5-flash-lite", "MINIMAL"),
        ("gemini-3.6-flash", "LOW"),
        ("gemini-3.8-flash", "LOW"),
    ],
    "標準モード（精度比較用：Flash優先）": [
        ("gemini-3.6-flash", "LOW"),
        ("gemini-3.8-flash", "LOW"),
        ("gemini-3.5-flash-lite", "LOW"),
    ],
}

MAX_FILES = 20
MAX_FILE_SIZE_MB = 10
MAX_IMAGE_LONG_EDGE = 1400  # 可読性と処理速度の両立
JPEG_QUALITY = 80
MAX_TRANSACTIONS_PER_FILE = 30
INVOICE_PATTERN = re.compile(r"^T\d{13}$")

ACCOUNT_TITLES = [
    "通信費",
    "消耗品費",
    "旅費交通費",
    "接待交際費",
    "会議費",
    "広告宣伝費",
    "支払手数料",
    "新聞図書費",
    "水道光熱費",
    "地代家賃",
    "外注費",
    "雑費",
    "その他（要確認）",
]

TAX_RATES = ["10%", "8%", "混在", "不明"]
PAYMENT_METHODS = ["現金", "クレジットカード", "電子マネー", "銀行振込", "不明"]


# ==============================================================================
# 構造化出力用スキーマ（1ファイル＝取引の配列JSON）
# ==============================================================================
class Transaction(BaseModel):
    date: str = Field(description="取引日（YYYY/MM/DD形式）。不明なら空文字")
    vendor: str = Field(description="支払先・店舗・企業名。不明なら空文字")
    description: str = Field(
        description="品目・摘要の要約（「〜として」等の末尾表現は除く。例：サーバー利用料 10月分）。不明なら空文字"
    )
    amount: int | None = Field(description="税込金額（カンマなしの整数）。不明ならnull")
    tax_rate: Literal["10%", "8%", "混在", "不明"] = Field(description="税率区分")
    payment_method: Literal["現金", "クレジットカード", "電子マネー", "銀行振込", "不明"] = Field(
        description="支払方法"
    )
    invoice_no: str = Field(description="適格請求書発行事業者登録番号（T+13桁）。記載なし・不明なら空文字")
    account_title: Literal[
        "通信費",
        "消耗品費",
        "旅費交通費",
        "接待交際費",
        "会議費",
        "広告宣伝費",
        "支払手数料",
        "新聞図書費",
        "水道光熱費",
        "地代家賃",
        "外注費",
        "雑費",
        "その他（要確認）",
    ] = Field(description="最も適切な勘定科目")


class ExtractionResult(BaseModel):
    transactions: List[Transaction] = Field(
        description=f"抽出された取引のリスト（最大{MAX_TRANSACTIONS_PER_FILE}件）"
    )


SYSTEM_PROMPT = f"""
あなたは日本の確定申告・経費精算に精通した経理アシスタントです。
アップロードされた領収書、請求書、EC購入履歴やクレジットカード明細のスクリーンショットから、
経費となる取引情報をJSON形式で正確に抽出してください。

【厳守ルール】
1. 1つの画像に複数の取引が含まれる場合（明細スクショ等）は、すべて配列として抽出する（最大{MAX_TRANSACTIONS_PER_FILE}件）。
2. スクリーンショットのUI要素（時刻、バッテリー残量、ブラウザメニュー、広告、関連商品など）は無視し、決済・購入の確定情報のみを抽出する。
3. 読み取れない・記載がない項目は絶対に推測や捏造をせず、空文字（""）または「不明」、金額は null を返す。
4. 税込金額はカンマや円記号を含まない整数で返す。
5. インボイス登録番号は「T」＋13桁の半角数字のみを抽出する。不鮮明な場合は空文字にする。
6. 勘定科目は指定された13種類の中から最も近いものを選ぶ。判断できない場合は「その他（要確認）」とする。
7. 摘要（description）は但し書きの「〜として」「〜代として」等の末尾表現を省き、簡潔な内容のみを返す（例：「飲食代（打ち合わせ）として」→「飲食代（打ち合わせ）」）。
""".strip()


# ==============================================================================
# ヘルパー関数
# ==============================================================================
def prepare_part(uploaded_file) -> tuple[types.Part, float]:
    """ファイルをGemini API送信用のPartへ変換し、前処理秒数も返す"""
    t0 = time.perf_counter()
    file_bytes = uploaded_file.getvalue()
    ext = uploaded_file.name.lower().split(".")[-1]

    if ext == "pdf":
        part = types.Part.from_bytes(data=file_bytes, mime_type="application/pdf")
        return part, time.perf_counter() - t0

    if ext in ("heic", "heif") and not HEIC_SUPPORTED:
        raise ValueError("この環境ではHEIC形式に対応していません。JPGに変換してアップロードしてください。")

    img = Image.open(io.BytesIO(file_bytes))
    img = ImageOps.exif_transpose(img)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    img.thumbnail((MAX_IMAGE_LONG_EDGE, MAX_IMAGE_LONG_EDGE))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)
    part = types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")
    return part, time.perf_counter() - t0


def build_generate_config(thinking_level: str | None) -> types.GenerateContentConfig:
    """思考レベル付きのGenerateContentConfigを構築（未対応SDKでも落ちないよう保護）"""
    kwargs = {
        "system_instruction": SYSTEM_PROMPT,
        "response_mime_type": "application/json",
        "response_schema": ExtractionResult,
        "temperature": 0.0,
    }
    if thinking_level:
        try:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level)
        except Exception:
            pass
    return types.GenerateContentConfig(**kwargs)


def call_gemini_with_fallback(
    client: genai.Client,
    part: types.Part,
    candidates: list[tuple[str, str]],
) -> tuple[ExtractionResult, str, float, str]:
    """モデル自動フォールバック＋計測ログ付きAPI呼び出し"""
    last_error_msg = "AI解析中にAPIエラーが発生しました。"
    trace_logs: list[str] = []
    t_api_total_start = time.perf_counter()

    for model_name, thinking_level in candidates:
        json_retried = False
        active_thinking = thinking_level

        for attempt in range(2):
            t_call = time.perf_counter()
            try:
                config = build_generate_config(active_thinking)
                response = client.models.generate_content(
                    model=model_name,
                    contents=[part, "このファイルから取引情報を抽出してください。"],
                    config=config,
                )
                elapsed_call = time.perf_counter() - t_call
                parsed = ExtractionResult.model_validate_json(response.text)
                trace_logs.append(f"{model_name}({active_thinking or 'default'}): OK {elapsed_call:.1f}s")
                total_api_sec = time.perf_counter() - t_api_total_start
                return (
                    parsed,
                    f"{model_name} [{active_thinking or 'default'}]",
                    total_api_sec,
                    " → ".join(trace_logs),
                )

            except APIError as e:
                elapsed_call = time.perf_counter() - t_call
                code = getattr(e, "code", None)
                msg = getattr(e, "message", "") or str(e)

                # thinking_level 非対応による400のみ、thinking_configを外して再試行
                if code == 400 and active_thinking and "thinking" in msg.lower():
                    trace_logs.append(f"{model_name}: thinking非対応(400)→解除再試行")
                    active_thinking = None
                    continue

                if code in (400, 401, 403):
                    raise PermissionError(f"APIキーまたはリクエストエラー（HTTP {code}）: {msg[:120]}")

                if code in (429, 503):
                    trace_logs.append(f"{model_name}: HTTP {code} ({elapsed_call:.1f}s)")
                    last_error_msg = (
                        f"GoogleのAIサーバーが混雑または制限中です（HTTP {code}）。時間をおいて再実行してください。"
                    )
                    if attempt == 0:
                        time.sleep(1.5)
                        continue
                    break  # 次の候補モデルへフォールバック

                if code == 404:
                    trace_logs.append(f"{model_name}: HTTP 404 ({elapsed_call:.1f}s)")
                    last_error_msg = f"モデル（{model_name}）が利用できませんでした（HTTP 404）。"
                    break

                trace_logs.append(f"{model_name}: HTTP {code} ({elapsed_call:.1f}s)")
                last_error_msg = f"AI解析中にAPIエラーが発生しました（HTTP {code}: {msg[:120]}）"
                break

            except (json.JSONDecodeError, ValueError):
                elapsed_call = time.perf_counter() - t_call
                trace_logs.append(f"{model_name}: JSON不正 ({elapsed_call:.1f}s)")
                if not json_retried:
                    json_retried = True
                    continue
                last_error_msg = "AIの出力形式を解析できませんでした。"
                break

    raise RuntimeError(f"{last_error_msg} | 試行履歴: {' → '.join(trace_logs)}")


def validate_and_build_rows(result: ExtractionResult, filename: str) -> tuple[list[dict], bool]:
    """抽出結果のバリデーション・表記整形と要確認フラグ付与"""
    rows = []
    file_needs_review = False

    for tx in result.transactions[:MAX_TRANSACTIONS_PER_FILE]:
        needs_review = False

        # 摘要の末尾「として」を除去して整形
        description = re.sub(r"\s*として$", "", (tx.description or "").strip()).strip()

        # インボイス番号チェック
        invoice_no = (tx.invoice_no or "").strip()
        if invoice_no and not INVOICE_PATTERN.match(invoice_no):
            invoice_no = ""
            needs_review = True

        # 必須項目の欠損チェック
        if not tx.date or not tx.vendor or tx.amount is None:
            needs_review = True

        # 8%/10%混在（按分・分割記帳が必要）または科目未確定は要確認にする
        if tx.tax_rate == "混在" or tx.account_title == "その他（要確認）":
            needs_review = True

        if needs_review:
            file_needs_review = True

        rows.append(
            {
                "日付": tx.date,
                "支払先": tx.vendor,
                "摘要": description,
                "税込金額": tx.amount if tx.amount is not None else 0,
                "税率区分": tx.tax_rate,
                "支払方法": tx.payment_method,
                "インボイス番号": invoice_no,
                "勘定科目": tx.account_title,
                "要確認フラグ": needs_review,
                "元ファイル名": filename,
            }
        )

    return rows, file_needs_review


# ==============================================================================
# Streamlit UI
# ==============================================================================
st.set_page_config(page_title="領収書・スクショ一括CSV化ツール", layout="wide")
st.title("領収書・スクショ一括CSV化ツール")
st.caption("紙レシート写真・PDF請求書・EC/クレカ明細スクショをまとめて読み取り、会計用CSVに変換します。")

# --- サイドバー：BYOK設定＆データ取り扱い表記 ---
with st.sidebar:
    st.header("1. Gemini APIキー設定")
    api_key = st.text_input(
        "Gemini APIキー",
        type="password",
        placeholder="AIza...",
        help="入力したキーはアプリに保存されません。",
    )
    st.markdown("[APIキーの取得方法はこちら（Google AI Studio）](https://aistudio.google.com/apikey)")

    key_tier = st.radio(
        "使用するAPIキーの種類（自己申告）",
        options=["無料枠", "有料枠（従量課金）"],
        index=0,
        help="アプリ側ではAPIキーが無料枠か有料枠かを自動判別できません。",
    )
    if key_tier == "無料枠":
        st.warning(
            "**無料枠を選択中です。**\n\n"
            "無料枠のAPIキーでは、送信された画像がGoogleのAI学習や品質改善に利用される可能性があります。"
            "個人情報・社名を含む本番領収書の処理には、学習利用がオフになる**有料枠APIキー**の利用を推奨します。"
        )

    with st.expander("詳細設定（解析モード）", expanded=False):
        selected_profile = st.radio(
            "解析モデル設定",
            options=list(MODEL_PROFILES.keys()),
            index=0,
            label_visibility="collapsed",
        )

    st.divider()
    st.markdown("**データの取り扱いについて**")
    st.caption(
        "本アプリは、アップロードされた画像およびAPIキーを保存する仕組みを持ちません。"
        "ただし、画像の内容はAI解析のためGoogle Gemini APIに送信されます。"
    )

# --- メインエリア：ファイルアップロード＆同意チェック ---
allowed_types = ["pdf", "jpg", "jpeg", "png", "webp"] + (["heic", "heif"] if HEIC_SUPPORTED else [])
uploaded_files = st.file_uploader(
    f"領収書・請求書・スクショをアップロード（最大{MAX_FILES}ファイル / 1ファイル最大{MAX_FILE_SIZE_MB}MB）",
    type=allowed_types,
    accept_multiple_files=True,
)
if not HEIC_SUPPORTED:
    st.caption("※現在の環境ではHEIC非対応のため、iPhone写真はJPGに変換してアップロードしてください。")

st.subheader("2. 利用前の確認（必須）")
agree_learning = st.checkbox(
    "無料枠のAPIキーでは、画像がGoogleの学習等に利用される可能性があることを理解しました"
)
agree_mask = st.checkbox("クレジットカード番号等の機密情報は黒塗り済みです")

can_run = bool(api_key and uploaded_files and agree_learning and agree_mask)
run_button = st.button("解析開始", type="primary", disabled=not can_run)

# --- 解析実行 ---
if run_button:
    if len(uploaded_files) > MAX_FILES:
        st.error(f"1回に処理できるのは最大{MAX_FILES}ファイルまでです。ファイル数を減らしてください。")
    else:
        client = genai.Client(api_key=api_key.strip())
        candidates = MODEL_PROFILES[selected_profile]
        all_rows: list[dict] = []
        status_logs: list[dict] = []

        t_batch_start = time.perf_counter()
        progress = st.progress(0, text="解析を開始しています...")
        total = len(uploaded_files)

        for idx, f in enumerate(uploaded_files, start=1):
            progress.progress(idx / total, text=f"解析中 ({idx}/{total}): {f.name}")
            t_file_start = time.perf_counter()

            # ファイルサイズ上限チェック
            if f.size > MAX_FILE_SIZE_MB * 1024 * 1024:
                status_logs.append(
                    {
                        "ファイル名": f.name,
                        "ステータス": "失敗",
                        "合計(秒)": 0.0,
                        "内訳(前処理/API)": "-",
                        "採用モデル": "-",
                        "詳細・試行履歴": f"サイズ上限（{MAX_FILE_SIZE_MB}MB）超過",
                    }
                )
                continue

            try:
                part, prep_sec = prepare_part(f)
                result, used_model, api_sec, trace = call_gemini_with_fallback(client, part, candidates)
                rows, needs_review = validate_and_build_rows(result, f.name)
                total_sec = time.perf_counter() - t_file_start

                if not rows:
                    status_logs.append(
                        {
                            "ファイル名": f.name,
                            "ステータス": "要確認",
                            "合計(秒)": round(total_sec, 2),
                            "内訳(前処理/API)": f"{prep_sec:.2f}s / {api_sec:.2f}s",
                            "採用モデル": used_model,
                            "詳細・試行履歴": f"取引なし | {trace}",
                        }
                    )
                else:
                    all_rows.extend(rows)
                    st_label = "要確認" if needs_review else "成功"
                    status_logs.append(
                        {
                            "ファイル名": f.name,
                            "ステータス": st_label,
                            "合計(秒)": round(total_sec, 2),
                            "内訳(前処理/API)": f"{prep_sec:.2f}s / {api_sec:.2f}s",
                            "採用モデル": used_model,
                            "詳細・試行履歴": f"{len(rows)}件抽出 | {trace}",
                        }
                    )

            except PermissionError as e:
                total_sec = time.perf_counter() - t_file_start
                status_logs.append(
                    {
                        "ファイル名": f.name,
                        "ステータス": "失敗",
                        "合計(秒)": round(total_sec, 2),
                        "内訳(前処理/API)": "-",
                        "採用モデル": "-",
                        "詳細・試行履歴": str(e),
                    }
                )
                st.error(str(e))
                break  # キー不正は残りも失敗するため中断
            except (ValueError, RuntimeError) as e:
                total_sec = time.perf_counter() - t_file_start
                status_logs.append(
                    {
                        "ファイル名": f.name,
                        "ステータス": "失敗",
                        "合計(秒)": round(total_sec, 2),
                        "内訳(前処理/API)": "-",
                        "採用モデル": "-",
                        "詳細・試行履歴": str(e),
                    }
                )
            except Exception:
                total_sec = time.perf_counter() - t_file_start
                status_logs.append(
                    {
                        "ファイル名": f.name,
                        "ステータス": "失敗",
                        "合計(秒)": round(total_sec, 2),
                        "内訳(前処理/API)": "-",
                        "採用モデル": "-",
                        "詳細・試行履歴": "ファイルの読み込みに失敗しました",
                    }
                )

        progress.empty()
        st.session_state["batch_elapsed"] = time.perf_counter() - t_batch_start
        st.session_state["status_logs"] = status_logs
        st.session_state["df_result"] = pd.DataFrame(all_rows)

# --- 結果サマリー・プレビュー編集・CSVダウンロード ---
if "status_logs" in st.session_state:
    st.subheader("3. 抽出結果サマリー")
    batch_sec = st.session_state.get("batch_elapsed", 0.0)
    df_res = st.session_state.get("df_result", pd.DataFrame())
    logs = st.session_state["status_logs"]

    total_tx = len(df_res)
    total_amount = int(df_res["税込金額"].sum()) if not df_res.empty and "税込金額" in df_res else 0
    review_count = int(df_res["要確認フラグ"].sum()) if not df_res.empty and "要確認フラグ" in df_res else 0
    has_error = any(item["ステータス"] == "失敗" for item in logs)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("合計処理時間", f"{batch_sec:.1f} 秒")
    col2.metric("抽出取引数", f"{total_tx} 件")
    col3.metric("税込合計金額", f"¥{total_amount:,}")
    col4.metric("要確認", f"{review_count} 件")

    with st.expander(f"ファイル別 処理詳細ログ（{len(logs)}ファイル）", expanded=has_error):
        st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)

if "df_result" in st.session_state and not st.session_state["df_result"].empty:
    st.subheader("4. 抽出結果プレビュー（表上で直接修正可能）")
    edited_df = st.data_editor(
        st.session_state["df_result"],
        use_container_width=True,
        num_rows="dynamic",
        column_config={
            "税込金額": st.column_config.NumberColumn("税込金額", format="%d"),
            "税率区分": st.column_config.SelectboxColumn("税率区分", options=TAX_RATES),
            "支払方法": st.column_config.SelectboxColumn("支払方法", options=PAYMENT_METHODS),
            "勘定科目": st.column_config.SelectboxColumn("勘定科目", options=ACCOUNT_TITLES),
            "要確認フラグ": st.column_config.CheckboxColumn("要確認"),
        },
    )

    csv_bytes = edited_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="会計用CSVをダウンロード（UTF-8 BOM付き）",
        data=csv_bytes,
        file_name="receipts_extracted.csv",
        mime="text/csv",
        type="primary",
    )

# --- フッター：税務上の免責事項 ---
st.divider()
st.caption(
    "【免責事項】本ツールの出力は帳簿作成の補助であり、領収書等の原本・電子データの保存義務（電子帳簿保存法等）を"
    "代替するものではありません。保存・申告内容および経費計上の判断は、ご自身の責任で確認してください。"
)