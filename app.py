"""
Ứng dụng Web Dự báo Điểm chuẩn & Tư vấn Xét tuyển Trường Đại học Mỏ - Địa chất (HUMG) 2026
(Phiên bản đầy đủ 53 ngành/chương trình đào tạo: 48 ngành Đại trà + 5 chương trình Kỹ sư tài năng STEM,
tích hợp Chỉ tiêu tuyển sinh & 40 mã tổ hợp xét tuyển A00..X27, D78).

Hỗ trợ chạy linh hoạt không phụ thuộc cứng:
1. Chạy trực tiếp bằng Python chuẩn (Built-in WSGI + Jinja2):
       python app.py
   Sau đó mở trình duyệt tại: http://127.0.0.1:8050

2. Hoặc chạy bằng Streamlit (nếu cài đặt streamlit):
       streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.parse import parse_qs
from wsgiref.simple_server import make_server

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing import PROCESSED_DIR, run_full_data_processing
from src.predictor import recommend_majors_for_student, train_evaluate_and_forecast

SUBJECT_FIELDS: list[tuple[str, str]] = [
    ("TOAN", "Toán học"),
    ("VA", "Ngữ văn"),
    ("NN", "Ngoại ngữ"),
    ("LI", "Vật lí"),
    ("HO", "Hóa học"),
    ("SI", "Sinh học"),
    ("SU", "Lịch sử"),
    ("DI", "Địa lí"),
    ("KTPL", "GDKT & Pháp luật"),
    ("TI", "Tin học"),
    ("CNCN", "Công nghệ CN"),
    ("CNNN", "Công nghệ NN"),
]

BONUS_OPTIONS: list[tuple[float, str]] = [
    (0.0, "0.00 điểm (KV3 - Không ưu tiên)"),
    (0.25, "+0.25 điểm (Khu vực 2 - KV2)"),
    (0.5, "+0.50 điểm (Khu vực 2 Nông thôn - KV2-NT)"),
    (0.75, "+0.75 điểm (Khu vực 1 - KV1)"),
    (1.75, "+1.75 điểm (KV1 + Đối tượng ưu tiên 05..07)"),
    (2.75, "+2.75 điểm (KV1 + Đối tượng ưu tiên 01..04)"),
]

MODEL_OPTIONS: list[tuple[str, str, str]] = [
    (
        "huber",
        "Huber_Quota_Residual",
        "Huber Quota Residual (Tốt nhất Test 2026 – MAE 1.302đ, R² = 0.63)",
    ),
    (
        "ensemble",
        "Optimal_Quota_Ensemble",
        "Optimal Quota Ensemble (Tốt nhất CV 2023–2025 – MAE 1.389đ, tối ưu ngành Tài năng)",
    ),
]


def ensure_artifacts_ready() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Đảm bảo dữ liệu dự báo 2026 (có đủ cột pred_huber_2026 & pred_ensemble_2026) đã sẵn sàng."""
    forecast_file = PROCESSED_DIR / "forecast_humg_2026.csv"
    metrics_file = PROCESSED_DIR / "model_comparison_metrics.csv"
    need_rebuild = not (forecast_file.exists() and metrics_file.exists())
    if not need_rebuild:
        cols = pd.read_csv(forecast_file, nrows=1).columns
        if "pred_huber_2026" not in cols or "pred_ensemble_2026" not in cols:
            need_rebuild = True
    if need_rebuild:
        print("[Init] Đang đồng bộ dữ liệu 53 ngành và cập nhật dự báo hai chế độ mô hình...")
        splits = run_full_data_processing()
        train_evaluate_and_forecast(splits)
    return pd.read_csv(forecast_file), pd.read_csv(metrics_file)


def _resolve_model_meta(metrics_df: pd.DataFrame, forecast_df: pd.DataFrame, model_choice: str) -> dict[str, str]:
    choice = model_choice if model_choice in ("huber", "ensemble") else "huber"
    target_model = "Huber_Quota_Residual" if choice == "huber" else "Optimal_Quota_Ensemble"
    display_title = "Huber Quota Residual" if choice == "huber" else "Optimal Quota Ensemble"
    pred_col = "pred_huber_2026" if choice == "huber" else "pred_ensemble_2026"

    matched = metrics_df.loc[metrics_df["Model"] == target_model]
    mrow = matched.iloc[0] if not matched.empty else metrics_df.iloc[0]

    n_total = len(forecast_df)
    if pred_col in forecast_df.columns and "actual_2026_score" in forecast_df.columns:
        within_10 = int(((forecast_df[pred_col] - forecast_df["actual_2026_score"]).abs() <= 1.0).sum())
    else:
        within_10 = int(round(float(mrow["Test_Acc_1.0_pct"]) * n_total / 100.0))

    return {
        "model_choice": choice,
        "model_code": target_model,
        "model_display_name": display_title,
        "pred_col": pred_col,
        "cv_mae": f"{float(mrow['CV_MAE']):.3f}",
        "test_mae": f"{float(mrow['Test_MAE']):.3f}",
        "test_mae_48": f"{float(mrow.get('Test_MAE_48_Established', mrow['Test_MAE'])):.3f}",
        "test_r2": f"{float(mrow['Test_R2']):.4f}",
        "acc_10": f"{100.0 * within_10 / max(n_total, 1):.1f}",
        "within_10_count": str(within_10),
        "total_majors": str(n_total),
    }


def build_page_context(form_data: dict[str, str]) -> dict[str, object]:
    forecast_df, metrics_df = ensure_artifacts_ready()

    if not form_data:
        form_values = {"TOAN": "8.25", "VA": "7.50", "LI": "8.00", "TI": "8.50"}
        priority_bonus = 0.25
        group_filter = "ALL"
        model_choice = "huber"
    else:
        form_values = {code: form_data.get(code, "").strip() for code, _ in SUBJECT_FIELDS}
        try:
            priority_bonus = float(form_data.get("priority_bonus", "0.0"))
        except ValueError:
            priority_bonus = 0.0
        group_filter = form_data.get("group_filter", "ALL")
        model_choice = form_data.get("model_choice", "huber").strip().lower()
        if model_choice not in ("huber", "ensemble"):
            model_choice = "huber"

    parsed_scores: dict[str, float | None] = {}
    for code, val_str in form_values.items():
        if val_str != "":
            try:
                parsed_scores[code] = float(val_str)
            except ValueError:
                parsed_scores[code] = None

    meta = _resolve_model_meta(metrics_df, forecast_df, model_choice)
    advice = recommend_majors_for_student(
        subject_scores=parsed_scores,
        priority_bonus=priority_bonus,
        group_filter=group_filter,
        model_choice=meta["model_choice"],
    )

    pred_col = meta["pred_col"]
    forecasts_view = forecast_df.copy()
    if pred_col in forecasts_view.columns:
        forecasts_view["active_pred_2026"] = forecasts_view[pred_col]
    else:
        forecasts_view["active_pred_2026"] = forecasts_view["pred_2026_rounded_005"]
    forecasts_view["active_change_vs_2025"] = (
        forecasts_view["active_pred_2026"] - forecasts_view["lag1_score"]
    ).round(2)
    forecasts_view["program_label"] = forecasts_view["program_type"].map(
        {"talent": "Kỹ sư Tài năng", "standard": "Đại trà"}
    ).fillna("Đại trà")

    return {
        "subject_fields": SUBJECT_FIELDS,
        "bonus_options": BONUS_OPTIONS,
        "model_options": [(k, lbl) for k, _, lbl in MODEL_OPTIONS],
        "form_values": form_values,
        "priority_bonus": priority_bonus,
        "group_filter": group_filter,
        "model_choice": meta["model_choice"],
        "model_display_name": meta["model_display_name"],
        "cv_mae": meta["cv_mae"],
        "test_mae": meta["test_mae"],
        "test_mae_48": meta["test_mae_48"],
        "test_r2": meta["test_r2"],
        "acc_10": meta["acc_10"],
        "within_10_count": meta["within_10_count"],
        "total_majors": meta["total_majors"],
        "total_quota_2026": f"{int(forecast_df['chi_tieu'].sum()):,}".replace(",", "."),
        "groups": advice["groups"],
        "combos": advice["combos"],
        "recommendations": advice["recommendations"],
        "all_forecasts": forecasts_view.to_dict(orient="records"),
    }


def create_wsgi_app():
    """Tạo ứng dụng chuẩn WSGI render trực tiếp `templates/index.html`."""
    env = Environment(
        loader=FileSystemLoader(str(PROJECT_ROOT / "templates")),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("index.html")

    def application(environ, start_response):
        path = environ.get("PATH_INFO", "/")
        method = environ.get("REQUEST_METHOD", "GET").upper()

        if path == "/api/forecast":
            forecast_df, metrics_df = ensure_artifacts_ready()
            payload = json.dumps(
                {
                    "total_majors": len(forecast_df),
                    "models_summary": metrics_df.head(5).to_dict(orient="records"),
                    "forecasts": forecast_df.to_dict(orient="records"),
                },
                ensure_ascii=False,
            ).encode("utf-8")
            start_response("200 OK", [("Content-Type", "application/json; charset=utf-8")])
            return [payload]

        form_dict: dict[str, str] = {}
        if method == "POST":
            try:
                length = int(environ.get("CONTENT_LENGTH") or 0)
            except ValueError:
                length = 0
            body = environ["wsgi.input"].read(length).decode("utf-8", errors="replace")
            parsed = parse_qs(body, keep_blank_values=True)
            form_dict = {k: v[0] for k, v in parsed.items() if v}

        ctx = build_page_context(form_dict)
        html_bytes = template.render(**ctx).encode("utf-8")
        start_response("200 OK", [("Content-Type", "text/html; charset=utf-8")])
        return [html_bytes]

    return application


def _running_inside_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx  # type: ignore
        return get_script_run_ctx() is not None
    except Exception:
        return False


def run_streamlit_ui() -> None:
    import streamlit as st  # type: ignore

    st.set_page_config(page_title="Dự báo Điểm chuẩn HUMG 2026 (53 Ngành)", layout="wide")
    st.title("Hệ thống Dự báo Điểm chuẩn & Tư vấn Xét tuyển HUMG 2026 (53 Ngành/Chương trình)")
    forecast_df, metrics_df = ensure_artifacts_ready()

    with st.sidebar:
        st.header("Cấu hình Mô hình & Điểm thi 2026")
        m_map = {k: lbl for k, _, lbl in MODEL_OPTIONS}
        m_choice = st.selectbox("Chế độ Mô hình Dự báo", list(m_map.keys()), format_func=lambda k: m_map[k])
        scores: dict[str, float | None] = {}
        defaults = {"TOAN": 8.25, "VA": 7.50, "LI": 8.00, "TI": 8.50}
        for code, label in SUBJECT_FIELDS:
            val = st.text_input(f"{label} ({code})", value=str(defaults.get(code, "")))
            scores[code] = float(val) if val.strip() else None
        bonus = st.selectbox("Điểm ưu tiên gốc", [b[0] for b in BONUS_OPTIONS], format_func=lambda x: dict(BONUS_OPTIONS)[x])

    meta = _resolve_model_meta(metrics_df, forecast_df, m_choice)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mô hình Đang chọn", meta["model_display_name"])
    c2.metric("Sai số Test MAE (2026 - 53 ngành)", f"{meta['test_mae']}đ (R²={meta['test_r2']})")
    c3.metric("Ngành sai số ≤ ±1.0đ", f"{meta['within_10_count']}/{meta['total_majors']} ngành ({meta['acc_10']}%)")
    c4.metric("Tổng Chỉ tiêu HUMG 2026", f"{int(forecast_df['chi_tieu'].sum()):,} SV")

    advice = recommend_majors_for_student(scores, priority_bonus=bonus, model_choice=m_choice)
    if advice["recommendations"]:
        st.subheader("Gợi ý Ngành & Xác suất Trúng tuyển HUMG 2026")
        st.dataframe(pd.DataFrame(advice["recommendations"]), use_container_width=True)
    st.subheader(f"Bảng Dự báo Điểm chuẩn Toàn bộ {len(forecast_df)} Ngành/Chương trình HUMG 2026")
    st.dataframe(forecast_df, use_container_width=True)


if _running_inside_streamlit():
    run_streamlit_ui()
elif __name__ == "__main__":
    fc_df, _ = ensure_artifacts_ready()
    host, port = "127.0.0.1", 8050
    app = create_wsgi_app()
    print("=" * 76)
    print(f" Web App Dự báo Điểm chuẩn HUMG 2026 ({len(fc_df)} ngành) đang chạy tại: http://{host}:{port}")
    print(f" API JSON bảng dự báo {len(fc_df)} ngành: http://{host}:{port}/api/forecast")
    print(" Nhấn Ctrl+C để dừng server.")
    print("=" * 76)
    with make_server(host, port, app) as httpd:
        httpd.serve_forever()
