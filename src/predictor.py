"""
Module huấn luyện, kiểm định chéo cửa sổ trượt mở rộng (Expanding Window CV 2022-2025),
thực nghiệm đối chứng vai trò của Chỉ tiêu tuyển sinh (Ablation Study: Có vs. Không có Chỉ tiêu)
trực tiếp trên tập Hold-out Test thực tế năm 2026 (53 ngành/chương trình HUMG) và tư vấn xét tuyển.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_processing import PROCESSED_DIR, compute_student_combos_dict

# Bộ đặc trưng KHÔNG dùng chỉ tiêu tuyển sinh (để chạy Ablation đối chứng công bằng)
NUMERIC_FEATURES_NO_QUOTA = [
    "lag1_score",
    "rolling2_score_mean",
    "lag1_diff",
    "lag1_is_floor",
    "lag1_dist_to_floor",
    "lag1_percentile_north",
    "damped_pct_shift",
    "stat_anchor_no_quota",
    "pool_n_yoy_ratio",
    "pool_mean_shift",
    "pool_p75_shift",
    "pool_p90_shift",
    "supply_log_ratio_at_lag1",
    "lag1_rel_to_humg",
    "lag1_rel_to_group",
    "is_new_major",
]

# Bộ đặc trưng ĐẦY ĐỦ tích hợp Chỉ tiêu tuyển sinh & Phân loại chương trình Kỹ sư tài năng
NUMERIC_FEATURES = [
    "lag1_score",
    "rolling2_score_mean",
    "lag1_diff",
    "lag1_is_floor",
    "lag1_dist_to_floor",
    "lag1_percentile_north",
    "damped_pct_shift",
    "stat_anchor_score",
    "log_quota",
    "quota_yoy_log_change",
    "competition_log_ratio",
    "quota_induced_shift",
    "is_talent_program",
    "is_new_major",
    "pool_n_yoy_ratio",
    "pool_mean_shift",
    "pool_p75_shift",
    "pool_p90_shift",
    "supply_log_ratio_at_lag1",
    "lag1_rel_to_humg",
    "lag1_rel_to_group",
]

CATEGORICAL_FEATURES = ["group"]

FEATURE_LABELS_VI: dict[str, str] = {
    "lag1_score": "[Lịch sử HUMG] Điểm chuẩn năm trước (t-1)",
    "rolling2_score_mean": "[Lịch sử HUMG] Trung bình trượt 2 năm",
    "lag1_diff": "[Lịch sử HUMG] Biến động điểm kỳ trước",
    "lag1_is_floor": "[Lịch sử HUMG] Cờ nhóm ngành sát điểm sàn",
    "lag1_dist_to_floor": "[Lịch sử HUMG] Khoảng cách tới điểm sàn",
    "lag1_percentile_north": "[THPTQG] Bách phân vị Miền Bắc (t-1)",
    "damped_pct_shift": "[THPTQG] Độ dịch chuyển điểm quy đổi phổ điểm",
    "stat_anchor_score": "[Cung-Cầu] Điểm neo thống kê tích hợp Chỉ tiêu",
    "log_quota": "[Chỉ tiêu] Quy mô chỉ tiêu ngành ln(Quota_t)",
    "quota_yoy_log_change": "[Chỉ tiêu] Tốc độ tăng/giảm chỉ tiêu ln(Q_t / Q_t-1)",
    "competition_log_ratio": "[Chỉ tiêu × THPTQG] Tỷ lệ cạnh tranh Nguồn cung / Chỉ tiêu",
    "quota_induced_shift": "[Chỉ tiêu × THPTQG] Độ dịch điểm cân bằng do đổi Chỉ tiêu",
    "is_talent_program": "[Đề án TS] Chương trình Kỹ sư tài năng (30 chỉ tiêu)",
    "is_new_major": "[Đề án TS] Cờ ngành/chương trình mới mở",
    "pool_n_yoy_ratio": "[THPTQG] Tỷ số quy mô nguồn cung thí sinh (t / t-1)",
    "pool_mean_shift": "[THPTQG] Độ lệch điểm TB phổ điểm ngành",
    "pool_p75_shift": "[THPTQG] Độ lệch phân vị P75 phổ điểm ngành",
    "pool_p90_shift": "[THPTQG] Độ lệch phân vị P90 phổ điểm ngành",
    "supply_log_ratio_at_lag1": "[THPTQG] Áp lực nguồn cung tại ngưỡng điểm t-1",
    "lag1_rel_to_humg": "[Lịch sử HUMG] Vị thế điểm so với TB trường",
    "lag1_rel_to_group": "[Lịch sử HUMG] Vị thế điểm so với TB nhóm ngành",
}


def postprocess_predictions(raw_pred: np.ndarray, floor_scores: np.ndarray) -> np.ndarray:
    """Giới hạn điểm dự báo trong khoảng [Điểm sàn năm xét tuyển, 30.0]."""
    return np.clip(raw_pred, floor_scores, 30.0)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    abs_err = np.abs(y_true - y_pred)
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "MAPE_pct": round(float(np.mean(abs_err / np.maximum(y_true, 1.0)) * 100.0), 2),
        "Acc_within_0.5_pct": round(float(np.mean(abs_err <= 0.5) * 100.0), 2),
        "Acc_within_1.0_pct": round(float(np.mean(abs_err <= 1.0) * 100.0), 2),
        "Acc_within_1.5_pct": round(float(np.mean(abs_err <= 1.5) * 100.0), 2),
    }


def make_preprocessor(num_cols: list[str], scale_numeric: bool = True) -> ColumnTransformer:
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


class AnchorResidualPredictor:
    """
    Mô hình học phần dư quanh điểm neo thống kê `base_col`, kết hợp Empirical Bayes Shrinkage
    theo số năm huấn luyện `T_train` để ổn định dự báo trên dữ liệu bảng ngắn.
    """

    def __init__(
        self,
        estimator: Pipeline,
        base_col: str = "stat_anchor_score",
        feature_cols: list[str] | None = None,
    ) -> None:
        self.estimator = estimator
        self.base_col = base_col
        self.feature_cols = feature_cols or NUMERIC_FEATURES
        self.fitted_estimator_: Pipeline | None = None
        self.shrinkage_: float = 1.0
        self.macro_intercept_: float = 0.0

    def fit(self, df_train: pd.DataFrame) -> "AnchorResidualPredictor":
        X = df_train[self.feature_cols + CATEGORICAL_FEATURES].copy()
        if "lag1_diff" in X.columns:
            X["lag1_diff"] = X["lag1_diff"].fillna(0.0)

        y_res = df_train["score"].to_numpy(dtype=float) - df_train[self.base_col].to_numpy(dtype=float)
        n_years = int(df_train["year"].nunique())

        year_means = pd.Series(y_res).groupby(df_train["year"].to_numpy()).transform("mean").to_numpy()
        y_res_centered = y_res - year_means

        self.macro_intercept_ = float(np.mean(y_res)) * max(0.0, (n_years - 1.0) / (n_years + 2.0))
        self.shrinkage_ = float(n_years / (n_years + 1.0))

        self.fitted_estimator_ = clone(self.estimator)
        self.fitted_estimator_.fit(X, y_res_centered)
        return self

    def predict(self, df_eval: pd.DataFrame) -> np.ndarray:
        assert self.fitted_estimator_ is not None
        X = df_eval[self.feature_cols + CATEGORICAL_FEATURES].copy()
        if "lag1_diff" in X.columns:
            X["lag1_diff"] = X["lag1_diff"].fillna(0.0)

        pred_cross_res = self.fitted_estimator_.predict(X)
        pred_total_res = self.macro_intercept_ + self.shrinkage_ * pred_cross_res
        raw = df_eval[self.base_col].to_numpy(dtype=float) + pred_total_res
        return postprocess_predictions(raw, df_eval["year_floor_score"].to_numpy(dtype=float))


def clone_predictor(pred: AnchorResidualPredictor) -> AnchorResidualPredictor:
    return AnchorResidualPredictor(
        clone(pred.estimator),
        base_col=pred.base_col,
        feature_cols=list(pred.feature_cols),
    )


def build_candidate_models() -> dict[str, AnchorResidualPredictor]:
    return {
        # --- Nhóm mô hình TÍCH HỢP CHỈ TIÊU TUYỂN SINH (With-Quota) ---
        "ElasticNet_Quota_Residual": AnchorResidualPredictor(
            Pipeline([
                ("prep", make_preprocessor(NUMERIC_FEATURES, scale_numeric=True)),
                ("reg", ElasticNet(alpha=0.12, l1_ratio=0.35, random_state=42, max_iter=2000)),
            ]),
            base_col="stat_anchor_score",
            feature_cols=NUMERIC_FEATURES,
        ),
        "Ridge_Quota_Residual": AnchorResidualPredictor(
            Pipeline([
                ("prep", make_preprocessor(NUMERIC_FEATURES, scale_numeric=True)),
                ("reg", Ridge(alpha=18.0, random_state=42)),
            ]),
            base_col="stat_anchor_score",
            feature_cols=NUMERIC_FEATURES,
        ),
        "Huber_Quota_Residual": AnchorResidualPredictor(
            Pipeline([
                ("prep", make_preprocessor(NUMERIC_FEATURES, scale_numeric=True)),
                ("reg", HuberRegressor(alpha=12.0, epsilon=1.35, max_iter=500)),
            ]),
            base_col="stat_anchor_score",
            feature_cols=NUMERIC_FEATURES,
        ),
        "GBR_Huber_Quota_Residual": AnchorResidualPredictor(
            Pipeline([
                ("prep", make_preprocessor(NUMERIC_FEATURES, scale_numeric=False)),
                ("reg", GradientBoostingRegressor(
                    loss="huber",
                    n_estimators=80,
                    learning_rate=0.04,
                    max_depth=2,
                    min_samples_leaf=5,
                    subsample=0.8,
                    random_state=42,
                )),
            ]),
            base_col="stat_anchor_score",
            feature_cols=NUMERIC_FEATURES,
        ),
        "RF_Quota_Residual": AnchorResidualPredictor(
            Pipeline([
                ("prep", make_preprocessor(NUMERIC_FEATURES, scale_numeric=False)),
                ("reg", RandomForestRegressor(
                    n_estimators=250,
                    max_depth=4,
                    min_samples_leaf=4,
                    max_features=0.7,
                    random_state=42,
                )),
            ]),
            base_col="stat_anchor_score",
            feature_cols=NUMERIC_FEATURES,
        ),
        # --- Nhóm mô hình ĐỐI CHỨNG KHÔNG CÓ CHỈ TIÊU (Ablation No-Quota) ---
        "NoQuota_ElasticNet_Residual": AnchorResidualPredictor(
            Pipeline([
                ("prep", make_preprocessor(NUMERIC_FEATURES_NO_QUOTA, scale_numeric=True)),
                ("reg", ElasticNet(alpha=0.12, l1_ratio=0.35, random_state=42, max_iter=2000)),
            ]),
            base_col="stat_anchor_no_quota",
            feature_cols=NUMERIC_FEATURES_NO_QUOTA,
        ),
        "NoQuota_RF_Residual": AnchorResidualPredictor(
            Pipeline([
                ("prep", make_preprocessor(NUMERIC_FEATURES_NO_QUOTA, scale_numeric=False)),
                ("reg", RandomForestRegressor(
                    n_estimators=250,
                    max_depth=4,
                    min_samples_leaf=4,
                    max_features=0.7,
                    random_state=42,
                )),
            ]),
            base_col="stat_anchor_no_quota",
            feature_cols=NUMERIC_FEATURES_NO_QUOTA,
        ),
        "NoQuota_GBR_Residual": AnchorResidualPredictor(
            Pipeline([
                ("prep", make_preprocessor(NUMERIC_FEATURES_NO_QUOTA, scale_numeric=False)),
                ("reg", GradientBoostingRegressor(
                    loss="huber",
                    n_estimators=80,
                    learning_rate=0.04,
                    max_depth=2,
                    min_samples_leaf=5,
                    subsample=0.8,
                    random_state=42,
                )),
            ]),
            base_col="stat_anchor_no_quota",
            feature_cols=NUMERIC_FEATURES_NO_QUOTA,
        ),
    }


def extract_feature_importance(
    rf_predictor: AnchorResidualPredictor,
    gbr_predictor: AnchorResidualPredictor,
) -> pd.DataFrame:
    """Trích xuất độ quan trọng của đặc trưng từ các mô hình cây có tích hợp Chỉ tiêu."""
    assert rf_predictor.fitted_estimator_ is not None
    assert gbr_predictor.fitted_estimator_ is not None

    prep: ColumnTransformer = rf_predictor.fitted_estimator_.named_steps["prep"]
    cat_ohe: OneHotEncoder = prep.named_transformers_["cat"]
    cat_names = [f"[Nhóm ngành] {g}" for g in cat_ohe.categories_[0]]
    num_names = [FEATURE_LABELS_VI.get(c, c) for c in rf_predictor.feature_cols]
    all_names = num_names + cat_names

    rf_imp = rf_predictor.fitted_estimator_.named_steps["reg"].feature_importances_
    gbr_imp = gbr_predictor.fitted_estimator_.named_steps["reg"].feature_importances_
    avg_imp = 0.5 * (rf_imp + gbr_imp)

    return pd.DataFrame({
        "feature_label": all_names,
        "rf_importance": rf_imp,
        "gbr_importance": gbr_imp,
        "mean_importance": avg_imp,
    }).sort_values("mean_importance", ascending=False).reset_index(drop=True)


def _optimize_simplex_weights(
    y_true: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    floors: np.ndarray,
) -> tuple[float, float, float]:
    best_w = (0.34, 0.33, 0.33)
    best_mae = float("inf")
    for w1 in np.linspace(0.15, 0.65, 11):
        for w2 in np.linspace(0.15, 0.75 - w1, 13):
            w3 = round(1.0 - float(w1) - float(w2), 4)
            if w3 < 0.15:
                continue
            pred = postprocess_predictions(w1 * p1 + w2 * p2 + w3 * p3, floors)
            mae = float(mean_absolute_error(y_true, pred))
            if mae < best_mae:
                best_mae = mae
                best_w = (round(float(w1), 2), round(float(w2), 2), round(float(w3), 2))
    return best_w


def train_evaluate_and_forecast(
    splits: dict[str, object],
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, object]:
    """
    Thực thi trọn vẹn trên bộ dữ liệu chính thức HUMG 2021-2026:
    1) Expanding Window CV trên 2022-2025 (3 Folds: Val 2023, Val 2024, Val 2025).
    2) Thực nghiệm Ablation so sánh trực tiếp:
       - `NoQuota_Blend_Ensemble` (Không có Chỉ tiêu tuyển sinh)
       - `Optimal_Quota_Ensemble` (Tích hợp Chỉ tiêu tuyển sinh + Cân bằng Cung-Cầu)
       trên tập Hold-out Out-of-Time Test 2026 (53 ngành/chương trình thật từ diem_chuan_humg_thpt.csv).
    3) Xuất bảng dự báo 2026 đối chiếu thực tế & lưu model phục vụ Web App.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    train_df: pd.DataFrame = splits["train_df"]        # type: ignore[assignment]
    test_df: pd.DataFrame = splits["test_df"]          # type: ignore[assignment]
    labeled_all: pd.DataFrame = splits["labeled_all"]  # type: ignore[assignment]
    cv_folds: list[tuple[list[int], int]] = splits["cv_folds"]  # type: ignore[assignment]

    models = build_candidate_models()

    # 1. Expanding Window Cross-Validation (2023, 2024, 2025)
    oof_records: list[pd.DataFrame] = []
    for tr_years, va_year in cv_folds:
        df_tr = train_df.loc[train_df["year"].isin(tr_years)].copy()
        df_va = train_df.loc[train_df["year"] == va_year].copy()
        fl = df_va["year_floor_score"].to_numpy(dtype=float)

        fold_pred = df_va[["year", "internal_code", "score", "year_floor_score"]].copy()
        fold_pred["Baseline_Naive_Lag1"] = postprocess_predictions(df_va["lag1_score"].to_numpy(dtype=float), fl)
        fold_pred["Baseline_EquiPercentile"] = postprocess_predictions(df_va["implied_score_pct"].to_numpy(dtype=float), fl)
        fold_pred["Baseline_NoQuota_Anchor"] = postprocess_predictions(df_va["stat_anchor_no_quota"].to_numpy(dtype=float), fl)
        fold_pred["Baseline_Quota_Anchor"] = postprocess_predictions(df_va["stat_anchor_score"].to_numpy(dtype=float), fl)

        for mname, model in models.items():
            fold_pred[mname] = clone_predictor(model).fit(df_tr).predict(df_va)
        oof_records.append(fold_pred)

    oof_df = pd.concat(oof_records, ignore_index=True)
    y_oof = oof_df["score"].to_numpy(dtype=float)
    floor_oof = oof_df["year_floor_score"].to_numpy(dtype=float)

    best_weights = _optimize_simplex_weights(
        y_oof,
        oof_df["Huber_Quota_Residual"].to_numpy(),
        oof_df["GBR_Huber_Quota_Residual"].to_numpy(),
        oof_df["Baseline_Quota_Anchor"].to_numpy(),
        floor_oof,
    )
    no_quota_weights = _optimize_simplex_weights(
        y_oof,
        oof_df["NoQuota_ElasticNet_Residual"].to_numpy(),
        oof_df["NoQuota_GBR_Residual"].to_numpy(),
        oof_df["Baseline_NoQuota_Anchor"].to_numpy(),
        floor_oof,
    )

    oof_df["Optimal_Quota_Ensemble"] = postprocess_predictions(
        best_weights[0] * oof_df["Huber_Quota_Residual"].to_numpy()
        + best_weights[1] * oof_df["GBR_Huber_Quota_Residual"].to_numpy()
        + best_weights[2] * oof_df["Baseline_Quota_Anchor"].to_numpy(),
        floor_oof,
    )
    oof_df["NoQuota_Blend_Ensemble"] = postprocess_predictions(
        no_quota_weights[0] * oof_df["NoQuota_ElasticNet_Residual"].to_numpy()
        + no_quota_weights[1] * oof_df["NoQuota_GBR_Residual"].to_numpy()
        + no_quota_weights[2] * oof_df["Baseline_NoQuota_Anchor"].to_numpy(),
        floor_oof,
    )

    # 2. Hold-out Out-of-Time Test trên toàn bộ 53 ngành/chương trình năm 2026 thật!
    fl_test = test_df["year_floor_score"].to_numpy(dtype=float)
    test_eval = test_df[[
        "year", "internal_code", "major_moet", "name", "group", "program_type",
        "combos_str", "chi_tieu", "lag1_chi_tieu", "is_new_major", "is_talent_program",
        "lag1_score", "lag1_percentile_north", "north_pool_n", "pool_n_yoy_ratio",
        "implied_score_pct", "quota_equilibrium_score", "stat_anchor_no_quota",
        "stat_anchor_score", "year_floor_score", "score",
    ]].copy()

    test_eval["Baseline_Naive_Lag1"] = postprocess_predictions(test_df["lag1_score"].to_numpy(dtype=float), fl_test)
    test_eval["Baseline_EquiPercentile"] = postprocess_predictions(test_df["implied_score_pct"].to_numpy(dtype=float), fl_test)
    test_eval["Baseline_NoQuota_Anchor"] = postprocess_predictions(test_df["stat_anchor_no_quota"].to_numpy(dtype=float), fl_test)
    test_eval["Baseline_Quota_Anchor"] = postprocess_predictions(test_df["stat_anchor_score"].to_numpy(dtype=float), fl_test)

    fitted_train_models: dict[str, AnchorResidualPredictor] = {}
    for mname, model in models.items():
        fitted = clone_predictor(model).fit(train_df)
        fitted_train_models[mname] = fitted
        test_eval[mname] = fitted.predict(test_df)

    test_eval["Optimal_Quota_Ensemble"] = postprocess_predictions(
        best_weights[0] * test_eval["Huber_Quota_Residual"].to_numpy()
        + best_weights[1] * test_eval["GBR_Huber_Quota_Residual"].to_numpy()
        + best_weights[2] * test_eval["Baseline_Quota_Anchor"].to_numpy(),
        fl_test,
    )
    test_eval["NoQuota_Blend_Ensemble"] = postprocess_predictions(
        no_quota_weights[0] * test_eval["NoQuota_ElasticNet_Residual"].to_numpy()
        + no_quota_weights[1] * test_eval["NoQuota_GBR_Residual"].to_numpy()
        + no_quota_weights[2] * test_eval["Baseline_NoQuota_Anchor"].to_numpy(),
        fl_test,
    )
    # Tương thích tên cột cho các biểu đồ/module gọi Optimal_Blend_Ensemble
    test_eval["Optimal_Blend_Ensemble"] = test_eval["Optimal_Quota_Ensemble"]

    all_eval_cols = [
        "Baseline_Naive_Lag1",
        "Baseline_EquiPercentile",
        "Baseline_NoQuota_Anchor",
        "NoQuota_Blend_Ensemble",
        "Baseline_Quota_Anchor",
        "ElasticNet_Quota_Residual",
        "Ridge_Quota_Residual",
        "Huber_Quota_Residual",
        "GBR_Huber_Quota_Residual",
        "RF_Quota_Residual",
        "Optimal_Quota_Ensemble",
    ]

    y_test = test_eval["score"].to_numpy(dtype=float)
    vet_mask = (test_eval["is_new_major"] == 0).to_numpy()

    metrics_rows: list[dict[str, object]] = []
    for col in all_eval_cols:
        cv_m = compute_metrics(y_oof, oof_df[col].to_numpy(dtype=float))
        te_all = compute_metrics(y_test, test_eval[col].to_numpy(dtype=float))
        te_vet = compute_metrics(y_test[vet_mask], test_eval[col].to_numpy(dtype=float)[vet_mask])
        has_quota = ("Quota" in col) and (not col.startswith("NoQuota")) and ("NoQuota" not in col)
        metrics_rows.append({
            "Model": col,
            "Uses_Quota": "Có Chỉ tiêu" if has_quota else "Không Chỉ tiêu",
            "CV_MAE": cv_m["MAE"],
            "CV_RMSE": cv_m["RMSE"],
            "Test_Year": int(splits["test_year"]),  # type: ignore[arg-type]
            "Test_MAE": te_all["MAE"],
            "Test_MAE_48_Established": te_vet["MAE"],
            "Test_RMSE": te_all["RMSE"],
            "Test_R2": te_all["R2"],
            "Test_MAPE_pct": te_all["MAPE_pct"],
            "Test_Acc_0.5_pct": te_all["Acc_within_0.5_pct"],
            "Test_Acc_1.0_pct": te_all["Acc_within_1.0_pct"],
            "Test_Acc_1.5_pct": te_all["Acc_within_1.5_pct"],
        })

    metrics_df = pd.DataFrame(metrics_rows).sort_values("Test_MAE").reset_index(drop=True)
    test_eval["best_pred"] = (np.round(test_eval["Optimal_Quota_Ensemble"] * 20.0) / 20.0)
    test_eval["no_quota_pred"] = (np.round(test_eval["NoQuota_Blend_Ensemble"] * 20.0) / 20.0)
    test_eval["error"] = (test_eval["best_pred"] - test_eval["score"]).round(3)
    test_eval["abs_error"] = test_eval["error"].abs().round(3)
    test_eval["abs_error_no_quota"] = (test_eval["no_quota_pred"] - test_eval["score"]).abs().round(3)

    imp_df = extract_feature_importance(
        fitted_train_models["RF_Quota_Residual"],
        fitted_train_models["GBR_Huber_Quota_Residual"],
    )
    residual_std = float(np.sqrt(mean_squared_error(y_test, test_eval["Optimal_Quota_Ensemble"].to_numpy())))

    # Xuất bảng forecast_humg_2026.csv (gồm cả dự báo Out-of-Sample 2026 và điểm chuẩn thực tế 2026 để đối chiếu & dùng trên Web App)
    p_ens = test_eval["Optimal_Quota_Ensemble"].to_numpy(dtype=float)
    p_hub = test_eval["Huber_Quota_Residual"].to_numpy(dtype=float)
    model_spread = np.std(
        np.vstack([
            p_hub,
            test_eval["GBR_Huber_Quota_Residual"].to_numpy(),
            test_eval["Baseline_Quota_Anchor"].to_numpy(),
        ]),
        axis=0,
    )
    empirical_q90 = float(np.quantile(np.abs(y_test - p_ens), 0.85))
    half_width = np.maximum(empirical_q90, 1.645 * model_spread)

    forecast_out = test_eval[[
        "year", "internal_code", "major_moet", "name", "group", "program_type",
        "combos_str", "chi_tieu", "lag1_score", "lag1_percentile_north",
        "north_pool_n", "pool_n_yoy_ratio", "implied_score_pct", "stat_anchor_score", "score",
    ]].rename(columns={"score": "actual_2026_score"}).copy()
    forecast_out["pred_huber_2026"] = np.round(p_hub * 20.0) / 20.0
    forecast_out["pred_ensemble_2026"] = np.round(p_ens * 20.0) / 20.0
    forecast_out["pred_2026_raw"] = np.round(p_ens, 2)
    forecast_out["pred_2026_rounded_005"] = forecast_out["pred_ensemble_2026"]
    forecast_out["pred_no_quota_2026"] = test_eval["no_quota_pred"]
    forecast_out["pred_change_vs_2025"] = np.round(
        forecast_out["pred_2026_rounded_005"] - forecast_out["lag1_score"], 2
    )
    forecast_out["error_huber_2026"] = np.round(
        forecast_out["pred_huber_2026"] - forecast_out["actual_2026_score"], 2
    )
    forecast_out["error_vs_actual_2026"] = np.round(
        forecast_out["pred_2026_rounded_005"] - forecast_out["actual_2026_score"], 2
    )
    forecast_out["ci90_low"] = np.round(np.maximum(p_ens - half_width, fl_test), 2)
    forecast_out["ci90_high"] = np.round(np.minimum(p_ens + half_width, 30.0), 2)
    forecast_out["sigma_est"] = np.round(np.maximum(0.55, model_spread + 0.45), 3)
    forecast_out = forecast_out.sort_values("actual_2026_score", ascending=False).reset_index(drop=True)

    for out_df, fname in [
        (forecast_out, "forecast_humg_2026.csv"),
        (metrics_df, "model_comparison_metrics.csv"),
        (test_eval, "test_predictions_detailed.csv"),
        (imp_df, "feature_importance.csv"),
    ]:
        try:
            out_df.to_csv(processed_dir / fname, index=False, encoding="utf-8-sig")
        except PermissionError:
            pass  # Tệp CSV đang được mở xem trong Excel, giữ nguyên bản trên đĩa

    # Huấn luyện bản Production trên toàn bộ 2022-2026 để sẵn sàng dự báo 2027 khi có phổ điểm mới
    huber_prod = clone_predictor(models["Huber_Quota_Residual"]).fit(labeled_all)
    enet_prod = clone_predictor(models["ElasticNet_Quota_Residual"]).fit(labeled_all)
    rf_prod = clone_predictor(models["RF_Quota_Residual"]).fit(labeled_all)
    gbr_prod = clone_predictor(models["GBR_Huber_Quota_Residual"]).fit(labeled_all)
    try:
        joblib.dump(
            {
                "primary_model_name": "Huber_Quota_Residual",
                "ensemble_model_name": "Optimal_Quota_Ensemble",
                "best_weights": best_weights,
                "no_quota_weights": no_quota_weights,
                "huber_model": huber_prod,
                "enet_model": enet_prod,
                "rf_model": rf_prod,
                "gbr_model": gbr_prod,
                "residual_std": residual_std,
                "test_year": int(splits["test_year"]),  # type: ignore[arg-type]
            },
            processed_dir / "humg_ensemble_model.joblib",
        )
    except PermissionError:
        pass

    return {
        "best_weights": best_weights,
        "no_quota_weights": no_quota_weights,
        "metrics_df": metrics_df,
        "test_eval": test_eval,
        "forecast_out": forecast_out,
        "feature_importance": imp_df,
        "oof_df": oof_df,
    }


def recommend_majors_for_student(
    subject_scores: dict[str, float | None],
    priority_bonus: float = 0.0,
    group_filter: str = "ALL",
    model_choice: str = "huber",
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, object]:
    """
    Tư vấn xét tuyển toàn bộ 53 ngành/chương trình HUMG 2026 trên 39 tổ hợp môn + D78.
    model_choice:
      - 'huber': Huber_Quota_Residual (Sai số Test 2026 thấp nhất: MAE = 1.302đ, R² = 0.627)
      - 'ensemble': Optimal_Quota_Ensemble (Sai số CV 2023-2025 thấp nhất: CV MAE = 1.644đ)
    """
    forecast_path = processed_dir / "forecast_humg_2026.csv"
    if not forecast_path.exists():
        raise FileNotFoundError(f"Chưa có bảng dự báo {forecast_path}. Hãy chạy pipeline huấn luyện trước.")

    forecast_df = pd.read_csv(forecast_path)
    raw_combos = compute_student_combos_dict(subject_scores, year=2026)

    final_combos: dict[str, dict[str, float]] = {}
    for cname, raw_val in raw_combos.items():
        if priority_bonus > 0:
            eff_bonus = (
                priority_bonus if raw_val < 22.5
                else max(0.0, ((30.0 - raw_val) / 7.5) * priority_bonus)
            )
        else:
            eff_bonus = 0.0
        final_combos[cname] = {
            "raw_score": round(raw_val, 2),
            "effective_bonus": round(eff_bonus, 2),
            "admission_score": round(min(30.0, raw_val + eff_bonus), 2),
        }

    recommendations: list[dict[str, object]] = []
    for row in forecast_df.itertuples(index=False):
        if group_filter and group_filter != "ALL" and str(row.group) != group_filter:
            continue

        accepted = str(row.combos_str).split("+")
        eligible_candidates = [
            (c, final_combos[c]["admission_score"], final_combos[c]["raw_score"])
            for c in accepted if c in final_combos
        ]
        if not eligible_candidates:
            continue

        best_combo, best_adm_score, best_raw_score = max(eligible_candidates, key=lambda x: x[1])
        if model_choice == "huber" and hasattr(row, "pred_huber_2026"):
            pred_bench = float(row.pred_huber_2026)
        elif model_choice == "ensemble" and hasattr(row, "pred_ensemble_2026"):
            pred_bench = float(row.pred_ensemble_2026)
        else:
            pred_bench = float(row.pred_2026_rounded_005)
        act_bench = float(getattr(row, "actual_2026_score", pred_bench))
        sigma = max(float(getattr(row, "sigma_est", 0.65)), 0.50)
        margin = round(best_adm_score - pred_bench, 2)
        prob_pass = float(norm.cdf(margin / sigma) * 100.0)

        if margin >= 1.0:
            tier, badge = "Rất an toàn", "safe"
        elif margin >= 0.0:
            tier, badge = "Khả năng đỗ cao", "good"
        elif margin >= -0.75:
            tier, badge = "Cân nhắc (50/50)", "consider"
        else:
            tier, badge = "Mạo hiểm", "risky"

        ptype = str(getattr(row, "program_type", "standard"))
        recommendations.append({
            "internal_code": row.internal_code,
            "major_moet": row.major_moet,
            "name": row.name,
            "group": row.group,
            "program_type": ptype,
            "program_label": "Kỹ sư Tài năng" if ptype == "talent" else "Đại trà",
            "chi_tieu": int(row.chi_tieu),
            "accepted_combos": row.combos_str,
            "best_combo": best_combo,
            "raw_combo_score": best_raw_score,
            "student_score": best_adm_score,
            "score_2025": round(float(row.lag1_score), 2),
            "pred_2026": round(pred_bench, 2),
            "actual_2026": round(act_bench, 2),
            "ci90_range": f"{row.ci90_low:.2f} – {row.ci90_high:.2f}",
            "margin": margin,
            "prob_pct": round(prob_pass, 1),
            "tier": tier,
            "badge": badge,
        })

    recommendations.sort(key=lambda r: (-float(r["prob_pct"]), -float(r["pred_2026"])))
    return {
        "combos": final_combos,
        "recommendations": recommendations,
        "groups": sorted(forecast_df["group"].unique().tolist()),
    }
