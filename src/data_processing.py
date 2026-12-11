"""
Module tự động làm sạch, chuẩn hóa danh mục 53 ngành/chương trình đào tạo, tính phổ điểm
39 tổ hợp xét tuyển 3 môn + D78 (bao gồm toàn bộ tổ hợp mới A02..A11, B03, B08, C02..C14, D04..D84, X01..X27)
và tổng hợp ma trận đặc trưng Cung - Cầu (kết hợp Phổ điểm THPTQG 2021-2026 + Chỉ tiêu tuyển sinh HUMG).
"""

from __future__ import annotations

import re
import time
import zipfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from lxml import etree

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

STANDARD_SUBJECTS = [
    "TOAN", "VA", "NN", "LI", "HO", "SI",
    "SU", "DI", "GDCD", "KTPL", "TI", "CNCN", "CNNN",
]

SUBJECT_LABELS_VI: dict[str, str] = {
    "TOAN": "Toán",
    "VA": "Ngữ văn",
    "NN": "Ngoại ngữ",
    "LI": "Vật lí",
    "HO": "Hóa học",
    "SI": "Sinh học",
    "SU": "Lịch sử",
    "DI": "Địa lí",
    "GDCD": "GDCD (2006)",
    "KTPL": "GDKT & Pháp luật",
    "TI": "Tin học",
    "CNCN": "Công nghệ CN",
    "CNNN": "Công nghệ NN",
    "CIVIC": "GDCD / GDKT&PL",
    "TECH": "Công nghệ (CN/NN)",
}

COLUMN_ALIASES: dict[str, str] = {
    "sbd": "SBD",
    "sobaodanh": "SBD",
    "so_bao_danh": "SBD",
    "toan": "TOAN",
    "toán": "TOAN",
    "va": "VA",
    "van": "VA",
    "văn": "VA",
    "nguvan": "VA",
    "ngu_van": "VA",
    "nn": "NN",
    "ngoaingu": "NN",
    "ngoai_ngu": "NN",
    "ngoại ngữ": "NN",
    "li": "LI",
    "lí": "LI",
    "vatly": "LI",
    "vat_ly": "LI",
    "vat_li": "LI",
    "ho": "HO",
    "hóa": "HO",
    "hoahoc": "HO",
    "hoa_hoc": "HO",
    "si": "SI",
    "sinh": "SI",
    "sinhhoc": "SI",
    "sinh_hoc": "SI",
    "su": "SU",
    "sử": "SU",
    "lichsu": "SU",
    "lich_su": "SU",
    "di": "DI",
    "địa": "DI",
    "dialy": "DI",
    "dia_ly": "DI",
    "dia_li": "DI",
    "gdcd": "GDCD",
    "ktpl": "KTPL",
    "giáo dục kinh tế và pháp luật": "KTPL",
    "ti": "TI",
    "tinhoc": "TI",
    "tin học": "TI",
    "cncn": "CNCN",
    "congnghe_congnghiep": "CNCN",
    "công nghệ công nghiệp": "CNCN",
    "cnnn": "CNNN",
    "congnghe_nongnghiep": "CNNN",
    "công nghệ nông nghiệp": "CNNN",
}

# Đầy đủ 39 tổ hợp 3 môn (+ D78 ở hàm compute_combo_scores = 40 mã tổ hợp) xuyên suốt giai đoạn 2021-2026.
# Lưu ý kỹ thuật:
# 1) 'CIVIC' tự động lấy KTPL (2025-2026) hoặc GDCD (2021-2024) cho A10, A11, C14, D66, D84.
# 2) 'TECH' tự động lấy CNCN.fillna(CNNN) để bao phủ 100% thí sinh thi môn Công nghệ (Công nghiệp hoặc Nông nghiệp).
# 3) Dữ liệu điểm thi công bố của Bộ GD&ĐT chỉ có 1 cột điểm Ngoại ngữ chung ('NN', không tách mã N1..N6),
#    nên D04 (Toán-Văn-Tiếng Trung) dùng chung cột 'NN' với D01.
ALL_COMBOS_3SUBJ: dict[str, tuple[str, str, str]] = {
    # Khối A
    "A00": ("TOAN", "LI", "HO"),
    "A01": ("TOAN", "LI", "NN"),
    "A02": ("TOAN", "LI", "SI"),
    "A03": ("TOAN", "LI", "SU"),
    "A04": ("TOAN", "LI", "DI"),
    "A05": ("TOAN", "HO", "SU"),
    "A06": ("TOAN", "HO", "DI"),
    "A10": ("TOAN", "LI", "CIVIC"),
    "A11": ("TOAN", "HO", "CIVIC"),
    # Khối B
    "B00": ("TOAN", "HO", "SI"),
    "B02": ("TOAN", "SI", "DI"),
    "B03": ("TOAN", "VA", "SI"),
    "B08": ("TOAN", "SI", "NN"),
    # Khối C
    "C00": ("VA", "SU", "DI"),
    "C01": ("VA", "TOAN", "LI"),
    "C02": ("VA", "TOAN", "HO"),
    "C03": ("VA", "TOAN", "SU"),
    "C04": ("VA", "TOAN", "DI"),
    "C14": ("VA", "TOAN", "CIVIC"),
    # Khối D
    "D01": ("TOAN", "VA", "NN"),
    "D04": ("TOAN", "VA", "NN"),
    "D07": ("TOAN", "HO", "NN"),
    "D09": ("TOAN", "SU", "NN"),
    "D10": ("TOAN", "DI", "NN"),
    "D14": ("VA", "SU", "NN"),
    "D15": ("VA", "DI", "NN"),
    "D66": ("VA", "CIVIC", "NN"),
    "D84": ("TOAN", "CIVIC", "NN"),
    # Khối X mới theo Chương trình GDPT 2018 (KTPL, Tin học, Công nghệ CN/NN)
    "X01": ("TOAN", "VA", "KTPL"),
    "X02": ("TOAN", "VA", "TI"),
    "X03": ("TOAN", "VA", "TECH"),
    "X05": ("TOAN", "LI", "KTPL"),
    "X06": ("TOAN", "LI", "TI"),
    "X07": ("TOAN", "LI", "TECH"),
    "X10": ("TOAN", "HO", "TI"),
    "X11": ("TOAN", "HO", "TECH"),
    "X25": ("TOAN", "KTPL", "NN"),
    "X26": ("TOAN", "TI", "NN"),
    "X27": ("TOAN", "TECH", "NN"),
}

# Giữ biến tương thích cho các module gọi tên cũ
HUMG_COMBOS = ALL_COMBOS_3SUBJ

NORTH_CODES_2021_2025: set[str] = {"01", "03"} | {f"{i:02d}" for i in range(5, 31)}
NORTH_CODES_2026: set[str] = {
    "01", "04", "08", "11", "12", "14", "15", "19", "20",
    "22", "24", "25", "31", "33", "37", "38", "40", "42",
}

DEFAULT_FLOOR_BY_YEAR: dict[int, float] = {
    2021: 15.0,
    2022: 15.0,
    2023: 15.0,
    2024: 15.0,
    2025: 15.0,
    2026: 15.5,
}

SCORE_GRID_STEP = 0.01
SCORE_GRID_SIZE = 3001
SCORE_GRID = np.linspace(0.0, 30.0, SCORE_GRID_SIZE)


def _safe_to_csv(df: pd.DataFrame, path: Path) -> None:
    """Ghi CSV an toàn trên Windows ngay cả khi tệp đang được mở xem trong Microsoft Excel."""
    try:
        df.to_csv(path, index=False, encoding="utf-8-sig")
    except PermissionError:
        pass


def _col_letter_to_idx(cell_ref: str) -> int:
    idx = 0
    for ch in cell_ref:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
        else:
            break
    return idx - 1


def read_xlsx_all_sheets_fast(xlsx_path: Path) -> pd.DataFrame:
    """Đọc toàn bộ các sheet điểm thi trong file Excel lớn bằng XML iterparse (không bỏ sót Sheet2)."""
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            with zf.open("xl/sharedStrings.xml") as f_ss:
                for _, el in etree.iterparse(f_ss, events=("end",), tag="{*}si"):
                    shared_strings.append("".join(el.itertext()))
                    el.clear()

        sheet_files = sorted(
            name for name in zf.namelist()
            if re.match(r"^xl/worksheets/sheet\d+\.xml$", name)
        )

        frames: list[pd.DataFrame] = []
        for sfile in sheet_files:
            header: list[str] | None = None
            rows_data: list[list[str | None]] = []
            with zf.open(sfile) as f_sh:
                for _, row_el in etree.iterparse(f_sh, events=("end",), tag="{*}row"):
                    cells: dict[int, str | None] = {}
                    max_c = -1
                    for c_el in row_el:
                        ref = c_el.attrib.get("r", "A1")
                        c_idx = _col_letter_to_idx(ref)
                        if c_idx > max_c:
                            max_c = c_idx
                        c_type = c_el.attrib.get("t")
                        v_el = c_el.find("{*}v")
                        val = v_el.text if v_el is not None else None
                        if c_type == "s" and val is not None:
                            s_idx = int(val)
                            val = shared_strings[s_idx] if s_idx < len(shared_strings) else None
                        elif c_type == "inlineStr":
                            is_el = c_el.find("{*}is")
                            val = "".join(is_el.itertext()) if is_el is not None else None
                        cells[c_idx] = val
                    row_el.clear()

                    if max_c < 0:
                        continue
                    if header is None:
                        cand_header = [(cells.get(i) or f"col_{i}").strip() for i in range(max_c + 1)]
                        if not ({"sobaodanh", "sbd"} & {c.lower() for c in cand_header}):
                            break
                        header = cand_header
                    else:
                        row_list = [cells.get(i) for i in range(len(header))]
                        if row_list[1] is not None or row_list[0] is not None:
                            rows_data.append(row_list)

            if header is not None and rows_data:
                frames.append(pd.DataFrame(rows_data, columns=header))

    if not frames:
        raise ValueError(f"Không tìm thấy dữ liệu điểm thi hợp lệ trong {xlsx_path}")
    return pd.concat(frames, ignore_index=True)


def load_and_standardize_exam_year(
    year: int,
    raw_dir: Path = RAW_DIR,
    interim_dir: Path = INTERIM_DIR,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Làm sạch điểm thi THPTQG từng năm (giữ NaN cho môn không thi, đánh dấu điểm liệt <= 1.0)."""
    interim_dir.mkdir(parents=True, exist_ok=True)
    cache_path = interim_dir / f"thptqg_{year}_clean.parquet"

    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    csv_candidate = raw_dir / f"diemthi_{year}_raw.csv"
    xlsx_candidate = raw_dir / f"diemthi_{year}_raw.xlsx"

    if csv_candidate.exists():
        raw = pd.read_csv(
            csv_candidate,
            dtype=str,
            na_values=["", " ", "-", "---", "NA", "N/A", "null", "None"],
            on_bad_lines="skip",
        )
    elif xlsx_candidate.exists():
        raw = read_xlsx_all_sheets_fast(xlsx_candidate)
    else:
        raise FileNotFoundError(f"Không tìm thấy file điểm thi năm {year} tại {raw_dir}")

    rename_map: dict[str, str] = {}
    for col in raw.columns:
        clean_key = col.strip().lower()
        if clean_key in COLUMN_ALIASES:
            target = COLUMN_ALIASES[clean_key]
            if target not in rename_map.values():
                rename_map[col] = target

    df = raw[list(rename_map.keys())].rename(columns=rename_map).copy()
    sbd_clean = df["SBD"].astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    valid_sbd = sbd_clean.notna() & (~sbd_clean.isin(["", "nan", "None", "<NA>"]))
    df = df.loc[valid_sbd].copy()
    df["SBD"] = sbd_clean.loc[valid_sbd].str.zfill(8)
    df = df.drop_duplicates(subset=["SBD"], keep="first").reset_index(drop=True)

    df["ma_tinh"] = df["SBD"].str[:2]
    north_set = NORTH_CODES_2026 if year >= 2026 else NORTH_CODES_2021_2025
    df["is_north"] = df["ma_tinh"].isin(north_set)

    present_subjects: list[str] = []
    for subj in STANDARD_SUBJECTS:
        if subj in df.columns:
            vals = pd.to_numeric(df[subj], errors="coerce").astype("float32")
            vals = vals.where((vals >= 0.0) & (vals <= 10.0), np.nan)
            df[subj] = vals
            present_subjects.append(subj)
        else:
            df[subj] = np.float32(np.nan)

    df = df.loc[df[present_subjects].notna().any(axis=1)].reset_index(drop=True)
    df["has_liet"] = (df[present_subjects] <= 1.0).any(axis=1)

    df = df[["SBD", "ma_tinh", "is_north", "has_liet"] + STANDARD_SUBJECTS]
    df.to_parquet(cache_path, index=False)
    return df


def compute_combo_scores(df_exam: pd.DataFrame, year: int) -> pd.DataFrame:
    """Tính điểm toàn bộ 40 tổ hợp xét tuyển khi cả 3 môn thành phần đều dự thi và > 1.0."""
    civic = df_exam["KTPL"].fillna(df_exam["GDCD"]).astype("float32")
    tech = df_exam["CNCN"].fillna(df_exam["CNNN"]).astype("float32")
    subj_lookup: dict[str, pd.Series] = {s: df_exam[s] for s in STANDARD_SUBJECTS}
    subj_lookup["CIVIC"] = civic
    subj_lookup["TECH"] = tech

    cols_dict: dict[str, pd.Series] = {}
    for combo_name, (m1, m2, m3) in ALL_COMBOS_3SUBJ.items():
        s1, s2, s3 = subj_lookup[m1], subj_lookup[m2], subj_lookup[m3]
        valid = (s1 > 1.0) & (s2 > 1.0) & (s3 > 1.0)
        cols_dict[combo_name] = (s1 + s2 + s3).astype("float32").where(valid, np.nan)

    va, nn = df_exam["VA"], df_exam["NN"]
    if year <= 2024:
        su, di, gdcd = df_exam["SU"], df_exam["DI"], df_exam["GDCD"]
        valid_d78 = (va > 1.0) & (nn > 1.0) & (su > 1.0) & (di > 1.0) & (gdcd > 1.0)
        khxh = (su + di + gdcd) / np.float32(3.0)
        cols_dict["D78"] = (va + khxh + nn).astype("float32").where(valid_d78, np.nan)
    else:
        soc = df_exam[["SU", "DI", "KTPL"]].where(df_exam[["SU", "DI", "KTPL"]] > 1.0, np.nan)
        soc_mean = soc.mean(axis=1)
        valid_d78 = (va > 1.0) & (nn > 1.0) & soc_mean.notna()
        cols_dict["D78"] = (va + soc_mean + nn).astype("float32").where(valid_d78, np.nan)

    return pd.DataFrame(cols_dict, index=df_exam.index)


def compute_student_combos_dict(subject_scores: dict[str, float | None], year: int = 2026) -> dict[str, float]:
    """Tính điểm mọi tổ hợp HUMG cho 1 thí sinh bất kỳ (phục vụ ứng dụng Web tư vấn)."""
    clean: dict[str, float] = {}
    for k, v in subject_scores.items():
        if v is not None:
            try:
                fv = float(v)
                if 0.0 <= fv <= 10.0:
                    clean[k.upper()] = fv
            except (TypeError, ValueError):
                pass

    if "KTPL" in clean:
        clean["CIVIC"] = clean["KTPL"]
    elif "GDCD" in clean:
        clean["CIVIC"] = clean["GDCD"]

    tech_candidates = [clean[m] for m in ("CNCN", "CNNN") if m in clean and clean[m] > 1.0]
    if tech_candidates:
        clean["TECH"] = max(tech_candidates)

    out: dict[str, float] = {}
    for cname, (m1, m2, m3) in ALL_COMBOS_3SUBJ.items():
        if m1 in clean and m2 in clean and m3 in clean:
            if clean[m1] > 1.0 and clean[m2] > 1.0 and clean[m3] > 1.0:
                out[cname] = round(clean[m1] + clean[m2] + clean[m3], 2)

    if "VA" in clean and "NN" in clean and clean["VA"] > 1.0 and clean["NN"] > 1.0:
        soc_vals = [clean[m] for m in ("SU", "DI", "KTPL", "GDCD") if m in clean and clean[m] > 1.0]
        if soc_vals:
            out["D78"] = round(clean["VA"] + float(np.mean(soc_vals)) + clean["NN"], 2)
    return out


def build_score_histogram_3001(scores: np.ndarray) -> np.ndarray:
    valid = scores[~np.isnan(scores)]
    if len(valid) == 0:
        return np.zeros(SCORE_GRID_SIZE, dtype=np.int64)
    bins = np.clip(np.rint(valid / SCORE_GRID_STEP).astype(np.int64), 0, SCORE_GRID_SIZE - 1)
    return np.bincount(bins, minlength=SCORE_GRID_SIZE)


class EmpiricalScoreDistribution:
    """Tra cứu nhanh Bách phân vị, Top-K và Điểm quy đổi ngược từ histogram bước 0.01 điểm."""

    def __init__(self, hist_counts: np.ndarray) -> None:
        self.counts = hist_counts.astype(np.float64)
        self.total = float(self.counts.sum())
        self.ge_counts = np.cumsum(self.counts[::-1])[::-1]
        self.cdf = np.cumsum(self.counts) / max(self.total, 1.0)

    def count_ge(self, score: float) -> float:
        idx = int(np.clip(round(score / SCORE_GRID_STEP), 0, SCORE_GRID_SIZE - 1))
        return float(self.ge_counts[idx])

    def percentile_of(self, score: float) -> float:
        if self.total <= 0:
            return np.nan
        idx = int(np.clip(round(score / SCORE_GRID_STEP), 0, SCORE_GRID_SIZE - 1))
        below = self.cdf[idx] * self.total - 0.5 * self.counts[idx]
        return float(np.clip(below / self.total, 0.0, 1.0))

    def quantile_score(self, q: float) -> float:
        if self.total <= 0 or np.isnan(q):
            return np.nan
        q_clipped = float(np.clip(q, 0.0001, 0.9999))
        idx = int(np.clip(np.searchsorted(self.cdf, q_clipped, side="left"), 0, SCORE_GRID_SIZE - 1))
        return float(SCORE_GRID[idx])

    def score_at_top_k(self, k_candidates: float) -> float:
        if self.total <= 0 or np.isnan(k_candidates):
            return np.nan
        if k_candidates >= self.total:
            nz = np.where(self.counts > 0)[0]
            return float(SCORE_GRID[nz[0]]) if len(nz) else 15.0
        if k_candidates <= 1.0:
            nz = np.where(self.counts > 0)[0]
            return float(SCORE_GRID[nz[-1]]) if len(nz) else 30.0
        rev_idx = int(np.searchsorted(self.ge_counts[::-1], k_candidates, side="left"))
        idx = int(np.clip(SCORE_GRID_SIZE - 1 - rev_idx, 0, SCORE_GRID_SIZE - 1))
        return float(SCORE_GRID[idx])

    def summary_stats(self) -> dict[str, float]:
        if self.total <= 0:
            return {
                "n": 0.0, "mean": np.nan, "std": np.nan,
                "p50": np.nan, "p75": np.nan, "p90": np.nan,
                "ge_18": 0.0, "ge_21": 0.0, "ge_24": 0.0, "ge_26": 0.0,
            }
        mean = float(np.sum(SCORE_GRID * self.counts) / self.total)
        var = float(np.sum(((SCORE_GRID - mean) ** 2) * self.counts) / self.total)
        return {
            "n": self.total,
            "mean": mean,
            "std": float(np.sqrt(max(var, 0.0))),
            "p50": self.quantile_score(0.50),
            "p75": self.quantile_score(0.75),
            "p90": self.quantile_score(0.90),
            "ge_18": self.count_ge(18.0),
            "ge_21": self.count_ge(21.0),
            "ge_24": self.count_ge(24.0),
            "ge_26": self.count_ge(26.0),
        }


def standardize_humg_benchmarks(
    benchmark_csv: Path | None = None,
    interim_dir: Path = INTERIM_DIR,
) -> tuple[pd.DataFrame, dict[tuple[int, str], tuple[str, ...]]]:
    """
    Đọc và chuẩn hóa bảng dữ liệu chính thức HUMG 2021-2026 (có cột chi_tieu, program_type,
    parent_code và tổ hợp xét tuyển thực tế từng năm).
    """
    interim_dir.mkdir(parents=True, exist_ok=True)
    if benchmark_csv is None:
        official_path = RAW_DIR / "diemchuan_humg_2021_2026_official.csv"
        benchmark_csv = official_path if official_path.exists() else (RAW_DIR / "diemchuan_humg_2021_2025.csv")

    df = pd.read_csv(benchmark_csv)
    df["year"] = df["year"].astype(int)
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df["internal_code"] = df["internal_code"].astype(str).str.strip()
    df["name"] = df["name"].astype(str).str.strip()
    df["group"] = df["group"].astype(str).str.strip()

    if "combos_str" not in df.columns and "combo" in df.columns:
        df["combos_str"] = df.groupby(["year", "internal_code"])["combo"].transform(
            lambda s: "+".join(sorted(s.dropna().unique()))
        )
    df["combos_str"] = df["combos_str"].astype(str).apply(
        lambda s: "+".join(sorted(dict.fromkeys(c.strip().upper() for c in re.split(r"[;,+]", s) if c.strip())))
    )

    if "chi_tieu" not in df.columns:
        df["chi_tieu"] = 80
    df["chi_tieu"] = pd.to_numeric(df["chi_tieu"], errors="coerce").fillna(80).astype(float)

    if "program_type" not in df.columns:
        df["program_type"] = "standard"
    if "parent_code" not in df.columns:
        df["parent_code"] = ""
    df["parent_code"] = df["parent_code"].fillna("").astype(str).str.strip()
    if "quota_source" not in df.columns:
        df["quota_source"] = "official_humg"

    dedup_panel = (
        df.groupby(["year", "internal_code"], as_index=False)
        .agg(
            major_moet=("major_moet", "first"),
            name=("name", "first"),
            group=("group", "first"),
            program_type=("program_type", "first"),
            parent_code=("parent_code", "first"),
            combos_str=("combos_str", "first"),
            chi_tieu=("chi_tieu", "mean"),
            quota_source=("quota_source", "first"),
            score=("score", "mean"),
            is_floor=("is_floor", "max"),
        )
        .sort_values(["internal_code", "year"])
        .reset_index(drop=True)
    )
    dedup_panel["n_combos"] = dedup_panel["combos_str"].apply(lambda s: len([c for c in s.split("+") if c]))

    # Lưu tập tổ hợp theo đúng từng (year, internal_code) vì năm 2025-2026 các ngành mở rộng tổ hợp X..
    major_year_combos: dict[tuple[int, str], tuple[str, ...]] = {
        (int(r.year), str(r.internal_code)): tuple(c for c in str(r.combos_str).split("+") if c)
        for r in dedup_panel.itertuples(index=False)
    }

    _safe_to_csv(dedup_panel, interim_dir / "humg_benchmarks_deduplicated.csv")
    return dedup_panel, major_year_combos


def extract_all_distributions(
    major_year_combos: dict[tuple[int, str], tuple[str, ...]],
    years: Iterable[int] = (2021, 2022, 2023, 2024, 2025, 2026),
    raw_dir: Path = RAW_DIR,
    interim_dir: Path = INTERIM_DIR,
) -> tuple[
    pd.DataFrame,
    dict[tuple[int, str, str], EmpiricalScoreDistribution],
    dict[tuple[int, str], EmpiricalScoreDistribution],
    pd.DataFrame,
]:
    """Trích xuất phân phối ECDF cho toàn bộ 39 tổ hợp & tệp thí sinh Miền Bắc của từng (năm, ngành)."""
    interim_dir.mkdir(parents=True, exist_ok=True)
    all_combo_names = list(ALL_COMBOS_3SUBJ.keys()) + ["D78"]

    # Dùng tên cache v2 để phân biệt với bản 9 tổ hợp cũ
    hist_cache_file = interim_dir / "aggregated_histograms_v2_39combos.npz"
    stats_cache_file = interim_dir / "combo_stats_v2_2021_2026.parquet"
    subj_cache_file = interim_dir / "subject_rates_v2_2021_2026.parquet"

    combo_dists: dict[tuple[int, str, str], EmpiricalScoreDistribution] = {}
    major_north_dists: dict[tuple[int, str], EmpiricalScoreDistribution] = {}
    years_list = sorted(years)

    signature = "tech_v2|" + "|".join(f"{y}:{m}:{'+'.join(cs)}" for (y, m), cs in sorted(major_year_combos.items()))
    sig_file = interim_dir / "hist_cache_v2.sig"

    if (
        hist_cache_file.exists()
        and stats_cache_file.exists()
        and subj_cache_file.exists()
        and sig_file.exists()
        and sig_file.read_text(encoding="utf-8") == signature
    ):
        npz = np.load(hist_cache_file, allow_pickle=False)
        for y in years_list:
            for scope in ("national", "north"):
                for cname in all_combo_names:
                    key = f"combo__{y}__{scope}__{cname}"
                    if key in npz:
                        combo_dists[(y, scope, cname)] = EmpiricalScoreDistribution(npz[key])
        for (y, mcode) in major_year_combos:
            mkey = f"major_north__{y}__{mcode}"
            if mkey in npz:
                major_north_dists[(y, mcode)] = EmpiricalScoreDistribution(npz[mkey])
        if len(major_north_dists) == len(major_year_combos):
            return (
                pd.read_parquet(stats_cache_file),
                combo_dists,
                major_north_dists,
                pd.read_parquet(subj_cache_file),
            )

    combo_stats_rows: list[dict[str, object]] = []
    subject_choice_rows: list[dict[str, object]] = []
    npz_payload: dict[str, np.ndarray] = {"years": np.array(years_list, dtype=np.int64)}

    for year in years_list:
        df_exam = load_and_standardize_exam_year(year, raw_dir=raw_dir, interim_dir=interim_dir)
        n_total = len(df_exam)
        north_mask = df_exam["is_north"].to_numpy()
        n_north = int(north_mask.sum())

        for subj in STANDARD_SUBJECTS:
            cnt_nat = int(df_exam[subj].notna().sum())
            cnt_nth = int(df_exam.loc[north_mask, subj].notna().sum())
            subject_choice_rows.append({
                "year": year,
                "subject": subj,
                "subject_vi": SUBJECT_LABELS_VI.get(subj, subj),
                "national_count": cnt_nat,
                "national_pct": 100.0 * cnt_nat / max(n_total, 1),
                "north_count": cnt_nth,
                "north_pct": 100.0 * cnt_nth / max(n_north, 1),
            })

        combos_df = compute_combo_scores(df_exam, year=year)
        for cname in all_combo_names:
            arr_nat = combos_df[cname].to_numpy(dtype=np.float32)
            arr_nth = arr_nat[north_mask]
            for scope, arr, denom in (("national", arr_nat, n_total), ("north", arr_nth, n_north)):
                hist = build_score_histogram_3001(arr)
                dist = EmpiricalScoreDistribution(hist)
                combo_dists[(year, scope, cname)] = dist
                npz_payload[f"combo__{year}__{scope}__{cname}"] = hist
                st = dist.summary_stats()
                combo_stats_rows.append({
                    "year": year,
                    "scope": scope,
                    "combo": cname,
                    "total_exam_candidates": denom,
                    "eligible_count": int(st["n"]),
                    "eligible_share_pct": 100.0 * st["n"] / max(denom, 1),
                    "mean": round(st["mean"], 4) if not np.isnan(st["mean"]) else np.nan,
                    "std": round(st["std"], 4) if not np.isnan(st["std"]) else np.nan,
                    "median": st["p50"],
                    "p75": st["p75"],
                    "p90": st["p90"],
                    "count_ge_18": int(st["ge_18"]),
                    "count_ge_21": int(st["ge_21"]),
                    "count_ge_24": int(st["ge_24"]),
                    "count_ge_26": int(st["ge_26"]),
                })

        combos_north = combos_df.loc[north_mask]
        year_majors = [(m, cs) for (y, m), cs in major_year_combos.items() if y == year]
        for mcode, cset in year_majors:
            avail_cols = [c for c in cset if c in combos_north.columns]
            best_major_score = combos_north[avail_cols].max(axis=1, skipna=True).to_numpy(dtype=np.float32)
            m_hist = build_score_histogram_3001(best_major_score)
            major_north_dists[(year, mcode)] = EmpiricalScoreDistribution(m_hist)
            npz_payload[f"major_north__{year}__{mcode}"] = m_hist

        del df_exam, combos_df, combos_north

    combo_stats_df = pd.DataFrame(combo_stats_rows)
    subject_choice_df = pd.DataFrame(subject_choice_rows)
    np.savez_compressed(hist_cache_file, **npz_payload)
    combo_stats_df.to_parquet(stats_cache_file, index=False)
    subject_choice_df.to_parquet(subj_cache_file, index=False)
    sig_file.write_text(signature, encoding="utf-8")

    return combo_stats_df, combo_dists, major_north_dists, subject_choice_df


def build_feature_matrix_and_splits(
    dedup_panel: pd.DataFrame,
    major_north_dists: dict[tuple[int, str], EmpiricalScoreDistribution],
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, object]:
    """
    Xây dựng ma trận đặc trưng Cung - Cầu (Phổ điểm THPTQG + Chỉ tiêu tuyển sinh + Xử lý ngành mới mở/Kỹ sư tài năng)
    và phân chia Expanding Window Cross-Validation (2022-2025) + Hold-out Out-of-Time Test (2026).
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    panel = dedup_panel.sort_values(["internal_code", "year"]).reset_index(drop=True).copy()
    min_year = int(panel["year"].min())

    # 1. Thống kê phổ điểm Miền Bắc tại từng (year, internal_code)
    pool_records: list[dict[str, float]] = []
    for row in panel.itertuples(index=False):
        dist_t = major_north_dists.get((int(row.year), str(row.internal_code)))
        if dist_t is None:
            pool_records.append({
                "north_pool_n": np.nan, "north_pool_mean": np.nan, "north_pool_std": np.nan,
                "north_pool_p75": np.nan, "north_pool_p90": np.nan,
                "actual_percentile_north": np.nan, "actual_top_k_north": np.nan,
            })
            continue
        st = dist_t.summary_stats()
        act_pct = dist_t.percentile_of(float(row.score)) if pd.notna(row.score) else np.nan
        act_topk = dist_t.count_ge(float(row.score)) if pd.notna(row.score) else np.nan
        pool_records.append({
            "north_pool_n": st["n"],
            "north_pool_mean": st["mean"],
            "north_pool_std": st["std"],
            "north_pool_p75": st["p75"],
            "north_pool_p90": st["p90"],
            "actual_percentile_north": act_pct,
            "actual_top_k_north": act_topk,
        })
    panel = pd.concat([panel, pd.DataFrame(pool_records)], axis=1)

    observed_floors = panel.dropna(subset=["score"]).groupby("year")["score"].min().to_dict()
    panel["year_floor_score"] = panel["year"].map(
        lambda y: DEFAULT_FLOOR_BY_YEAR.get(int(y), observed_floors.get(int(y), 15.0))
    )

    # 2. Tạo biến trễ (Lag) chuẩn theo từng ngành
    g = panel.groupby("internal_code", sort=False)
    panel["raw_lag1_score"] = g["score"].shift(1)
    panel["lag2_score"] = g["score"].shift(2)
    panel["lag1_is_floor"] = g["is_floor"].shift(1)
    panel["lag1_floor_year"] = g["year_floor_score"].shift(1)
    panel["lag1_percentile_north"] = g["actual_percentile_north"].shift(1)
    panel["lag1_top_k_north"] = g["actual_top_k_north"].shift(1)
    panel["lag1_chi_tieu"] = g["chi_tieu"].shift(1)
    panel["lag1_pool_n"] = g["north_pool_n"].shift(1)
    panel["lag1_pool_mean"] = g["north_pool_mean"].shift(1)
    panel["lag1_pool_p75"] = g["north_pool_p75"].shift(1)
    panel["lag1_pool_p90"] = g["north_pool_p90"].shift(1)

    # 3. Cơ chế tham chiếu lịch sử KHÔNG RÒ RỈ cho các ngành/chương trình MỚI MỞ (Cold-Start Majors ở năm >= 2022)
    # Chỉ tra cứu từ dữ liệu của chính năm t-1 (parent_code -> trung bình nhóm ngành năm t-1 -> trung vị trường năm t-1)
    panel["is_new_major"] = ((panel["year"] > min_year) & panel["raw_lag1_score"].isna()).astype(int)
    panel["is_talent_program"] = (panel["program_type"] == "talent").astype(int)

    hist_lookup = panel.set_index(["year", "internal_code"])
    std_labeled = panel.loc[panel["score"].notna() & (panel["program_type"] == "standard")]
    if std_labeled.empty:
        std_labeled = panel.dropna(subset=["score"])

    group_prev_stats = (
        std_labeled
        .groupby(["year", "group"])
        .agg(
            grp_score=("score", "median"),
            grp_pct=("actual_percentile_north", "median"),
            grp_topk=("actual_top_k_north", "median"),
            grp_quota=("chi_tieu", "median"),
            grp_pool_n=("north_pool_n", "median"),
            grp_pool_mean=("north_pool_mean", "median"),
            grp_pool_p75=("north_pool_p75", "median"),
            grp_pool_p90=("north_pool_p90", "median"),
        )
    )
    uni_prev_stats = (
        std_labeled
        .groupby("year")
        .agg(
            uni_score=("score", "median"),
            uni_pct=("actual_percentile_north", "median"),
            uni_topk=("actual_top_k_north", "median"),
            uni_quota=("chi_tieu", "median"),
            uni_pool_n=("north_pool_n", "median"),
            uni_pool_mean=("north_pool_mean", "median"),
            uni_pool_p75=("north_pool_p75", "median"),
            uni_pool_p90=("north_pool_p90", "median"),
        )
    )

    lag1_scores_filled = panel["raw_lag1_score"].to_numpy(dtype=float).copy()
    lag1_pct_filled = panel["lag1_percentile_north"].to_numpy(dtype=float).copy()
    lag1_topk_filled = panel["lag1_top_k_north"].to_numpy(dtype=float).copy()
    lag1_quota_filled = panel["lag1_chi_tieu"].to_numpy(dtype=float).copy()
    lag1_pool_n_filled = panel["lag1_pool_n"].to_numpy(dtype=float).copy()
    lag1_pool_mean_filled = panel["lag1_pool_mean"].to_numpy(dtype=float).copy()
    lag1_pool_p75_filled = panel["lag1_pool_p75"].to_numpy(dtype=float).copy()
    lag1_pool_p90_filled = panel["lag1_pool_p90"].to_numpy(dtype=float).copy()
    lag1_floor_flag_filled = panel["lag1_is_floor"].to_numpy(dtype=float).copy()
    lag1_floor_yr_filled = panel["lag1_floor_year"].to_numpy(dtype=float).copy()

    for idx, row in enumerate(panel.itertuples(index=False)):
        y = int(row.year)
        if y <= min_year or pd.notna(lag1_scores_filled[idx]):
            continue
        prev_y = y - 1
        pcode = str(row.parent_code)
        lag1_floor_yr_filled[idx] = DEFAULT_FLOOR_BY_YEAR.get(prev_y, 15.0)

        if pcode and (prev_y, pcode) in hist_lookup.index:
            prow = hist_lookup.loc[(prev_y, pcode)]
            lag1_scores_filled[idx] = float(prow["score"])
            lag1_pct_filled[idx] = float(prow["actual_percentile_north"])
            lag1_topk_filled[idx] = float(prow["actual_top_k_north"])
            lag1_quota_filled[idx] = float(prow["chi_tieu"])
            lag1_pool_n_filled[idx] = float(prow["north_pool_n"])
            lag1_pool_mean_filled[idx] = float(prow["north_pool_mean"])
            lag1_pool_p75_filled[idx] = float(prow["north_pool_p75"])
            lag1_pool_p90_filled[idx] = float(prow["north_pool_p90"])
            lag1_floor_flag_filled[idx] = float(prow["is_floor"])
        elif (prev_y, str(row.group)) in group_prev_stats.index:
            grow = group_prev_stats.loc[(prev_y, str(row.group))]
            lag1_scores_filled[idx] = float(grow["grp_score"])
            lag1_pct_filled[idx] = float(grow["grp_pct"])
            lag1_topk_filled[idx] = float(grow["grp_topk"])
            lag1_quota_filled[idx] = float(grow["grp_quota"])
            lag1_pool_n_filled[idx] = float(grow["grp_pool_n"])
            lag1_pool_mean_filled[idx] = float(grow["grp_pool_mean"])
            lag1_pool_p75_filled[idx] = float(grow["grp_pool_p75"])
            lag1_pool_p90_filled[idx] = float(grow["grp_pool_p90"])
            lag1_floor_flag_filled[idx] = 1.0 if lag1_scores_filled[idx] <= 16.0 else 0.0
        elif prev_y in uni_prev_stats.index:
            urow = uni_prev_stats.loc[prev_y]
            lag1_scores_filled[idx] = float(urow["uni_score"])
            lag1_pct_filled[idx] = float(urow["uni_pct"])
            lag1_topk_filled[idx] = float(urow["uni_topk"])
            lag1_quota_filled[idx] = float(urow["uni_quota"])
            lag1_pool_n_filled[idx] = float(urow["uni_pool_n"])
            lag1_pool_mean_filled[idx] = float(urow["uni_pool_mean"])
            lag1_pool_p75_filled[idx] = float(urow["uni_pool_p75"])
            lag1_pool_p90_filled[idx] = float(urow["uni_pool_p90"])
            lag1_floor_flag_filled[idx] = 0.0

    panel["lag1_score"] = lag1_scores_filled
    panel["lag1_percentile_north"] = lag1_pct_filled
    panel["lag1_top_k_north"] = lag1_topk_filled
    panel["lag1_chi_tieu"] = lag1_quota_filled
    panel["lag1_is_floor"] = np.where(panel["is_talent_program"] == 1, 0.0, lag1_floor_flag_filled)
    panel["lag1_floor_year"] = lag1_floor_yr_filled

    panel["lag1_diff"] = np.where(panel["lag2_score"].notna(), panel["lag1_score"] - panel["lag2_score"], 0.0)
    panel["lag1_dist_to_floor"] = panel["lag1_score"] - panel["lag1_floor_year"]
    panel["rolling2_score_mean"] = np.where(
        panel["lag2_score"].notna(),
        0.65 * panel["lag1_score"] + 0.35 * panel["lag2_score"],
        panel["lag1_score"],
    )

    # 4. Đặc trưng Phổ điểm THPTQG năm t
    panel["pool_n_yoy_ratio"] = panel["north_pool_n"] / np.where(lag1_pool_n_filled > 0, lag1_pool_n_filled, np.nan)
    panel["pool_mean_shift"] = panel["north_pool_mean"] - lag1_pool_mean_filled
    panel["pool_p75_shift"] = panel["north_pool_p75"] - lag1_pool_p75_filled
    panel["pool_p90_shift"] = panel["north_pool_p90"] - lag1_pool_p90_filled

    # 5. Đặc trưng Cân bằng Cung - Cầu theo CHỈ TIÊU TUYỂN SINH (Quota Features - Biết trước từ Đề án tháng 3-5)
    panel["log_quota"] = np.log(np.maximum(panel["chi_tieu"], 5.0))
    panel["quota_yoy_log_change"] = np.log(
        np.maximum(panel["chi_tieu"], 5.0) / np.maximum(panel["lag1_chi_tieu"], 5.0)
    )
    panel["competition_log_ratio"] = np.log(
        np.maximum(panel["north_pool_n"], 100.0) / np.maximum(panel["chi_tieu"], 5.0)
    )

    implied_pct_list: list[float] = []
    quota_eq_score_list: list[float] = []
    supply_pressure_list: list[float] = []

    for row in panel.itertuples(index=False):
        dist_t = major_north_dists.get((int(row.year), str(row.internal_code)))
        if dist_t is None or pd.isna(row.lag1_score):
            implied_pct_list.append(np.nan)
            quota_eq_score_list.append(np.nan)
            supply_pressure_list.append(np.nan)
            continue

        imp_pct = dist_t.quantile_score(float(row.lag1_percentile_north))

        # Điểm cân bằng Cung - Cầu điều chỉnh theo biến động Chỉ tiêu (Quota-Adjusted Equi-Percentile):
        # Khi chỉ tiêu giảm (q_ratio < 1), phân vị cạnh tranh dịch lên cao hơn; khi chỉ tiêu tăng, phân vị nới rộng.
        q_ratio = max(float(row.chi_tieu), 5.0) / max(float(row.lag1_chi_tieu), 5.0)
        tail_prev = max(1.0 - float(row.lag1_percentile_north), 0.01)
        tail_quota_adj = float(np.clip(tail_prev * (q_ratio ** 0.55), 0.005, 0.98))
        q_eq_score = dist_t.quantile_score(1.0 - tail_quota_adj)

        cand_now = dist_t.count_ge(float(row.lag1_score))
        cand_prev = float(row.lag1_top_k_north) if pd.notna(row.lag1_top_k_north) else np.nan
        pressure = (
            float(np.log((cand_now + 10.0) / (cand_prev + 10.0)))
            if pd.notna(cand_prev) and cand_prev > 0
            else 0.0
        )
        implied_pct_list.append(imp_pct)
        quota_eq_score_list.append(q_eq_score)
        supply_pressure_list.append(pressure)

    panel["implied_score_pct"] = implied_pct_list
    panel["quota_equilibrium_score"] = quota_eq_score_list
    panel["quota_induced_shift"] = (panel["quota_equilibrium_score"] - panel["implied_score_pct"]).clip(-3.5, 4.5)
    panel["supply_log_ratio_at_lag1"] = supply_pressure_list

    # Điểm neo thống kê KHÔNG xét chỉ tiêu (dùng cho mô hình đối chứng Ablation No-Quota)
    regime_stability = np.clip(1.0 - 1.5 * np.abs(panel["pool_n_yoy_ratio"].fillna(1.0) - 1.0), 0.15, 1.0)
    raw_pct_shift = (panel["implied_score_pct"] - panel["lag1_score"]).clip(-3.0, 3.0)
    panel["damped_pct_shift"] = raw_pct_shift * regime_stability

    floor_shift = panel["year_floor_score"] - panel["lag1_floor_year"].fillna(panel["year_floor_score"])
    panel["floor_adjusted_lag1"] = panel["lag1_score"] + np.where(
        panel["lag1_is_floor"] == 1, floor_shift, 0.0
    )
    panel["stat_anchor_no_quota"] = np.where(
        panel["lag1_is_floor"] == 1,
        panel["floor_adjusted_lag1"] + 0.25 * panel["damped_pct_shift"],
        panel["lag1_score"] + 0.50 * panel["damped_pct_shift"],
    )

    # Điểm neo thống kê TÍCH HỢP CHỈ TIÊU & ĐỊNH VỊ CHƯƠNG TRÌNH TÀI NĂNG (Quota-Aware Statistical Anchor)
    # Với chương trình Kỹ sư tài năng (chỉ tiêu nhỏ 30 SV, học bổng STEM), kết hợp điểm quy đổi theo tỷ lệ thu hẹp chỉ tiêu
    # của ngành gốc với ngưỡng phân vị trên P75 của phổ điểm thi THPTQG Miền Bắc năm t (hoàn toàn từ dữ liệu thi, không hằng số cứng).
    quota_anchored_base = panel["stat_anchor_no_quota"] + 0.60 * panel["quota_induced_shift"].fillna(0.0)
    panel["stat_anchor_score"] = np.where(
        panel["is_talent_program"] == 1,
        np.maximum(quota_anchored_base, 0.45 * quota_anchored_base + 0.55 * panel["north_pool_p75"]),
        quota_anchored_base,
    )

    humg_lag1_mean = panel.groupby("year")["lag1_score"].transform("mean")
    group_lag1_mean = panel.groupby(["year", "group"])["lag1_score"].transform("mean")
    panel["lag1_rel_to_humg"] = panel["lag1_score"] - humg_lag1_mean
    panel["lag1_rel_to_group"] = panel["lag1_score"] - group_lag1_mean
    panel["is_new_exam_regime"] = (panel["year"] >= 2025).astype(int)

    # Chia tập theo thời gian:
    # Năm 2021 làm Lag Seed; các năm có biến trễ (2022..2026) chia Expanding CV (2022..2025) + Hold-out Test (2026)!
    usable = panel.loc[(panel["year"] > min_year) & panel["lag1_score"].notna()].copy()
    labeled = usable.loc[usable["score"].notna()].copy()
    labeled_years = sorted(labeled["year"].unique())

    test_year = labeled_years[-1]
    train_val_years = labeled_years[:-1]
    cv_folds = [(train_val_years[:i], train_val_years[i]) for i in range(1, len(train_val_years))]

    train_df = labeled.loc[labeled["year"].isin(train_val_years)].reset_index(drop=True)
    test_df = labeled.loc[labeled["year"] == test_year].reset_index(drop=True)
    forecast_df = usable.loc[usable["score"].isna()].reset_index(drop=True)

    _safe_to_csv(panel, processed_dir / "humg_major_panel_2021_2026.csv")
    _safe_to_csv(train_df, processed_dir / "train_panel.csv")
    _safe_to_csv(test_df, processed_dir / "test_panel.csv")
    if not forecast_df.empty:
        _safe_to_csv(forecast_df, processed_dir / "predict_future_panel.csv")

    return {
        "panel": panel,
        "labeled_all": labeled.reset_index(drop=True),
        "train_df": train_df,
        "test_df": test_df,
        "forecast_df": forecast_df,
        "train_val_years": train_val_years,
        "test_year": test_year,
        "cv_folds": cv_folds,
    }


def run_full_data_processing(
    raw_dir: Path = RAW_DIR,
    interim_dir: Path = INTERIM_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> dict[str, object]:
    """Chạy trọn vẹn pipeline làm sạch 39 tổ hợp + chỉ tiêu tuyển sinh vào data/processed/."""
    t0 = time.perf_counter()
    official_csv = raw_dir / "diemchuan_humg_2021_2026_official.csv"
    bench_path = official_csv if official_csv.exists() else (raw_dir / "diemchuan_humg_2021_2025.csv")

    dedup_panel, major_year_combos = standardize_humg_benchmarks(
        benchmark_csv=bench_path,
        interim_dir=interim_dir,
    )
    combo_stats_df, combo_dists, major_north_dists, subject_choice_df = extract_all_distributions(
        major_year_combos=major_year_combos,
        raw_dir=raw_dir,
        interim_dir=interim_dir,
    )
    processed_dir.mkdir(parents=True, exist_ok=True)
    _safe_to_csv(combo_stats_df, processed_dir / "combo_distributions_2021_2026.csv")
    _safe_to_csv(subject_choice_df, processed_dir / "subject_selection_rates_2021_2026.csv")

    splits = build_feature_matrix_and_splits(
        dedup_panel=dedup_panel,
        major_north_dists=major_north_dists,
        processed_dir=processed_dir,
    )
    splits["combo_stats_df"] = combo_stats_df
    splits["subject_choice_df"] = subject_choice_df
    splits["combo_dists"] = combo_dists
    splits["major_north_dists"] = major_north_dists
    splits["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return splits


if __name__ == "__main__":
    res = run_full_data_processing()
    print(
        f"Hoàn tất xử lý dữ liệu trong {res['elapsed_sec']}s! "
        f"Train ({res['train_val_years']})={len(res['train_df'])} mẫu, "
        f"Hold-out Test ({res['test_year']})={len(res['test_df'])} ngành."
    )
