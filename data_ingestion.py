from pathlib import Path
from typing import Dict, Optional
import pandas as pd

RAW_DIR = Path("data/raw")
REPORT_PATH = Path("reports/day1_data_quality_summary.txt")
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)


def find_column(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    """Find the first matching column name (case-insensitive)."""
    lower_map = {col.lower().strip(): col for col in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def load_provided_csvs(raw_dir: Path) -> Dict[str, pd.DataFrame]:
    """Load all provided CSV datasets in data/raw/ (excluding live_nav_*.csv)."""
    csv_files = sorted(
        f for f in raw_dir.glob("*.csv") if not f.name.startswith("live_nav_")
    )
    if not csv_files:
        raise FileNotFoundError(
            f"No provided CSV files found in {raw_dir.resolve()}. "
            "Place your 10 CSV datasets inside data/raw/."
        )

    datasets: Dict[str, pd.DataFrame] = {}
    for file_path in csv_files:
        key = file_path.stem.lower()
        print("=" * 80)
        print(f"DATASET: {file_path.name}")
        print("=" * 80)

        df = pd.read_csv(file_path, low_memory=False)
        datasets[key] = df

        print(f"Shape: {df.shape}")
        print("\nDtypes:")
        print(df.dtypes)
        print("\nHead(5):")
        print(df.head())

        # Quick anomaly check
        nulls = df.isna().sum()
        nulls = nulls[nulls > 0]
        dup_count = int(df.duplicated().sum())
        print("\nAnomalies:")
        if not nulls.empty:
            print("  Missing values:")
            for col, cnt in nulls.items():
                pct = (cnt / len(df)) * 100
                print(f"    - {col}: {cnt:,} ({pct:.2f}%)")
        else:
            print("  Missing values: None")
        print(f"  Exact duplicate rows: {dup_count:,}\n")

    print(f"Total provided CSV datasets loaded: {len(datasets)}\n")
    return datasets


def explore_fund_master(df: pd.DataFrame, summary_lines: list[str]) -> Optional[str]:
    """Explore fund_master metadata and AMFI code structure."""
    print("=" * 80)
    print("FUND MASTER EXPLORATION")
    print("=" * 80)

    col_map = {
        "fund_house": ["fund_house", "amc", "amc_name", "house"],
        "category": ["category", "scheme_category", "main_category"],
        "sub_category": ["sub_category", "subcategory", "scheme_sub_category"],
        "risk_grade": ["risk_grade", "risk", "riskometer", "risk_level"],
    }

    for label, candidates in col_map.items():
        col = find_column(df, candidates)
        if col:
            uniques = sorted(df[col].dropna().astype(str).unique().tolist())
            print(f"\nUnique {label} ({col}) [{len(uniques)}]:")
            print(uniques)
            summary_lines.append(f"- Unique {label} (`{col}`): {len(uniques)}")
        else:
            print(f"\n[INFO] Column for '{label}' not found in fund_master.")

    code_col = find_column(df, ["amfi_code", "scheme_code", "code", "amfi"])
    if code_col:
        codes = df[code_col].dropna().astype(str).str.strip()
        lengths = codes.str.len().value_counts().sort_index().to_dict()
        is_numeric = codes.str.isdigit().all()
        print(f"\nAMFI Scheme Code Structure (`{code_col}`):")
        print(f"  Total non-null codes: {len(codes):,}")
        print(f"  Unique codes: {codes.nunique():,}")
        print(f"  All numeric: {is_numeric}")
        print(f"  Character length distribution: {lengths}")
        print(f"  Sample codes: {codes.head(10).tolist()}")
        summary_lines.append(
            f"- AMFI code (`{code_col}`): {codes.nunique():,} unique, "
            f"all_numeric={is_numeric}, lengths={lengths}"
        )
    else:
        print("\n[WARNING] Could not auto-detect AMFI code column in fund_master.")

    return code_col


def validate_amfi_codes(
    fund_master: pd.DataFrame,
    nav_history: pd.DataFrame,
    fm_code_col: Optional[str],
    summary_lines: list[str],
) -> None:
    """Confirm every AMFI code in fund_master exists in nav_history."""
    print("\n" + "=" * 80)
    print("AMFI CODE VALIDATION (fund_master -> nav_history)")
    print("=" * 80)

    if not fm_code_col:
        msg = "Validation skipped: AMFI code column missing in fund_master."
        print(msg)
        summary_lines.append(f"- {msg}")
        return

    nav_code_col = find_column(
        nav_history, ["amfi_code", "scheme_code", "code", "amfi"]
    )
    if not nav_code_col:
        msg = "Validation skipped: AMFI code column missing in nav_history."
        print(msg)
        summary_lines.append(f"- {msg}")
        return

    fm_codes = set(fund_master[fm_code_col].dropna().astype(str).str.strip())
    nav_codes = set(nav_history[nav_code_col].dropna().astype(str).str.strip())

    missing_in_nav = sorted(fm_codes - nav_codes)
    extra_in_nav = sorted(nav_codes - fm_codes)

    print(f"Total unique codes in fund_master: {len(fm_codes):,}")
    print(f"Total unique codes in nav_history: {len(nav_codes):,}")
    print(f"Codes in fund_master missing from nav_history: {len(missing_in_nav):,}")
    print(f"Codes in nav_history not in fund_master: {len(extra_in_nav):,}")

    if missing_in_nav:
        print(f"  Sample missing from nav_history: {missing_in_nav[:15]}")
    else:
        print("  PASS: Every AMFI code in fund_master exists in nav_history.")

    summary_lines.extend(
        [
            "",
            "## AMFI Code Validation",
            f"- Unique codes in `fund_master`: {len(fm_codes):,}",
            f"- Unique codes in `nav_history`: {len(nav_codes):,}",
            f"- Missing in `nav_history`: {len(missing_in_nav):,}",
            f"- Extra in `nav_history`: {len(extra_in_nav):,}",
        ]
    )


def main() -> None:
    datasets = load_provided_csvs(RAW_DIR)

    summary_lines = [
        "# Day 1 Data Quality Summary",
        "",
        f"Loaded **{len(datasets)}** provided CSV datasets from `{RAW_DIR}`.",
        "",
        "## Dataset Overview",
    ]
    for name, df in datasets.items():
        null_cells = int(df.isna().sum().sum())
        dup_rows = int(df.duplicated().sum())
        summary_lines.append(
            f"- `{name}.csv`: {df.shape[0]:,} rows x {df.shape[1]} cols | "
            f"null cells: {null_cells:,} | duplicate rows: {dup_rows:,}"
        )

    # Locate fund_master and nav_history heuristically
    fm_key = next((k for k in datasets if "fund" in k and "master" in k), None)
    nav_key = next((k for k in datasets if "nav" in k and "history" in k), None)

    summary_lines.extend(["", "## Fund Master Exploration"])
    if fm_key:
        fm_code_col = explore_fund_master(datasets[fm_key], summary_lines)
        if nav_key:
            validate_amfi_codes(
                datasets[fm_key], datasets[nav_key], fm_code_col, summary_lines
            )
        else:
            print("\n[INFO] 'nav_history' CSV not found; skipping cross-table validation.")
    else:
        print("[INFO] 'fund_master' CSV not found; skipping fund master exploration.")

    REPORT_PATH.write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"\nData quality summary written to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
