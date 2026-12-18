import time
from pathlib import Path
import pandas as pd
import requests

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

SCHEMES = {
    125497: "hdfc_top_100_direct",
    119551: "sbi_bluechip",
    120503: "icici_bluechip",
    118632: "nippon_large_cap",
    119092: "axis_bluechip",
    120841: "kotak_bluechip",
}

BASE_URL = "https://api.mfapi.in/mf/{scheme_code}"


def fetch_scheme_nav(scheme_code: int, slug: str, timeout: int = 30) -> pd.DataFrame:
    """Fetch NAV JSON from mfapi.in, parse into a DataFrame, and save as raw CSV."""
    url = BASE_URL.format(scheme_code=scheme_code)
    print(f"Fetching {slug} ({scheme_code}) from {url} ...")

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()

    meta = payload.get("meta", {})
    data = payload.get("data", [])

    if not data:
        print(f"  [WARNING] No NAV data returned for {scheme_code} ({slug}).")
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
    df["nav"] = pd.to_numeric(df["nav"], errors="coerce")

    # Attach AMFI metadata columns
    df["scheme_code"] = meta.get("scheme_code", scheme_code)
    df["fund_house"] = meta.get("fund_house")
    df["scheme_type"] = meta.get("scheme_type")
    df["scheme_category"] = meta.get("scheme_category")
    df["scheme_name"] = meta.get("scheme_name")

    # Sort chronologically
    df = df.sort_values("date").reset_index(drop=True)

    output_path = RAW_DIR / f"live_nav_{scheme_code}_{slug}.csv"
    df.to_csv(output_path, index=False)
    print(f"  Saved {len(df):,} rows to {output_path}")
    return df


def main() -> None:
    combined_frames = []

    for code, slug in SCHEMES.items():
        try:
            df = fetch_scheme_nav(code, slug)
            if not df.empty:
                combined_frames.append(df)
        except requests.RequestException as exc:
            print(f"  [ERROR] Failed to fetch {code} ({slug}): {exc}")
        time.sleep(0.5)  # Polite delay between API calls

    if combined_frames:
        combined_df = pd.concat(combined_frames, ignore_index=True)
        combined_path = RAW_DIR / "live_nav_all_6_schemes.csv"
        combined_df.to_csv(combined_path, index=False)
        print(
            f"\nCombined dataset saved: {combined_path} "
            f"({combined_df.shape[0]:,} rows x {combined_df.shape[1]} cols)"
        )
        print("Latest NAV per scheme:")
        latest = (
            combined_df.sort_values("date")
            .groupby(["scheme_code", "scheme_name"], as_index=False)
            .tail(1)[["scheme_code", "scheme_name", "date", "nav"]]
        )
        print(latest.to_string(index=False))
    else:
        print("\nNo live NAV datasets were fetched.")


if __name__ == "__main__":
    main()
