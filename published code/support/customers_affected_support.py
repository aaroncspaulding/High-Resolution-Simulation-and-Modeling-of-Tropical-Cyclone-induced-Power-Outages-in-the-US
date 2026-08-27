from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

# Use local data relative to the script location
_SCRIPT_DIR = Path(__file__).resolve().parent
_PUBLISHED_CODE_DIR = _SCRIPT_DIR.parent
PROCESSED_EAGLEI_DIR = _PUBLISHED_CODE_DIR / "large_data_for_demo/eaglei_targets"


def load_peak_targets(
    county_fips: np.ndarray,
    storm_ids: tuple[str, ...],
    processed_dir: Path,
    target_column: str,
) -> tuple[np.ndarray, np.ndarray]:
    county_fips = np.asarray(county_fips, dtype=object).astype(str)
    storm_pos = {storm_id: idx for (idx, storm_id) in enumerate(storm_ids)}
    target = np.full((len(storm_ids), len(county_fips)), -1.0, dtype=np.float32)
    
    # Try loading from consolidated file first
    consolidated_file = Path(processed_dir) / f"{target_column}.feather"
    if consolidated_file.exists():
        try:
            df = pd.read_feather(consolidated_file)
            df["county_fips"] = df["county_fips"].astype(str).str.zfill(5)
            df["storm_id"] = df["storm_id"].astype(str)
            
            # Create mapping from county_fips to index
            county_to_idx = {fips: idx for (idx, fips) in enumerate(county_fips)}
            
            for _, row in df.iterrows():
                fips = row["county_fips"]
                storm_id = row["storm_id"]
                value = float(row[target_column])
                
                storm_idx = storm_pos.get(storm_id)
                county_idx = county_to_idx.get(fips)
                
                if storm_idx is not None and county_idx is not None and np.isfinite(value):
                    target[storm_idx, county_idx] = value
        except Exception as e:
            print(f"Warning: Could not load consolidated file {consolidated_file}: {e}")
    else:
        # Fallback to individual county files
        for county_idx, fips in enumerate(county_fips):
            county_file = Path(processed_dir) / f"county_{fips}.feather"
            if not county_file.exists():
                continue
            try:
                df = pd.read_feather(county_file, columns=["storm_id", target_column])
            except Exception:
                continue
            if df.empty:
                continue
            values = pd.to_numeric(df[target_column], errors="coerce").to_numpy(
                dtype=np.float32, copy=False
            )
            for storm_id, value in zip(df["storm_id"].astype(str), values):
                pos = storm_pos.get(storm_id)
                if pos is not None and np.isfinite(value):
                    target[pos, county_idx] = value
    
    flat = target.reshape(-1).astype(np.float32, copy=False)
    return (flat, flat >= 0.0)
