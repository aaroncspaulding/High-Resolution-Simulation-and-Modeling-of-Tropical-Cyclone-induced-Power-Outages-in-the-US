from __future__ import annotations
from pathlib import Path

# Use local data relative to the script location
_SCRIPT_DIR = Path(__file__).resolve().parent
_PUBLISHED_CODE_DIR = _SCRIPT_DIR.parent.parent
DATA_ROOT = _PUBLISHED_CODE_DIR / "large_data_for_demo"
COUNTY_SHP = DATA_ROOT / "county_polygons/US_counties.shp"
