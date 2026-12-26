"""Paths and shared constants."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TEST = ROOT / "data" / "test"
OSM_PBF = RAW / "osm" / "egypt-latest.osm.pbf"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(PROCESSED / 'thameen.db').as_posix()}")

USE_TYPES = ("residential", "commercial", "office", "industrial", "hotel", "land")
DEAL_TYPES = ("sale", "rent")
PRICE_BASES = ("asking", "realized", "gov_offer")
PAYMENT_TYPES = ("cash", "installments", "unknown")  # unknown: the source does not say, so the stated price is kept as it is

EGYPT_BBOX = (24.6, 21.9, 37.0, 31.8)  # lon_min, lat_min, lon_max, lat_max
