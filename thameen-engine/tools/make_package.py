"""Builds RE-01_Team_Package.zip: engine, current model, database and reference files. No passwords, keys, logs, raw files or old models."""
import zipfile
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
DATA, OUT = ENGINE.parent / "thameen-data", ENGINE.parent / "RE-01_Team_Package.zip"
SKIP = {"__pycache__", ".pytest_cache", ".venv", ".env", "logs"}
model = (ENGINE / "models/current.txt").read_text(encoding="utf-8").strip()
parts = [ENGINE / x for x in ("README.md", "requirements.txt", "requirements-lock.txt", "pytest.ini", "retrain.bat", "weekly.bat", "config", "docs", "src", "tests", "gis", "tools/make_gis_layers.py", "tools/measure_yields.py", "tools/check_prd.py", "models/current.txt", f"models/{model}")]
parts += [DATA / x for x in ("README.md", "requirements.txt", "docker-compose.yml", "docs", "sql", "src", "data/reference", "data/processed/thameen.db", "data/processed/osm_poi.parquet", "data/processed/osm_places.parquet")]
parts += [ENGINE.parent / "RE-01_Ministry_Requirements_Checklist.xlsx"]

tmp = OUT.with_suffix(".tmp")
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in parts:
        if not p.exists():
            raise SystemExit(f"missing: {p}")
        for f in sorted(p.rglob("*")) if p.is_dir() else [p]:
            if f.is_file() and not SKIP & set(f.relative_to(ENGINE.parent).parts):
                z.write(f, f.relative_to(ENGINE.parent).as_posix())
    names = z.namelist()
tmp.replace(OUT)
print(f"{OUT.name}: {len(names)} files, {OUT.stat().st_size / 1e6:.0f} MB, model {model}")
