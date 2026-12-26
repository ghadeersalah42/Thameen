"""python -m thameen_engine.cli '{"use_type": "land", "city": "بدر", "area_m2": 2000}' [--report ar] [--synthetic]"""
import argparse
import json
import sys

from .engine import InvalidProperty, valuate
from .llm import write_report

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("property", help="JSON object, or a path to a JSON file")
    a.add_argument("--report", choices=("ar", "en"))
    a.add_argument("--synthetic", action="store_true", help="demo figures from generated rows")
    args = a.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    raw = args.property if args.property.lstrip().startswith("{") else open(args.property, encoding="utf-8").read()
    try:
        r = valuate(json.loads(raw), allow_synthetic=args.synthetic)
    except InvalidProperty as e:
        sys.exit(f"invalid property: {e}")
    print(write_report(r, args.report)["text"] if args.report else json.dumps(r, ensure_ascii=False, indent=2))
