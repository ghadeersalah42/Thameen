"""Air quality from the OpenAQ v3 API. Needs OPENAQ_API_KEY; attribute OpenAQ and the original source."""
import os
import time

import pandas as pd
import requests

from .config import PROCESSED

API = "https://api.openaq.org/v3"


def fetch(out=PROCESSED / "openaq_latest.csv"):
    key = os.getenv("OPENAQ_API_KEY")
    if not key:
        return None
    s = requests.Session()
    s.headers["X-API-Key"] = key

    def get(path, **params):
        r = s.get(f"{API}{path}", params=params, timeout=30)
        r.raise_for_status()
        time.sleep(1.1)  # stay under 60 requests a minute
        return r.json()["results"]

    rows = []
    for loc in get("/locations", iso="EG", limit=1000):
        sensors = {x["id"]: x["parameter"] for x in loc["sensors"]}
        for m in get(f"/locations/{loc['id']}/latest"):
            p = sensors.get(m["sensorsId"])
            if p:
                rows.append({"location_id": loc["id"], "name": loc["name"], "lat": loc["coordinates"]["latitude"],
                             "lon": loc["coordinates"]["longitude"], "parameter": p["name"], "units": p["units"],
                             "value": m["value"], "measured_at": m["datetime"]["utc"],
                             "provider": loc["provider"]["name"]})
    df = pd.DataFrame(rows, columns=["location_id", "name", "lat", "lon", "parameter", "units", "value",
                                     "measured_at", "provider"])
    age = pd.Timestamp.now(tz="UTC") - pd.to_datetime(df.measured_at, utc=True, format="ISO8601")
    df["is_recent"] = age <= pd.Timedelta(days=30)  # some stations stopped reporting years ago
    df.to_csv(out, index=False, encoding="utf-8-sig")
    return df
