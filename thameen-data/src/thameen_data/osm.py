"""Extract points of interest, main roads and place names from the Geofabrik extract.

Data (c) OpenStreetMap contributors, ODbL.
"""
import osmium
import pandas as pd

from .config import OSM_PBF, PROCESSED

MAIN_ROADS = {"motorway", "trunk", "primary"}
PLACES = {"city", "town", "suburb", "neighbourhood", "quarter", "village", "city_district"}
SHOPS = {"supermarket", "convenience", "bakery", "clothes", "electronics", "department_store"}
KEYS = ("place", "amenity", "shop", "leisure", "railway", "station", "highway",
        "landuse", "tourism", "natural", "waterway", "public_transport")


def categorize(t):
    """Map OSM tags to one project category, or None."""
    if t.get("place") in PLACES:
        return "place"
    if t.get("railway") in {"station", "halt"} or t.get("station") in {"subway", "light_rail", "monorail"}:
        urban = {t.get("station"), t.get("subway") and "subway", t.get("light_rail") and "light_rail",
                 t.get("monorail") and "monorail"}
        return "metro" if urban & {"subway", "light_rail", "monorail", "yes"} else "train_station"
    amenity = t.get("amenity")
    if amenity in {"school", "kindergarten"}:
        return "school"
    if amenity in {"university", "college"}:
        return "university"
    if amenity in {"hospital", "clinic"}:
        return "hospital"
    if amenity in {"bank", "restaurant", "cafe", "pharmacy"}:
        return "service"
    if t.get("shop") == "mall":
        return "mall"
    if t.get("shop") in SHOPS:
        return "service"
    if t.get("leisure") in {"park", "garden"}:
        return "park"
    if t.get("tourism") in {"hotel", "resort"}:
        return "hotel"
    if t.get("landuse") == "industrial":
        return "industrial_area"
    if t.get("highway") in MAIN_ROADS:
        return "main_road"
    if t.get("waterway") == "river":
        return "river"
    if t.get("natural") == "coastline":
        return "coast"
    return None


def extract(pbf=OSM_PBF, out=PROCESSED):
    rows = []
    fp = (osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY)
          .with_locations().with_filter(osmium.filter.KeyFilter(*KEYS)))
    for o in fp:
        cat = categorize(o.tags)
        if not cat:
            continue
        t = o.tags
        meta = (cat, t.get("place"), t.get("name"), t.get("name:ar"), t.get("name:en"))
        if o.is_node():
            rows.append((f"n{o.id}", *meta, o.location.lat, o.location.lon))
            continue
        pts = [(n.lat, n.lon) for n in o.nodes if n.location.valid()]
        if not pts:
            continue
        if cat in {"main_road", "river", "coast"}:  # keep vertices: distance to a line
            rows += [(f"w{o.id}", *meta, la, lo) for la, lo in pts]
        else:
            rows.append((f"w{o.id}", *meta, sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)))
    df = pd.DataFrame(rows, columns=["osm_id", "category", "place_type", "name", "name_ar", "name_en", "lat", "lon"])
    out.mkdir(parents=True, exist_ok=True)
    df[df.category != "place"].to_parquet(out / "osm_poi.parquet", index=False)
    df[(df.category == "place") & df.name.notna()].to_parquet(out / "osm_places.parquet", index=False)
    return df


if __name__ == "__main__":
    print(extract().category.value_counts().to_string())
