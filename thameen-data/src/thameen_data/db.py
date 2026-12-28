"""Database tables. SQLite locally, PostgreSQL/PostGIS when DATABASE_URL is set."""
from sqlalchemy import (Boolean, CheckConstraint, Column, Date, DateTime, Float, Integer, MetaData,
                        String, Table, Text, create_engine, inspect, text)
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from .config import DATABASE_URL, DEAL_TYPES, PAYMENT_TYPES, PRICE_BASES, ROOT, USE_TYPES

metadata = MetaData()


def _one_of(col, values):
    return CheckConstraint(f"{col} IN ({', '.join(repr(v) for v in values)})", name=f"ck_{col}")


listings = Table(
    "listings", metadata,
    Column("id", String(40), primary_key=True),
    Column("source", String(120), nullable=False),
    Column("source_url", Text),
    Column("collected_at", Date, nullable=False),
    Column("listing_date", Date, nullable=False),
    Column("first_seen_at", DateTime, nullable=False),
    Column("deal_type", String(10), nullable=False),
    Column("price_basis", String(12), nullable=False),
    Column("price_egp", Float, nullable=False),
    Column("payment_type", String(14), nullable=False),
    Column("down_payment", Float),
    Column("installment_years", Float),
    Column("pv_price_egp", Float, nullable=False),
    Column("price_per_m2", Float, nullable=False),
    Column("use_type", String(12), nullable=False),
    Column("subtype", String(80)),
    Column("area_m2", Float, nullable=False),
    Column("rooms", Integer),
    Column("bathrooms", Integer),
    Column("floor", Integer),
    Column("finishing", String(20)),
    Column("view", String(20)),
    Column("building_age", Integer),
    Column("outdoor_area_m2", Float),
    Column("governorate", String(60)),
    Column("city", String(80), nullable=False),
    Column("district", String(200)),
    Column("compound", String(120)),
    Column("lat", Float),
    Column("lon", Float),
    Column("geocode_precision", String(10), nullable=False),
    Column("description", Text),
    Column("is_synthetic", Boolean, nullable=False),
    Column("is_test", Boolean, nullable=False),
    Column("quality_flag", String(120), nullable=False, default=""),
    Column("furnished", String(8)),
    _one_of("use_type", USE_TYPES), _one_of("deal_type", DEAL_TYPES),
    _one_of("price_basis", PRICE_BASES), _one_of("payment_type", PAYMENT_TYPES),
    CheckConstraint("area_m2 > 0 AND price_egp > 0", name="ck_positive"),
    CheckConstraint("NOT (is_synthetic AND is_test)", name="ck_no_synthetic_test"),
)

price_ranges = Table(
    "price_ranges", metadata, Column("id", Integer, primary_key=True),
    Column("city", String(80)), Column("use_type", String(12)), Column("deal_type", String(10)),
    Column("price_basis", String(12)), Column("ppm2_min", Float), Column("ppm2_max", Float),
    Column("area_min", Float), Column("area_max", Float), Column("date", Date),
    Column("source_url", Text), Column("note", Text))

gov_rents = Table(  # rent-to-own instalments, not market rents
    "gov_rents", metadata, Column("id", Integer, primary_key=True),
    Column("city", String(80)), Column("project", String(80)), Column("units", Integer),
    Column("area_min", Float), Column("area_max", Float), Column("rent_min", Float), Column("rent_max", Float),
    Column("deposit_min", Float), Column("deposit_max", Float), Column("date", Date), Column("source_url", Text))

interest_rates = Table(
    "interest_rates", metadata, Column("valid_from", Date, primary_key=True),
    Column("deposit_rate", Float), Column("lending_rate", Float), Column("main_operation_rate", Float),
    Column("source_url", Text), Column("note", Text))

governorates = Table(
    "governorates", metadata, Column("governorate", String(60), primary_key=True),
    Column("area_km2", Float), Column("density_per_km2", Float), Column("source_url", Text), Column("as_of", Date))

housing_indicators = Table(  # CAPMAS housing bulletin, as reported in the news
    "housing_indicators", metadata, Column("id", Integer, primary_key=True),
    Column("area", String(60)), Column("indicator", String(120)), Column("value", Float), Column("unit", String(30)),
    Column("period", String(12)), Column("source_url", Text), Column("note", Text))

gov_property_files = Table(  # synthetic imitation of a government file
    "gov_property_files", metadata, Column("file_no", String(20), primary_key=True),
    Column("listing_id", String(40)), Column("address", Text), Column("use_type", String(12)),
    Column("area_m2", Float), Column("previous_annual_rental_value", Float),
    Column("assessment_year", Integer), Column("is_synthetic", Boolean, nullable=False))

pipeline_runs = Table(
    "pipeline_runs", metadata, Column("id", Integer, primary_key=True), Column("started_at", DateTime),
    Column("finished_at", DateTime), Column("rows_in", Integer), Column("rows_rejected", Integer),
    Column("rows_duplicate", Integer), Column("rows_flagged", Integer), Column("rows_new", Integer),
    Column("rows_removed", Integer), Column("rows_total", Integer))

TRAINING_VIEW = "SELECT * FROM listings WHERE NOT is_test"

POSTGIS_EXTRAS = """
ALTER TABLE listings ADD COLUMN IF NOT EXISTS geom geography(Point, 4326)
  GENERATED ALWAYS AS (ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography) STORED;
CREATE INDEX IF NOT EXISTS ix_listings_geom ON listings USING GIST (geom);
CREATE INDEX IF NOT EXISTS ix_listings_lookup ON listings (use_type, deal_type, city, listing_date);
CREATE OR REPLACE VIEW listings_train AS SELECT * FROM listings WHERE NOT is_test;
""".strip()


def init_db(url=DATABASE_URL):
    engine = create_engine(url)
    pg = engine.dialect.name == "postgresql"
    with engine.begin() as c:
        if pg:
            c.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
        metadata.create_all(c)
        have = {x["name"] for x in inspect(c).get_columns("listings")}
        for name, kind in (("furnished", "VARCHAR(8)"), ("outdoor_area_m2", "FLOAT")):  # database made before these columns
            if name not in have:
                c.execute(text(f"ALTER TABLE listings ADD COLUMN {name} {kind}"))
                if not pg:  # the view keeps the columns it had when it was made
                    c.execute(text("DROP VIEW IF EXISTS listings_train"))
        old = [x["name"] for x in inspect(c).get_check_constraints("listings") if x["name"] == "ck_payment_type" and "unknown" not in x["sqltext"]]
        if old and pg:  # database made before payment_type could be unknown
            c.execute(text("ALTER TABLE listings DROP CONSTRAINT ck_payment_type"))
            c.execute(text(f"ALTER TABLE listings ADD CONSTRAINT ck_payment_type CHECK (payment_type IN ({', '.join(repr(v) for v in PAYMENT_TYPES)}))"))
        elif old:  # SQLite cannot change a check, so copy the rows into a new table
            cols = ", ".join(x.name for x in listings.columns)
            c.execute(text("DROP VIEW IF EXISTS listings_train"))
            c.execute(text(f"CREATE TEMP TABLE listings_copy AS SELECT {cols} FROM listings"))
            listings.drop(c)
            listings.create(c)
            c.execute(text(f"INSERT INTO listings ({cols}) SELECT {cols} FROM listings_copy"))
            c.execute(text("DROP TABLE listings_copy"))
        if pg:
            for stmt in POSTGIS_EXTRAS.split(";\n"):
                c.execute(text(stmt.rstrip(";")))
        else:
            c.execute(text(f"CREATE VIEW IF NOT EXISTS listings_train AS {TRAINING_VIEW}"))
    return engine


def write_postgis_sql(path=ROOT / "sql" / "schema_postgis.sql"):
    ddl = [str(CreateTable(t, if_not_exists=True).compile(dialect=postgresql.dialect())).strip() + ";"
           for t in metadata.sorted_tables]
    path.write_text("-- Generated from src/thameen_data/db.py\nCREATE EXTENSION IF NOT EXISTS postgis;\n\n"
                    + "\n\n".join(ddl) + "\n\n" + POSTGIS_EXTRAS + "\n", encoding="utf-8")
