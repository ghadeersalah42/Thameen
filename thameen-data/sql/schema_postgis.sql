-- Generated from src/thameen_data/db.py
CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS gov_property_files (
	file_no VARCHAR(20) NOT NULL, 
	listing_id VARCHAR(40), 
	address TEXT, 
	use_type VARCHAR(12), 
	area_m2 FLOAT, 
	previous_annual_rental_value FLOAT, 
	assessment_year INTEGER, 
	is_synthetic BOOLEAN NOT NULL, 
	PRIMARY KEY (file_no)
);

CREATE TABLE IF NOT EXISTS gov_rents (
	id SERIAL NOT NULL, 
	city VARCHAR(80), 
	project VARCHAR(80), 
	units INTEGER, 
	area_min FLOAT, 
	area_max FLOAT, 
	rent_min FLOAT, 
	rent_max FLOAT, 
	deposit_min FLOAT, 
	deposit_max FLOAT, 
	date DATE, 
	source_url TEXT, 
	PRIMARY KEY (id)
);

CREATE TABLE IF NOT EXISTS governorates (
	governorate VARCHAR(60) NOT NULL, 
	area_km2 FLOAT, 
	density_per_km2 FLOAT, 
	source_url TEXT, 
	as_of DATE, 
	PRIMARY KEY (governorate)
);

CREATE TABLE IF NOT EXISTS housing_indicators (
	id SERIAL NOT NULL, 
	area VARCHAR(60), 
	indicator VARCHAR(120), 
	value FLOAT, 
	unit VARCHAR(30), 
	period VARCHAR(12), 
	source_url TEXT, 
	note TEXT, 
	PRIMARY KEY (id)
);

CREATE TABLE IF NOT EXISTS interest_rates (
	valid_from DATE NOT NULL, 
	deposit_rate FLOAT, 
	lending_rate FLOAT, 
	main_operation_rate FLOAT, 
	source_url TEXT, 
	note TEXT, 
	PRIMARY KEY (valid_from)
);

CREATE TABLE IF NOT EXISTS listings (
	id VARCHAR(40) NOT NULL, 
	source VARCHAR(120) NOT NULL, 
	source_url TEXT, 
	collected_at DATE NOT NULL, 
	listing_date DATE NOT NULL, 
	first_seen_at TIMESTAMP WITHOUT TIME ZONE NOT NULL, 
	deal_type VARCHAR(10) NOT NULL, 
	price_basis VARCHAR(12) NOT NULL, 
	price_egp FLOAT NOT NULL, 
	payment_type VARCHAR(14) NOT NULL, 
	down_payment FLOAT, 
	installment_years FLOAT, 
	pv_price_egp FLOAT NOT NULL, 
	price_per_m2 FLOAT NOT NULL, 
	use_type VARCHAR(12) NOT NULL, 
	subtype VARCHAR(80), 
	area_m2 FLOAT NOT NULL, 
	rooms INTEGER, 
	bathrooms INTEGER, 
	floor INTEGER, 
	finishing VARCHAR(20), 
	view VARCHAR(20), 
	building_age INTEGER, 
	outdoor_area_m2 FLOAT, 
	governorate VARCHAR(60), 
	city VARCHAR(80) NOT NULL, 
	district VARCHAR(200), 
	compound VARCHAR(120), 
	lat FLOAT, 
	lon FLOAT, 
	geocode_precision VARCHAR(10) NOT NULL, 
	description TEXT, 
	is_synthetic BOOLEAN NOT NULL, 
	is_test BOOLEAN NOT NULL, 
	quality_flag VARCHAR(120) NOT NULL, 
	furnished VARCHAR(8), 
	PRIMARY KEY (id), 
	CONSTRAINT ck_use_type CHECK (use_type IN ('residential', 'commercial', 'office', 'industrial', 'hotel', 'land')), 
	CONSTRAINT ck_deal_type CHECK (deal_type IN ('sale', 'rent')), 
	CONSTRAINT ck_price_basis CHECK (price_basis IN ('asking', 'realized', 'gov_offer')), 
	CONSTRAINT ck_payment_type CHECK (payment_type IN ('cash', 'installments', 'unknown')), 
	CONSTRAINT ck_positive CHECK (area_m2 > 0 AND price_egp > 0), 
	CONSTRAINT ck_no_synthetic_test CHECK (NOT (is_synthetic AND is_test))
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
	id SERIAL NOT NULL, 
	started_at TIMESTAMP WITHOUT TIME ZONE, 
	finished_at TIMESTAMP WITHOUT TIME ZONE, 
	rows_in INTEGER, 
	rows_rejected INTEGER, 
	rows_duplicate INTEGER, 
	rows_flagged INTEGER, 
	rows_new INTEGER, 
	rows_removed INTEGER, 
	rows_total INTEGER, 
	PRIMARY KEY (id)
);

CREATE TABLE IF NOT EXISTS price_ranges (
	id SERIAL NOT NULL, 
	city VARCHAR(80), 
	use_type VARCHAR(12), 
	deal_type VARCHAR(10), 
	price_basis VARCHAR(12), 
	ppm2_min FLOAT, 
	ppm2_max FLOAT, 
	area_min FLOAT, 
	area_max FLOAT, 
	date DATE, 
	source_url TEXT, 
	note TEXT, 
	PRIMARY KEY (id)
);

ALTER TABLE listings ADD COLUMN IF NOT EXISTS geom geography(Point, 4326)
  GENERATED ALWAYS AS (ST_SetSRID(ST_MakePoint(lon, lat), 4326)::geography) STORED;
CREATE INDEX IF NOT EXISTS ix_listings_geom ON listings USING GIST (geom);
CREATE INDEX IF NOT EXISTS ix_listings_lookup ON listings (use_type, deal_type, city, listing_date);
CREATE OR REPLACE VIEW listings_train AS SELECT * FROM listings WHERE NOT is_test;
