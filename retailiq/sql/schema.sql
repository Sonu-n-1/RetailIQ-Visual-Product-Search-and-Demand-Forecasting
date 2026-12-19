DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS sales;
DROP TABLE IF EXISTS inventory;
DROP TABLE IF EXISTS forecasts;

CREATE TABLE products (
    product_id    INTEGER PRIMARY KEY,
    title         TEXT,
    category      TEXT,
    color         TEXT,
    pattern       TEXT,
    price         REAL,
    image_path    TEXT,
    blur_score    REAL,
    brightness    REAL,
    passed_qc     INTEGER DEFAULT 1,
    dominant_hex  TEXT,
    color_cluster INTEGER
);

CREATE TABLE sales (
    product_id INTEGER,
    week_start TEXT,
    units      INTEGER,
    price      REAL,
    promo      INTEGER,
    PRIMARY KEY (product_id, week_start)
);

CREATE TABLE inventory (
    product_id INTEGER PRIMARY KEY,
    stock      INTEGER
);

CREATE TABLE forecasts (
    product_id      INTEGER,
    horizon         INTEGER,
    week_start      TEXT,
    predicted_units REAL,
    model           TEXT,
    PRIMARY KEY (product_id, horizon)
);

CREATE INDEX idx_sales_week ON sales (week_start);
