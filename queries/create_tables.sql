DROP TABLE IF EXISTS price_table;
CREATE TABLE IF NOT EXISTS price_table (
    coin_id VARCHAR(20),
    price_usd FLOAT,
    date DATE,
    json_data JSONB,
    PRIMARY KEY (coin_id, date)
);

DROP TABLE IF EXISTS min_max_table;
CREATE TABLE IF NOT EXISTS min_max_table (
    coin_id VARCHAR(20),
    year_month INT,
    max_price_usd FLOAT,
    min_price_usd FLOAT,
    PRIMARY KEY (coin_id, year_month)
);