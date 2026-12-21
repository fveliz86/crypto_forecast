WITH numbered_days AS (
    SELECT 
        coin_id,
        date,
        price_usd,
        LAG(date, 1) OVER w as date_1day_ago,
        LAG(price_usd, 1) OVER w as price_1day_ago,
        LAG(date, 2) OVER w as date_2days_ago,
        LAG(price_usd, 2) OVER w as price_2days_ago,
        LAG(date, 3) OVER w as date_3days_ago,
        LAG(price_usd, 3) OVER w as price_3days_ago,
        LEAD(date, 1) OVER w as date_next_day,
        LEAD(price_usd, 1) OVER w as price_next_day
    FROM price_table
    WINDOW w AS (PARTITION BY coin_id ORDER BY date)
),
drop_streaks AS (
    SELECT 
        coin_id,
        date,
        price_usd as end_drop_price,
        price_next_day as recovery_price
    FROM numbered_days
    WHERE 
        -- Verificar caídas consecutivas
        price_usd < price_1day_ago 
        AND price_1day_ago < price_2days_ago
        AND price_2days_ago < price_3days_ago
        -- Verificar que sean días CONSECUTIVOS
        AND date = date_1day_ago + INTERVAL '1 day'
        AND date_1day_ago = date_2days_ago + INTERVAL '1 day'
        AND date_2days_ago = date_3days_ago + INTERVAL '1 day'
        -- Verificar que la recuperación sea al día siguiente
        AND date_next_day = date + INTERVAL '1 day'
        AND price_next_day IS NOT NULL
)
SELECT 
A.coin_id,
B.market_cap_usd,
AVG(recovery_price - end_drop_price) as avg_price_increase,
AVG((recovery_price - end_drop_price) / end_drop_price * 100) as avg_percent_increase
FROM drop_streaks A
left join
(
    SELECT
    coin_id,
    market_cap_usd
    FROM
    (
        SELECT 
        coin_id,
        date,
        CAST(json_data#>>'{price,market_data,market_cap,usd}' AS NUMERIC) as market_cap_usd,
        row_number() over (PARTITION BY coin_id ORDER BY date desc) as rn
        FROM price_table
    )
    WHERE rn=1
)B on B.coin_id=A.coin_id
GROUP BY 1,2