SELECT 
coin_id,
extract (year from date)*100+extract (month from date) year_month,
avg(price_usd) avg_price_usd
FROM price_table
group by 1,2