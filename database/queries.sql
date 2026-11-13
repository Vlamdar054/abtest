-- query: group_summary
-- Кількість гравців та середні показники за версіями.
SELECT
    version,
    COUNT(*) AS players,
    AVG(sum_gamerounds) AS mean_gamerounds,
    AVG(retention_1) AS retention_1_rate,
    AVG(retention_7) AS retention_7_rate
FROM player_logs
GROUP BY version
ORDER BY version;

-- query: percentile_95
-- Емпіричний 95-й перцентиль sum_gamerounds за CUME_DIST.
-- MIN(value) серед рядків із CUME_DIST >= 0.95 повертає перше значення,
-- для якого накопичена частка досягає/перевищує 95%.
WITH ranked AS (
    SELECT
        version,
        sum_gamerounds,
        CUME_DIST() OVER (
            PARTITION BY version ORDER BY sum_gamerounds
        ) AS cumulative_share
    FROM player_logs
)
SELECT version, MIN(sum_gamerounds) AS percentile_95
FROM ranked
WHERE cumulative_share >= 0.95
GROUP BY version
ORDER BY version;

-- query: top_players
-- Топ-1% гравців усередині кожної версії за кількістю раундів.
-- DENSE_RANK ранжує унікальні значення; це не метод обчислення перцентиля.
WITH ranked AS (
    SELECT
        userid,
        version,
        sum_gamerounds,
        CUME_DIST() OVER (
            PARTITION BY version ORDER BY sum_gamerounds DESC
        ) AS cumulative_share_from_top,
        DENSE_RANK() OVER (
            PARTITION BY version ORDER BY sum_gamerounds DESC
        ) AS rounds_rank
    FROM player_logs
)
SELECT userid, version, sum_gamerounds, rounds_rank
FROM ranked
WHERE cumulative_share_from_top <= 0.01
ORDER BY version, sum_gamerounds DESC;
