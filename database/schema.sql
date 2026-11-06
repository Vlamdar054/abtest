-- Проміжна таблиця зберігає імпортований CSV без ключів та CHECK-обмежень.
DROP TABLE IF EXISTS player_logs;
DROP TABLE IF EXISTS player_logs_raw;

CREATE TABLE player_logs_raw (
    userid INTEGER,
    version TEXT,
    sum_gamerounds INTEGER,
    retention_1 INTEGER,
    retention_7 INTEGER
);

-- Фінальна таблиця містить лише дані, що пройшли Python-валідацію.
CREATE TABLE player_logs (
    userid INTEGER PRIMARY KEY,
    version TEXT NOT NULL CHECK (version IN ('gate_30', 'gate_40')),
    sum_gamerounds INTEGER NOT NULL CHECK (sum_gamerounds >= 0),
    retention_1 INTEGER NOT NULL CHECK (retention_1 IN (0, 1)),
    retention_7 INTEGER NOT NULL CHECK (retention_7 IN (0, 1))
);

CREATE INDEX idx_player_logs_version ON player_logs(version);
