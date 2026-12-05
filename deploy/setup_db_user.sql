-- Restricted MySQL application user for AcciRisk
-- Run as MySQL root/admin AFTER running: sudo mysql < database.sql
-- Replace REPLACE_WITH_STRONG_APP_PASSWORD before executing.

CREATE USER IF NOT EXISTS 'saferoute_app'@'127.0.0.1'
  IDENTIFIED BY 'REPLACE_WITH_STRONG_APP_PASSWORD';

CREATE USER IF NOT EXISTS 'saferoute_app'@'localhost'
  IDENTIFIED BY 'REPLACE_WITH_STRONG_APP_PASSWORD';

-- 1. Historical accidents table: strictly read-only at runtime
GRANT SELECT ON saferoute_simple.accidents TO 'saferoute_app'@'127.0.0.1';
GRANT SELECT ON saferoute_simple.accidents TO 'saferoute_app'@'localhost';

-- 2. Users table: read/create accounts only (no DELETE or schema changes)
GRANT SELECT, INSERT ON saferoute_simple.users TO 'saferoute_app'@'127.0.0.1';
GRANT SELECT, INSERT ON saferoute_simple.users TO 'saferoute_app'@'localhost';

-- 3. Predictions audit log: read, insert, update notes, delete entries
GRANT SELECT, INSERT, UPDATE, DELETE ON saferoute_simple.predictions TO 'saferoute_app'@'127.0.0.1';
GRANT SELECT, INSERT, UPDATE, DELETE ON saferoute_simple.predictions TO 'saferoute_app'@'localhost';

-- 4. Investigations desk: read, insert concerns, update officer responses
GRANT SELECT, INSERT, UPDATE ON saferoute_simple.investigations TO 'saferoute_app'@'127.0.0.1';
GRANT SELECT, INSERT, UPDATE ON saferoute_simple.investigations TO 'saferoute_app'@'localhost';

FLUSH PRIVILEGES;
