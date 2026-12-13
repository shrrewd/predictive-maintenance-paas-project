-- ============================================================================
-- Predictive Maintenance System — Database Initialization
-- Script 4/5: Retention Policies & Continuous Aggregates
-- ============================================================================

-- Use 1-hour chunks on high-volume streaming hypertables so expired data
-- drops cleanly in small increments without accumulating gigabytes on disk.
SELECT set_chunk_time_interval('sensor_readings',     INTERVAL '1 hour');
SELECT set_chunk_time_interval('engineered_features', INTERVAL '1 hour');
SELECT set_chunk_time_interval('predictions',         INTERVAL '1 hour');

-- Retention policies: keep 2 hours of high-frequency telemetry & predictions,
-- checked every 30 minutes.
SELECT add_retention_policy('sensor_readings',     INTERVAL '2 hours', schedule_interval => INTERVAL '30 minutes', if_not_exists => TRUE);
SELECT add_retention_policy('engineered_features', INTERVAL '2 hours', schedule_interval => INTERVAL '30 minutes', if_not_exists => TRUE);
SELECT add_retention_policy('predictions',         INTERVAL '2 hours', schedule_interval => INTERVAL '30 minutes', if_not_exists => TRUE);

-- Periodic cleanup for relational alerts table (keep last 6 hours).
CREATE OR REPLACE PROCEDURE prune_old_alerts(job_id INT, config JSONB)
LANGUAGE plpgsql AS $$
DECLARE
    retention INTERVAL := COALESCE((config->>'drop_after')::interval, INTERVAL '6 hours');
BEGIN
    DELETE FROM alerts WHERE triggered_at < NOW() - retention;
END;
$$;

SELECT delete_job(job_id) FROM timescaledb_information.jobs WHERE proc_name = 'prune_old_alerts';
SELECT add_job('prune_old_alerts', '30 minutes', config => '{"drop_after": "6 hours"}'::jsonb);

-- Continuous aggregate: 1-minute sensor averages
CREATE MATERIALIZED VIEW IF NOT EXISTS sensor_readings_1m
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 minute', time) AS bucket,
    equipment_id,
    AVG((sensor_readings->>'sensor_2')::float)  AS avg_temperature_2,
    AVG((sensor_readings->>'sensor_3')::float)  AS avg_temperature_3,
    AVG((sensor_readings->>'sensor_4')::float)  AS avg_pressure_4,
    MAX((sensor_readings->>'sensor_2')::float)  AS max_temperature_2,
    MIN((sensor_readings->>'sensor_2')::float)  AS min_temperature_2,
    COUNT(*) AS sample_count
FROM sensor_readings
GROUP BY bucket, equipment_id;

-- Continuous aggregate: 1-hour sensor averages
CREATE MATERIALIZED VIEW IF NOT EXISTS sensor_readings_1h
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 hour', time) AS bucket,
    equipment_id,
    AVG((sensor_readings->>'sensor_2')::float)  AS avg_temperature_2,
    AVG((sensor_readings->>'sensor_3')::float)  AS avg_temperature_3,
    MAX((sensor_readings->>'sensor_2')::float)  AS max_temperature_2,
    COUNT(*) AS sample_count
FROM sensor_readings
GROUP BY bucket, equipment_id;

DO $$ BEGIN RAISE NOTICE '04-create-retention-policies: 1h chunks, 2h retention, alert pruning, and continuous aggregates configured'; END $$;
