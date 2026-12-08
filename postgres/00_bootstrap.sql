\set ON_ERROR_STOP on

CREATE EXTENSION IF NOT EXISTS pgcrypto;

DO $roles$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'data_owner') THEN
        CREATE ROLE data_owner NOLOGIN;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'masking_admin') THEN
        CREATE ROLE masking_admin NOLOGIN;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'masking_executor') THEN
        CREATE ROLE masking_executor NOLOGIN;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'masked_reader') THEN
        CREATE ROLE masked_reader NOLOGIN;
    END IF;
END
$roles$;

CREATE SCHEMA IF NOT EXISTS security_meta AUTHORIZATION postgres;
CREATE SCHEMA IF NOT EXISTS app AUTHORIZATION data_owner;
CREATE SCHEMA IF NOT EXISTS masked AUTHORIZATION masking_executor;
CREATE SCHEMA IF NOT EXISTS masked_copy AUTHORIZATION masking_executor;

REVOKE ALL ON SCHEMA security_meta, app, masked, masked_copy FROM PUBLIC;
GRANT USAGE ON SCHEMA security_meta TO masking_admin;
GRANT USAGE ON SCHEMA app TO masking_executor;
GRANT USAGE ON SCHEMA masked, masked_copy TO masked_reader;

CREATE TABLE IF NOT EXISTS security_meta.masking_secrets (
    secret_ref text PRIMARY KEY,
    secret_value bytea NOT NULL CHECK (octet_length(secret_value) >= 32),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    created_by name NOT NULL DEFAULT session_user
);

CREATE TABLE IF NOT EXISTS security_meta.column_classification (
    classification_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_schema name NOT NULL,
    source_table name NOT NULL,
    source_column name NOT NULL,
    is_sensitive boolean NOT NULL,
    data_category text,
    is_active boolean NOT NULL DEFAULT true,
    classification_version integer NOT NULL CHECK (classification_version > 0),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    created_by name NOT NULL DEFAULT session_user
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_active_column_classification
    ON security_meta.column_classification (source_schema, source_table, source_column)
    WHERE is_active;

CREATE TABLE IF NOT EXISTS security_meta.masking_rules (
    rule_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_schema name NOT NULL,
    source_table name NOT NULL,
    source_column name NOT NULL,
    mode text NOT NULL CHECK (mode IN ('dynamic', 'static')),
    strategy text NOT NULL CHECK (strategy IN ('mask', 'hash', 'replace', 'nullify', 'generate', 'encrypt')),
    expected_type text NOT NULL,
    domain_name text,
    secret_ref text REFERENCES security_meta.masking_secrets(secret_ref),
    params jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(params) = 'object'),
    is_active boolean NOT NULL DEFAULT true,
    rule_version integer NOT NULL CHECK (rule_version > 0),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    created_by name NOT NULL DEFAULT session_user,
    CHECK (strategy NOT IN ('hash', 'encrypt') OR secret_ref IS NOT NULL),
    CHECK (strategy <> 'hash' OR domain_name IS NOT NULL)
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_active_masking_rule
    ON security_meta.masking_rules (source_schema, source_table, source_column, mode)
    WHERE is_active;

CREATE INDEX IF NOT EXISTS ix_masking_rules_lookup
    ON security_meta.masking_rules (source_schema, source_table, mode, rule_version)
    WHERE is_active;

CREATE TABLE IF NOT EXISTS security_meta.masking_log (
    operation_id uuid PRIMARY KEY,
    initiated_by name NOT NULL,
    started_at timestamptz NOT NULL,
    finished_at timestamptz NOT NULL,
    mode text NOT NULL CHECK (mode IN ('dynamic', 'static')),
    source_schema name NOT NULL,
    source_table name NOT NULL,
    target_schema name NOT NULL,
    target_object name NOT NULL,
    rule_version integer NOT NULL,
    processed_rows bigint,
    status text NOT NULL CHECK (status IN ('succeeded', 'rejected', 'failed')),
    diagnostic_code text,
    duration_ms numeric(14, 3) NOT NULL CHECK (duration_ms >= 0)
);

REVOKE ALL ON ALL TABLES IN SCHEMA security_meta FROM PUBLIC;
GRANT SELECT ON security_meta.masking_secrets TO masking_executor;
GRANT SELECT, INSERT, UPDATE, DELETE ON security_meta.column_classification TO masking_admin;
GRANT SELECT, INSERT, UPDATE, DELETE ON security_meta.masking_rules TO masking_admin;
GRANT SELECT ON security_meta.masking_log TO masking_admin;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA security_meta TO masking_admin;

COMMENT ON TABLE security_meta.masking_secrets IS
    'Secret material is available only to the NOLOGIN view-owner service role and is referenced from masking_rules by secret_ref.';
COMMENT ON TABLE security_meta.column_classification IS
    'Every source column must be explicitly classified before a masked object can be published.';
COMMENT ON TABLE security_meta.masking_rules IS
    'Administrator-approved masking policy. ML suggestions are inserted here only after review.';
COMMENT ON TABLE security_meta.masking_log IS
    'Successful masking operations. Failed transactions must be logged by the external caller because PostgreSQL has no autonomous transactions.';
