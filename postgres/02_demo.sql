\set ON_ERROR_STOP on

CREATE TABLE IF NOT EXISTS app.customers (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    tenant_id integer NOT NULL,
    email varchar(254),
    full_name varchar(150),
    inn varchar(12),
    phone varchar(20),
    address text,
    internal_note text,
    identity_document text
);

ALTER TABLE app.customers OWNER TO data_owner;
ALTER TABLE app.customers ENABLE ROW LEVEL SECURITY;
ALTER TABLE app.customers FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_scope ON app.customers;
CREATE POLICY tenant_scope ON app.customers
    FOR SELECT
    TO masking_executor
    USING (
        tenant_id = nullif(current_setting('app.tenant_id', true), '')::integer
    );

GRANT SELECT ON app.customers TO masking_executor;

INSERT INTO app.customers (tenant_id, email, full_name, inn, phone, address, internal_note, identity_document)
SELECT * FROM (VALUES
    (1, 'alice@example.com', 'Алиса Смирнова', '770123456789', '+79991234567', 'Москва, ул. Тестовая, 1', 'VIP client', 'passport-alice-001'),
    (1, 'boris@example.com', 'Борис Иванов', '780987654321', '+79997654321', 'Санкт-Петербург, Невский пр., 2', NULL, 'passport-boris-002'),
    (2, 'carol@example.com', 'Карина Петрова', '500111222333', '+79881112233', 'Казань, ул. Учебная, 3', 'Payment dispute', 'passport-carol-003')
) AS seed(tenant_id, email, full_name, inn, phone, address, internal_note, identity_document)
WHERE NOT EXISTS (SELECT 1 FROM app.customers);

INSERT INTO security_meta.masking_secrets (secret_ref, secret_value)
VALUES
    ('demo_hmac_v1', gen_random_bytes(32)),
    ('demo_encrypt_v1', gen_random_bytes(32)),
    ('pgcrypto_key_v1', gen_random_bytes(32))
ON CONFLICT (secret_ref) DO NOTHING;

INSERT INTO security_meta.column_classification (
    source_schema, source_table, source_column, is_sensitive,
    data_category, is_active, classification_version
) VALUES
    ('app', 'customers', 'id', false, 'technical_identifier', true, 1),
    ('app', 'customers', 'tenant_id', false, 'tenant_partition', true, 1),
    ('app', 'customers', 'email', true, 'contact', true, 1),
    ('app', 'customers', 'full_name', true, 'personal_name', true, 1),
    ('app', 'customers', 'inn', true, 'tax_identifier', true, 1),
    ('app', 'customers', 'phone', true, 'contact', true, 1),
    ('app', 'customers', 'address', true, 'location', true, 1),
    ('app', 'customers', 'internal_note', true, 'free_text', true, 1),
    ('app', 'customers', 'identity_document', true, 'identity_document', true, 1)
ON CONFLICT (source_schema, source_table, source_column) WHERE is_active DO NOTHING;

INSERT INTO security_meta.masking_rules (
    source_schema, source_table, source_column, mode, strategy,
    expected_type, domain_name, secret_ref, params, is_active, rule_version
) VALUES
    ('app', 'customers', 'email', 'dynamic', 'mask', 'text', NULL, NULL,
        '{"pattern":"email_prefix_domain","keep_prefix":1,"keep_domain":true,"mask_char":"*"}', true, 1),
    ('app', 'customers', 'full_name', 'dynamic', 'mask', 'text', NULL, NULL,
        '{"pattern":"prefix","keep_prefix":1,"keep_suffix":0,"mask_char":"*"}', true, 1),
    ('app', 'customers', 'inn', 'dynamic', 'mask', 'text', NULL, NULL,
        '{"pattern":"tail_digits","keep_suffix":4,"mask_char":"*"}', true, 1),
    ('app', 'customers', 'phone', 'dynamic', 'mask', 'text', NULL, NULL,
        '{"pattern":"tail_digits","keep_suffix":4,"mask_char":"*"}', true, 1),
    ('app', 'customers', 'address', 'dynamic', 'nullify', 'text', NULL, NULL,
        '{"null_behavior":"always_null"}', true, 1),
    ('app', 'customers', 'internal_note', 'dynamic', 'nullify', 'text', NULL, NULL,
        '{"null_behavior":"always_null"}', true, 1),
    ('app', 'customers', 'identity_document', 'dynamic', 'mask', 'text', NULL, NULL,
        '{"pattern":"full_redaction","fixed_length":12,"mask_char":"*"}', true, 1),
    ('app', 'customers', 'email', 'static', 'generate', 'text', NULL, NULL,
        '{"generator":"synthetic_email_rfc2606"}', true, 1),
    ('app', 'customers', 'full_name', 'static', 'generate', 'text', NULL, NULL,
        '{"generator":"synthetic_person_name"}', true, 1),
    ('app', 'customers', 'inn', 'static', 'hash', 'text', 'customer_identity', 'demo_hmac_v1',
        '{"algorithm":"hmac-sha256","encoding":"hex"}', true, 1),
    ('app', 'customers', 'phone', 'static', 'generate', 'text', NULL, NULL,
        '{"generator":"synthetic_ru_phone"}', true, 1),
    ('app', 'customers', 'address', 'static', 'replace', 'text', NULL, NULL,
        '{"replacement":"REDACTED"}', true, 1),
    ('app', 'customers', 'internal_note', 'static', 'nullify', 'text', NULL, NULL,
        '{"null_behavior":"always_null"}', true, 1),
    ('app', 'customers', 'identity_document', 'static', 'encrypt', 'bytea', NULL, 'demo_encrypt_v1',
        '{"cipher":"pgp_sym_encrypt","cipher_options":"cipher-algo=aes256"}', true, 1)
ON CONFLICT (source_schema, source_table, source_column, mode) WHERE is_active DO NOTHING;

COMMENT ON TABLE app.customers IS
    'Synthetic coursework data. RLS filters rows by the session setting app.tenant_id.';
