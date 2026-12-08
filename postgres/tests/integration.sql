\set ON_ERROR_STOP on

DROP VIEW IF EXISTS masked.customers_support;
DROP TABLE IF EXISTS masked_copy.customers_static;
DROP TABLE IF EXISTS app.validation_probe;

-- The browser demo can legitimately change active recommendations.  Reset the
-- fixture so this test remains repeatable after any interactive workflow.
UPDATE security_meta.masking_rules
   SET is_active = false
 WHERE source_schema = 'app'
   AND source_table = 'customers'
   AND is_active;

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
        '{"cipher":"pgp_sym_encrypt","cipher_options":"cipher-algo=aes256"}', true, 1);

CREATE TABLE app.validation_probe (id bigint PRIMARY KEY, secret_text text);

DO $fail_closed_test$
BEGIN
    IF NOT EXISTS (
        SELECT 1
          FROM security_meta.validate_masking_rules('app.validation_probe'::regclass, 'dynamic', 1)
         WHERE issue_code = 'unclassified_column'
    ) THEN
        RAISE EXCEPTION 'unclassified source columns were not rejected';
    END IF;
END
$fail_closed_test$;

DROP TABLE app.validation_probe;

SELECT security_meta.build_masked_view(
    'app.customers'::regclass,
    'masked',
    'customers_support',
    1
);

SELECT security_meta.build_masked_copy(
    'app.customers'::regclass,
    'masked_copy',
    'customers_static',
    1
);

DO $test$
DECLARE
    v_count integer;
    v_source_email text;
    v_copy_email text;
    v_hash text;
    v_cipher bytea;
    v_plaintext text;
    v_conflict_rejected boolean := false;
BEGIN
    IF has_table_privilege('masked_reader', 'app.customers', 'SELECT') THEN
        RAISE EXCEPTION 'masked_reader unexpectedly has direct source access';
    END IF;
    IF has_table_privilege('masked_reader', 'security_meta.masking_secrets', 'SELECT') THEN
        RAISE EXCEPTION 'masked_reader unexpectedly has secret access';
    END IF;

    SELECT count(*) INTO v_count FROM masked_copy.customers_static;
    IF v_count <> 3 THEN
        RAISE EXCEPTION 'static copy row count mismatch: %', v_count;
    END IF;

    SELECT email INTO v_source_email FROM app.customers WHERE id = 1;
    SELECT email, inn INTO v_copy_email, v_hash FROM masked_copy.customers_static WHERE id = 1;
    IF v_copy_email = v_source_email OR v_copy_email NOT LIKE 'anon_%@example.test' THEN
        RAISE EXCEPTION 'email was not synthesized safely: %', v_copy_email;
    END IF;
    IF length(v_hash) <> 64 OR v_hash !~ '^[0-9a-f]{64}$' THEN
        RAISE EXCEPTION 'INN HMAC has unexpected format: %', v_hash;
    END IF;
    IF EXISTS (SELECT 1 FROM masked_copy.customers_static WHERE address <> 'REDACTED') THEN
        RAISE EXCEPTION 'static address replacement failed';
    END IF;
    IF EXISTS (SELECT 1 FROM masked_copy.customers_static WHERE internal_note IS NOT NULL) THEN
        RAISE EXCEPTION 'static nullify failed';
    END IF;
    SELECT identity_document INTO v_cipher FROM masked_copy.customers_static WHERE id = 1;
    SELECT public.pgp_sym_decrypt(v_cipher, encode(secret_value, 'hex'))
      INTO v_plaintext
      FROM security_meta.masking_secrets
     WHERE secret_ref = 'demo_encrypt_v1';
    IF v_plaintext <> 'passport-alice-001' OR v_cipher = convert_to(v_plaintext, 'UTF8') THEN
        RAISE EXCEPTION 'reversible encryption check failed';
    END IF;
    IF (SELECT email FROM app.customers WHERE id = 1) <> 'alice@example.com' THEN
        RAISE EXCEPTION 'source table was modified';
    END IF;
    IF (SELECT count(*) FROM security_meta.masking_log WHERE status = 'succeeded') < 2 THEN
        RAISE EXCEPTION 'operation audit entries are missing';
    END IF;
    IF pg_get_viewdef('masked.customers_support'::regclass, true) ~* 'select\s+\*' THEN
        RAISE EXCEPTION 'dynamic view unexpectedly contains SELECT *';
    END IF;

    BEGIN
        PERFORM security_meta.build_masked_copy(
            'app.customers'::regclass,
            'masked_copy',
            'customers_static',
            1
        );
    EXCEPTION WHEN duplicate_table THEN
        v_conflict_rejected := true;
    END;
    IF NOT v_conflict_rejected THEN
        RAISE EXCEPTION 'existing static target was overwritten instead of rejected';
    END IF;
END
$test$;

SET ROLE masked_reader;
SET app.tenant_id = '1';

DO $reader_test$
DECLARE
    v_count integer;
    v_email text;
    v_address text;
    v_document text;
BEGIN
    SELECT count(*) INTO v_count FROM masked.customers_support;
    IF v_count <> 2 THEN
        RAISE EXCEPTION 'RLS expected 2 tenant rows, received %', v_count;
    END IF;

    SELECT email, address, identity_document INTO v_email, v_address, v_document
      FROM masked.customers_support
     WHERE id = 1;
    IF v_email = 'alice@example.com' OR v_email NOT LIKE 'a%@example.com' THEN
        RAISE EXCEPTION 'dynamic email mask failed: %', v_email;
    END IF;
    IF v_address IS NOT NULL THEN
        RAISE EXCEPTION 'dynamic address nullify failed';
    END IF;
    IF v_document <> '************' THEN
        RAISE EXCEPTION 'dynamic identity document redaction failed: %', v_document;
    END IF;
END
$reader_test$;

RESET ROLE;

SELECT 'PostgreSQL integration tests passed' AS result;
