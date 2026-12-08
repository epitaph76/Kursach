\set ON_ERROR_STOP on

CREATE OR REPLACE FUNCTION security_meta.validate_masking_rules(
    p_source regclass,
    p_mode text,
    p_rule_version integer
) RETURNS TABLE (
    severity text,
    issue_code text,
    source_column name,
    detail text
)
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, security_meta
AS $function$
DECLARE
    v_schema name;
    v_table name;
BEGIN
    IF p_mode NOT IN ('dynamic', 'static') THEN
        RAISE EXCEPTION 'Unsupported masking mode: %', p_mode USING ERRCODE = '22023';
    END IF;
    IF p_rule_version < 1 THEN
        RAISE EXCEPTION 'rule_version must be positive' USING ERRCODE = '22023';
    END IF;

    SELECT n.nspname, c.relname
      INTO STRICT v_schema, v_table
      FROM pg_class c
      JOIN pg_namespace n ON n.oid = c.relnamespace
     WHERE c.oid = p_source
       AND c.relkind IN ('r', 'p');

    RETURN QUERY
    SELECT 'error', 'unclassified_column', a.attname,
           format('Column %I.%I.%I has no active classification', v_schema, v_table, a.attname)
      FROM pg_attribute a
     WHERE a.attrelid = p_source
       AND a.attnum > 0
       AND NOT a.attisdropped
       AND NOT EXISTS (
           SELECT 1
             FROM security_meta.column_classification cc
            WHERE cc.source_schema = v_schema
              AND cc.source_table = v_table
              AND cc.source_column = a.attname
              AND cc.is_active
       );

    RETURN QUERY
    SELECT 'error', 'missing_rule', cc.source_column,
           format('Sensitive column %I requires an active %s rule at version %s', cc.source_column, p_mode, p_rule_version)
      FROM security_meta.column_classification cc
     WHERE cc.source_schema = v_schema
       AND cc.source_table = v_table
       AND cc.is_active
       AND cc.is_sensitive
       AND NOT EXISTS (
           SELECT 1
             FROM security_meta.masking_rules mr
            WHERE mr.source_schema = v_schema
              AND mr.source_table = v_table
              AND mr.source_column = cc.source_column
              AND mr.mode = p_mode
              AND mr.rule_version = p_rule_version
              AND mr.is_active
       );

    RETURN QUERY
    SELECT 'error', 'rule_for_non_sensitive_column', mr.source_column,
           format('Column %I is classified as non-sensitive but has an active masking rule', mr.source_column)
      FROM security_meta.masking_rules mr
      JOIN security_meta.column_classification cc
        ON cc.source_schema = mr.source_schema
       AND cc.source_table = mr.source_table
       AND cc.source_column = mr.source_column
       AND cc.is_active
     WHERE mr.source_schema = v_schema
       AND mr.source_table = v_table
       AND mr.mode = p_mode
       AND mr.rule_version = p_rule_version
       AND mr.is_active
       AND NOT cc.is_sensitive;

    RETURN QUERY
    SELECT 'error', 'rule_column_missing', mr.source_column,
           format('Rule references missing column %I.%I.%I', v_schema, v_table, mr.source_column)
      FROM security_meta.masking_rules mr
     WHERE mr.source_schema = v_schema
       AND mr.source_table = v_table
       AND mr.mode = p_mode
       AND mr.rule_version = p_rule_version
       AND mr.is_active
       AND NOT EXISTS (
           SELECT 1 FROM pg_attribute a
            WHERE a.attrelid = p_source
              AND a.attname = mr.source_column
              AND a.attnum > 0
              AND NOT a.attisdropped
       );

    RETURN QUERY
    SELECT 'error', 'mask_requires_text', mr.source_column,
           format('Strategy mask is incompatible with PostgreSQL type %s', format_type(a.atttypid, a.atttypmod))
      FROM security_meta.masking_rules mr
      JOIN pg_attribute a
        ON a.attrelid = p_source
       AND a.attname = mr.source_column
       AND a.attnum > 0
       AND NOT a.attisdropped
      JOIN pg_type t ON t.oid = a.atttypid
     WHERE mr.source_schema = v_schema
       AND mr.source_table = v_table
       AND mr.mode = p_mode
       AND mr.rule_version = p_rule_version
       AND mr.is_active
       AND mr.strategy = 'mask'
       AND t.typcategory <> 'S';

    RETURN QUERY
    SELECT 'error', 'nullify_not_null', mr.source_column,
           format('Strategy nullify cannot be used for NOT NULL column %I', mr.source_column)
      FROM security_meta.masking_rules mr
      JOIN pg_attribute a
        ON a.attrelid = p_source
       AND a.attname = mr.source_column
       AND a.attnum > 0
       AND NOT a.attisdropped
     WHERE mr.source_schema = v_schema
       AND mr.source_table = v_table
       AND mr.mode = p_mode
       AND mr.rule_version = p_rule_version
       AND mr.is_active
       AND mr.strategy = 'nullify'
       AND a.attnotnull;

    RETURN QUERY
    SELECT 'error', 'unsafe_key_strategy', mr.source_column,
           format('Static strategy %s cannot safely preserve key column %I', mr.strategy, mr.source_column)
      FROM security_meta.masking_rules mr
      JOIN pg_attribute a
        ON a.attrelid = p_source
       AND a.attname = mr.source_column
       AND a.attnum > 0
       AND NOT a.attisdropped
     WHERE mr.source_schema = v_schema
       AND mr.source_table = v_table
       AND mr.mode = 'static'
       AND p_mode = 'static'
       AND mr.rule_version = p_rule_version
       AND mr.is_active
       AND mr.strategy IN ('replace', 'nullify', 'generate')
       AND EXISTS (
           SELECT 1
             FROM pg_index i
            WHERE i.indrelid = p_source
              AND (i.indisprimary OR i.indisunique)
              AND a.attnum = ANY(i.indkey)
       );

    RETURN QUERY
    SELECT 'error', 'secret_unavailable', mr.source_column,
           format('Strategy %s requires an existing secret reference', mr.strategy)
      FROM security_meta.masking_rules mr
     WHERE mr.source_schema = v_schema
       AND mr.source_table = v_table
       AND mr.mode = p_mode
       AND mr.rule_version = p_rule_version
       AND mr.is_active
       AND mr.strategy IN ('hash', 'encrypt')
       AND NOT EXISTS (
           SELECT 1 FROM security_meta.masking_secrets ms
            WHERE ms.secret_ref = mr.secret_ref
       );
END
$function$;

REVOKE ALL ON FUNCTION security_meta.validate_masking_rules(regclass, text, integer) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION security_meta.validate_masking_rules(regclass, text, integer) TO masking_admin;

CREATE OR REPLACE FUNCTION security_meta.render_mask_expression(
    p_rule security_meta.masking_rules,
    p_source_type text,
    p_source_alias name DEFAULT 'src'
) RETURNS text
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = pg_catalog, security_meta
AS $function$
DECLARE
    v_col text := format('%I.%I', p_source_alias, p_rule.source_column);
    v_text text := format('(%s)::text', v_col);
    v_pattern text := coalesce(p_rule.params ->> 'pattern', 'prefix');
    v_mask_char text := left(coalesce(p_rule.params ->> 'mask_char', '*'), 1);
    v_keep_prefix integer := coalesce((p_rule.params ->> 'keep_prefix')::integer, 2);
    v_keep_suffix integer := coalesce((p_rule.params ->> 'keep_suffix')::integer, 0);
    v_fixed_length integer := coalesce((p_rule.params ->> 'fixed_length')::integer, 8);
    v_generator text := coalesce(p_rule.params ->> 'generator', 'format_preserving_template');
    v_core text;
BEGIN
    CASE p_rule.strategy
        WHEN 'nullify' THEN
            RETURN format('NULL::%s', p_source_type);
        WHEN 'hash' THEN
            v_core := format(
                'encode(public.hmac(convert_to(%1$s, ''UTF8''), public.hmac(convert_to(%2$L, ''UTF8''), (SELECT ms.secret_value FROM security_meta.masking_secrets AS ms WHERE ms.secret_ref = %3$L), ''sha256''), ''sha256''), ''hex'')',
                v_text, p_rule.domain_name, p_rule.secret_ref
            );
        WHEN 'encrypt' THEN
            v_core := format(
                'public.pgp_sym_encrypt(%1$s, encode((SELECT ms.secret_value FROM security_meta.masking_secrets AS ms WHERE ms.secret_ref = %2$L), ''hex''), ''cipher-algo=aes256'')',
                v_text, p_rule.secret_ref
            );
        WHEN 'replace' THEN
            v_core := format('%L', coalesce(p_rule.params ->> 'replacement', 'REDACTED'));
        WHEN 'mask' THEN
            IF v_pattern = 'full_redaction' THEN
                v_core := format('repeat(%L, %s)', v_mask_char, greatest(v_fixed_length, 1));
            ELSIF v_pattern = 'email_prefix_domain' THEN
                v_core := format(
                    'CASE WHEN position(''@'' in %1$s) > 1 THEN left(%1$s, %2$s) || repeat(%3$L, greatest(position(''@'' in %1$s) - %2$s - 1, 1)) || substring(%1$s from position(''@'' in %1$s)) ELSE repeat(%3$L, greatest(length(%1$s), 1)) END',
                    v_text, greatest(v_keep_prefix, 0), v_mask_char
                );
            ELSIF v_pattern = 'tail_digits' THEN
                v_core := format(
                    'repeat(%1$L, greatest(length(%2$s) - %3$s, 1)) || right(%2$s, %3$s)',
                    v_mask_char, v_text, greatest(v_keep_suffix, 0)
                );
            ELSE
                v_core := format(
                    'left(%1$s, %2$s) || repeat(%3$L, greatest(length(%1$s) - %2$s - %4$s, 1)) || CASE WHEN %4$s > 0 THEN right(%1$s, %4$s) ELSE '''' END',
                    v_text, greatest(v_keep_prefix, 0), v_mask_char, greatest(v_keep_suffix, 0)
                );
            END IF;
        WHEN 'generate' THEN
            IF v_generator = 'synthetic_email_rfc2606' THEN
                v_core := format('''anon_'' || left(md5(%s || %L), 12) || ''@example.test''', v_text, p_rule.rule_id::text);
            ELSIF v_generator = 'synthetic_ru_phone' THEN
                v_core := format('''+7999'' || lpad((((''x'' || left(md5(%s || %L), 8))::bit(32)::bigint %% 10000000))::text, 7, ''0'')', v_text, p_rule.rule_id::text);
            ELSIF v_generator = 'synthetic_person_name' THEN
                v_core := format('''Тестовый Пользователь '' || left(md5(%s || %L), 6)', v_text, p_rule.rule_id::text);
            ELSIF v_generator = 'synthetic_date_shift' AND p_source_type ~* '^(date|timestamp)' THEN
                v_core := format('(%s::date + ((get_byte(public.digest(convert_to(%s || %L, ''UTF8''), ''sha256''), 0) %% 61) - 30))::date', v_col, v_text, p_rule.rule_id::text);
            ELSE
                v_core := format('''synthetic_'' || left(md5(%s || %L), 16)', v_text, p_rule.rule_id::text);
            END IF;
        ELSE
            RAISE EXCEPTION 'Unsupported masking strategy: %', p_rule.strategy USING ERRCODE = '22023';
    END CASE;

    IF p_rule.strategy = 'encrypt' THEN
        RETURN format('CASE WHEN %1$s IS NULL THEN NULL ELSE %2$s END', v_col, v_core);
    END IF;

    RETURN format(
        'CASE WHEN %1$s IS NULL THEN NULL WHEN %2$s = '''' THEN '''' ELSE %3$s END',
        v_col, v_text, v_core
    );
END
$function$;

REVOKE ALL ON FUNCTION security_meta.render_mask_expression(security_meta.masking_rules, text, name) FROM PUBLIC;

CREATE OR REPLACE FUNCTION security_meta.build_masked_view(
    p_source regclass,
    p_target_schema name,
    p_target_view name,
    p_rule_version integer
) RETURNS uuid
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, security_meta
AS $function$
DECLARE
    v_source_schema name;
    v_source_table name;
    v_select_list text;
    v_errors text;
    v_operation_id uuid := gen_random_uuid();
    v_started_at timestamptz := clock_timestamp();
BEGIN
    IF p_target_schema <> 'masked' THEN
        RAISE EXCEPTION 'Dynamic views may only be published in schema masked' USING ERRCODE = '42501';
    END IF;

    SELECT n.nspname, c.relname
      INTO STRICT v_source_schema, v_source_table
      FROM pg_class c
      JOIN pg_namespace n ON n.oid = c.relnamespace
     WHERE c.oid = p_source
       AND c.relkind IN ('r', 'p');

    PERFORM pg_advisory_xact_lock(hashtextextended(format('%s.%s', p_target_schema, p_target_view), 0));

    SELECT string_agg(format('%s[%s]: %s', issue_code, coalesce(source_column::text, '-'), detail), E'\n')
      INTO v_errors
      FROM security_meta.validate_masking_rules(p_source, 'dynamic', p_rule_version)
     WHERE severity = 'error';

    IF v_errors IS NOT NULL THEN
        RAISE EXCEPTION 'Masking rule validation failed:%', E'\n' || v_errors USING ERRCODE = '22023';
    END IF;

    SELECT string_agg(
               CASE
                   WHEN cc.is_sensitive THEN
                       format('%s AS %I', security_meta.render_mask_expression(mr, format_type(a.atttypid, a.atttypmod), 'src'), a.attname)
                   ELSE format('src.%I', a.attname)
               END,
               ', ' ORDER BY a.attnum
           )
      INTO STRICT v_select_list
      FROM pg_attribute a
      JOIN security_meta.column_classification cc
        ON cc.source_schema = v_source_schema
       AND cc.source_table = v_source_table
       AND cc.source_column = a.attname
       AND cc.is_active
      LEFT JOIN security_meta.masking_rules mr
        ON mr.source_schema = v_source_schema
       AND mr.source_table = v_source_table
       AND mr.source_column = a.attname
       AND mr.mode = 'dynamic'
       AND mr.rule_version = p_rule_version
       AND mr.is_active
     WHERE a.attrelid = p_source
       AND a.attnum > 0
       AND NOT a.attisdropped;

    EXECUTE format(
        'CREATE OR REPLACE VIEW %I.%I WITH (security_barrier=true) AS SELECT %s FROM %I.%I AS src',
        p_target_schema, p_target_view, v_select_list, v_source_schema, v_source_table
    );
    EXECUTE format('ALTER VIEW %I.%I OWNER TO masking_executor', p_target_schema, p_target_view);
    EXECUTE format('REVOKE ALL ON %I.%I FROM PUBLIC', p_target_schema, p_target_view);
    EXECUTE format('GRANT SELECT ON %I.%I TO masked_reader', p_target_schema, p_target_view);

    INSERT INTO security_meta.masking_log (
        operation_id, initiated_by, started_at, finished_at, mode,
        source_schema, source_table, target_schema, target_object,
        rule_version, processed_rows, status, diagnostic_code, duration_ms
    ) VALUES (
        v_operation_id, session_user, v_started_at, clock_timestamp(), 'dynamic',
        v_source_schema, v_source_table, p_target_schema, p_target_view,
        p_rule_version, NULL, 'succeeded', 'view_published',
        extract(epoch FROM (clock_timestamp() - v_started_at)) * 1000
    );

    RETURN v_operation_id;
END
$function$;

CREATE OR REPLACE FUNCTION security_meta.build_masked_copy(
    p_source regclass,
    p_target_schema name,
    p_target_table name,
    p_rule_version integer
) RETURNS uuid
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = pg_catalog, security_meta
AS $function$
DECLARE
    v_source_schema name;
    v_source_table name;
    v_select_list text;
    v_errors text;
    v_operation_id uuid := gen_random_uuid();
    v_started_at timestamptz := clock_timestamp();
    v_staging_table name := left(p_target_table::text, 40) || '__building_' || left(replace(v_operation_id::text, '-', ''), 12);
    v_rows bigint;
BEGIN
    IF p_target_schema <> 'masked_copy' THEN
        RAISE EXCEPTION 'Static copies may only be published in schema masked_copy' USING ERRCODE = '42501';
    END IF;

    SELECT n.nspname, c.relname
      INTO STRICT v_source_schema, v_source_table
      FROM pg_class c
      JOIN pg_namespace n ON n.oid = c.relnamespace
     WHERE c.oid = p_source
       AND c.relkind IN ('r', 'p');

    PERFORM pg_advisory_xact_lock(hashtextextended(format('%s.%s', p_target_schema, p_target_table), 0));

    IF EXISTS (
        SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
         WHERE n.nspname = p_target_schema AND c.relname = p_target_table
    ) THEN
        RAISE EXCEPTION 'Target %.% already exists', p_target_schema, p_target_table USING ERRCODE = '42P07';
    END IF;

    SELECT string_agg(format('%s[%s]: %s', issue_code, coalesce(source_column::text, '-'), detail), E'\n')
      INTO v_errors
      FROM security_meta.validate_masking_rules(p_source, 'static', p_rule_version)
     WHERE severity = 'error';

    IF v_errors IS NOT NULL THEN
        RAISE EXCEPTION 'Masking rule validation failed:%', E'\n' || v_errors USING ERRCODE = '22023';
    END IF;

    SELECT string_agg(
               CASE
                   WHEN cc.is_sensitive THEN
                       format('%s AS %I', security_meta.render_mask_expression(mr, format_type(a.atttypid, a.atttypmod), 'src'), a.attname)
                   ELSE format('src.%I', a.attname)
               END,
               ', ' ORDER BY a.attnum
           )
      INTO STRICT v_select_list
      FROM pg_attribute a
      JOIN security_meta.column_classification cc
        ON cc.source_schema = v_source_schema
       AND cc.source_table = v_source_table
       AND cc.source_column = a.attname
       AND cc.is_active
      LEFT JOIN security_meta.masking_rules mr
        ON mr.source_schema = v_source_schema
       AND mr.source_table = v_source_table
       AND mr.source_column = a.attname
       AND mr.mode = 'static'
       AND mr.rule_version = p_rule_version
       AND mr.is_active
     WHERE a.attrelid = p_source
       AND a.attnum > 0
       AND NOT a.attisdropped;

    EXECUTE format(
        'CREATE TABLE %I.%I AS SELECT %s FROM %I.%I AS src',
        p_target_schema, v_staging_table, v_select_list, v_source_schema, v_source_table
    );
    GET DIAGNOSTICS v_rows = ROW_COUNT;

    EXECUTE format('ALTER TABLE %I.%I RENAME TO %I', p_target_schema, v_staging_table, p_target_table);
    EXECUTE format('ALTER TABLE %I.%I OWNER TO masking_executor', p_target_schema, p_target_table);
    EXECUTE format('REVOKE ALL ON %I.%I FROM PUBLIC', p_target_schema, p_target_table);
    EXECUTE format('GRANT SELECT ON %I.%I TO masked_reader', p_target_schema, p_target_table);

    INSERT INTO security_meta.masking_log (
        operation_id, initiated_by, started_at, finished_at, mode,
        source_schema, source_table, target_schema, target_object,
        rule_version, processed_rows, status, diagnostic_code, duration_ms
    ) VALUES (
        v_operation_id, session_user, v_started_at, clock_timestamp(), 'static',
        v_source_schema, v_source_table, p_target_schema, p_target_table,
        p_rule_version, v_rows, 'succeeded', 'copy_published',
        extract(epoch FROM (clock_timestamp() - v_started_at)) * 1000
    );

    RETURN v_operation_id;
EXCEPTION WHEN OTHERS THEN
    BEGIN
        EXECUTE format('DROP TABLE IF EXISTS %I.%I', p_target_schema, v_staging_table);
    EXCEPTION WHEN OTHERS THEN
        NULL;
    END;
    RAISE;
END
$function$;

REVOKE ALL ON FUNCTION security_meta.build_masked_view(regclass, name, name, integer) FROM PUBLIC;
REVOKE ALL ON FUNCTION security_meta.build_masked_copy(regclass, name, name, integer) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION security_meta.build_masked_view(regclass, name, name, integer) TO masking_admin;
GRANT EXECUTE ON FUNCTION security_meta.build_masked_copy(regclass, name, name, integer) TO masking_admin;

COMMENT ON FUNCTION security_meta.build_masked_view(regclass, name, name, integer) IS
    'Validates approved rules and atomically publishes an explicit-column security-barrier view.';
COMMENT ON FUNCTION security_meta.build_masked_copy(regclass, name, name, integer) IS
    'Validates approved rules and publishes a new static masked table through a private staging table.';
