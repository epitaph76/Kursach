"""Extract unambiguous strategy annotations from Greenmask and pgstream examples."""

import argparse
import csv
import re
from pathlib import Path

import yaml


FIELDS = ("family", "table", "column", "sql_type", "nullable", "unique", "key", "mode", "strategy", "reference")
GREENMASK_OPERATIONS = {
    "Masking": "mask", "Hash": "hash", "SetNull": "nullify", "SetValue": "replace",
    "Replace": "replace", "Dict": "replace", "RandomChoice": "replace",
    "RandomEmail": "generate", "RandomFirstName": "generate", "RandomLastName": "generate",
    "RandomFullName": "generate", "RandomPhoneNumber": "generate", "RandomAddress": "generate",
    "RandomStreetAddress": "generate", "RandomCity": "generate", "RandomPostCode": "generate",
    "RandomCompanyName": "generate", "RandomDate": "generate", "RandomInt": "generate",
    "RandomFloat": "generate", "RandomNumeric": "generate", "RandomString": "generate",
    "RandomUuid": "generate", "RandomIP": "generate", "RandomBool": "generate",
    "RandomMac": "generate", "RandomUnixTime": "generate", "RandomParagraphs": "generate",
    "RandomCountry": "generate", "RandomWords": "generate", "RandomSentence": "generate",
    "RandomUsername": "generate", "RealAddress": "generate",
    **dict.fromkeys([
        "RandomAmountWithCurrency", "RandomCCNumber", "RandomCCType", "RandomCentury",
        "RandomCompany", "RandomCurrency", "RandomDayOfMonth", "RandomDayOfWeek",
        "RandomDomainName", "RandomE164PhoneNumber", "RandomIp", "RandomLatitude",
        "RandomLongitude", "RandomMonthName", "RandomParagraph", "RandomPassword",
        "RandomPerson", "RandomTimezone", "RandomTollFreePhoneNumber", "RandomUnixTimestamp",
        "RandomURL", "RandomWord", "RandomYearString",
    ], "generate"),
}
PGSTREAM_OPERATIONS = {
    "masking": "mask", "literal_string": "replace", "lookup_choice": "replace",
    "greenmask_choice": "replace", "encrypted_aes_siv": "encrypt", "fpe_ff1": "encrypt",
    "hash": "hash", "greenmask_hash": "hash",
    **dict.fromkeys([
        "greenmask_firstname", "greenmask_lastname", "greenmask_uuid",
        "greenmask_string", "greenmask_numeric", "greenmask_boolean", "greenmask_phone",
        "greenmask_email", "neosync_firstname", "neosync_lastname", "neosync_fullname",
        "neosync_email", "neosync_string", "phone_number", "uuid", "string",
    ], "generate"),
}
YAML_BLOCKS = re.compile(r"```[ \t]*ya?ml[^\n]*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def examples(root, relative_paths):
    for path in sorted({p for pattern in relative_paths for p in root.glob(pattern)}):
        body = path.read_text(encoding="utf-8-sig")
        blocks = YAML_BLOCKS.findall(body) if path.suffix == ".md" else [body]
        for block in blocks:
            try:
                document = yaml.safe_load(block)
            except yaml.YAMLError:
                continue  # Some documentation examples contain template placeholders.
            if isinstance(document, (dict, list)):
                yield document, path.relative_to(root).as_posix()


def listed(value):
    return value if isinstance(value, list) else []


def greenmask_tables(document):
    if isinstance(document, list):
        return document
    dump = document.get("dump") or document
    if not isinstance(dump, dict):
        return []
    if "schema" in dump and "transformers" in dump:
        return [dump]
    return listed(dump.get("transformation"))


def rows_from(root):
    for document, path in examples(
        root / "greenmask", ["docs/built_in_transformers/**/*.md", "docs/configuration.md", "playground/config.yml"]
    ):
        for table in greenmask_tables(document):
            if not isinstance(table, dict):
                continue
            for transformer in listed(table.get("transformers")):
                if not isinstance(transformer, dict):
                    continue
                params = transformer.get("params") or {}
                if isinstance(params, dict):
                    columns = [params.get("column")] if "column" in params else [
                        column.get("name") for column in listed(params.get("columns")) if isinstance(column, dict)
                    ]
                    for column in columns:
                        yield ("greenmask", path, table.get("schema"), table.get("name"),
                               column, GREENMASK_OPERATIONS.get(transformer.get("name")))

    for document, path in examples(
        root / "pgstream", ["docs/examples/transformer_rules.yaml", "docs/tutorials/*rules.yaml", "docs/transformers.md"]
    ):
        if not isinstance(document, dict):
            continue
        section = document.get("transformations") or document
        if not isinstance(section, dict):
            continue
        for table in listed(section.get("table_transformers")):
            if not isinstance(table, dict):
                continue
            columns = table.get("column_transformers") or {}
            if isinstance(columns, dict):
                for column, transformer in columns.items():
                    if isinstance(transformer, dict):
                        yield ("pgstream", path, table.get("schema"), table.get("table"),
                               column, PGSTREAM_OPERATIONS.get(transformer.get("name")))


def extract(root):
    observed = {}
    for provider, path, schema, table, column, strategy in rows_from(root):
        if not strategy or not all(isinstance(x, str) and re.fullmatch(r"[\w]+", x) for x in (schema, table, column)):
            continue
        reference = f"{provider}/{path}"
        key = (provider, schema.casefold(), table.casefold(), column.casefold(), strategy)
        observed.setdefault(key, (
            f"{provider}/{schema}.{table}", table, column, "?", "?", "?", "?", "static", strategy, reference
        ))
    return sorted(observed.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = extract(args.sources)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print(f"Extracted {len(rows)} strategy examples")


if __name__ == "__main__":
    main()
