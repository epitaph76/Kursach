import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter


STRATEGIES = ("mask", "replace", "hash", "nullify", "generate", "encrypt")
MODES = ("dynamic", "static")
FLAGS = ("0", "1", "?")
KEYS = ("none", "pk", "fk", "pk_fk", "?")
SCHEMA_HOLDOUTS = {"airlines", "chinook", "pagila"}
# store_1 is another Chinook derivative with pluralized table names.
HELD_OUT_DERIVATIVES = {"sakila_1", "chinook_1", "store_1"}
CSV_FIELDS = ["family", "table", "column", "sql_type", "nullable", "unique", "key", *MODES]


def identifier(value):
    value = unicodedata.normalize("NFKC", value.strip())
    value = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])|(?<=[a-z0-9])(?=[A-Z])", "_", value)
    return " ".join(re.findall(r"[^\W_]+", value.casefold()))


def column_fingerprint(row):
    table_parts = identifier(row["table"].rsplit(".", 1)[-1]).split()
    if not table_parts:
        raise ValueError(f"Invalid table identifier: {row['table']!r}")
    table_word = table_parts[-1]
    if table_word.endswith("ies"):
        table_parts[-1] = table_word[:-3] + "y"
    elif table_word.endswith(("sses", "shes", "ches", "xes")):
        table_parts[-1] = table_word[:-2]
    elif table_word.endswith("s") and not table_word.endswith(("ss", "us")):
        table_parts[-1] = table_word[:-1]
    return "".join(table_parts), identifier(row["column"]).replace(" ", "")


def collect_csv(path, cohort):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != CSV_FIELDS:
            raise ValueError(f"Unexpected columns in {path}")
        examples, excluded = [], Counter()
        row_ids = set()
        for line, row in enumerate(reader, 2):
            if not all(row.values()) or None in row:
                raise ValueError(f"{path}:{line} contains missing or extra fields")
            if row["nullable"] not in FLAGS or row["unique"] not in FLAGS or row["key"] not in KEYS:
                raise ValueError(f"{path}:{line} contains an unsupported constraint flag")
            if not all(column_fingerprint(row)):
                raise ValueError(f"{path}:{line} contains an invalid identifier")
            base_id = (row["family"], row["table"], row["column"])
            if base_id in row_ids:
                raise ValueError(f"{path}:{line} repeats {base_id}")
            row_ids.add(base_id)
            for mode in MODES:
                strategy = row[mode]
                if strategy in ("?", "-"):
                    excluded["ambiguous" if strategy == "?" else "out_of_scope"] += 1
                    continue
                if strategy not in STRATEGIES or (strategy == "nullify" and row["nullable"] != "1"):
                    raise ValueError(f"{path}:{line} contains an invalid {mode} strategy")
                examples.append({
                    **{key: row[key] for key in CSV_FIELDS[:-2]},
                    "id": "/".join((*base_id, mode)),
                    "mode": mode,
                    "strategy": strategy,
                    "cohort": cohort,
                })
        return examples, dict(excluded), row_ids


def group_development(examples):
    parents = {row["family"]: row["family"] for row in examples}
    seen = {}

    def root(family):
        while family != parents[family]:
            parents[family] = parents[parents[family]]
            family = parents[family]
        return family

    for row in examples:
        family = row["family"]
        fingerprint = column_fingerprint(row)
        first_family = seen.setdefault(fingerprint, family)
        left, right = sorted((root(family), root(first_family)))
        parents[right] = left
    return [dict(row, group=root(row["family"])) for row in examples]


def partition(data_dir):
    dev_public, public_exclusions, _ = collect_csv(data_dir / "development_public.csv", "public")
    dev_synthetic, synthetic_exclusions, _ = collect_csv(data_dir / "development_synthetic.csv", "synthetic")
    test_public, public_test_exclusions, public_inventory = collect_csv(data_dir / "test_public.csv", "public")
    test_synthetic, synthetic_test_exclusions, synthetic_inventory = collect_csv(
        data_dir / "test_synthetic.csv", "synthetic"
    )
    if {family for family, _, _ in public_inventory} != SCHEMA_HOLDOUTS:
        raise ValueError("The fixed public test families are missing or changed")

    test_inventory = public_inventory | synthetic_inventory
    test_fingerprints = {
        column_fingerprint({"table": table, "column": column})
        for _, table, column in test_inventory
    }
    test_families = {family for family, _, _ in test_inventory}
    source_dev = dev_public + dev_synthetic
    if {row["family"].split("/")[-1] for row in source_dev} & (test_families | HELD_OUT_DERIVATIVES):
        raise ValueError("Development contains a test family or a known derivative")
    removed = [row for row in source_dev if column_fingerprint(row) in test_fingerprints]
    dev = group_development([row for row in source_dev if column_fingerprint(row) not in test_fingerprints])
    test = test_public + test_synthetic
    if {column_fingerprint(row) for row in dev} & test_fingerprints:
        raise ValueError("Development and test overlap")
    if len({row["id"] for row in dev + test}) != len(dev) + len(test):
        raise ValueError("Repeated example IDs")
    for name, rows in (("development", dev), ("test", test)):
        if {row["strategy"] for row in rows} != set(STRATEGIES):
            raise ValueError(f"Each strategy must appear in the {name} set")

    audit = {
        "known_derivatives_excluded": sorted(HELD_OUT_DERIVATIVES),
        "development_before_dedup": len(source_dev),
        "development_cross_split_duplicates_removed": len(removed),
        "removed_development_ids": [row["id"] for row in removed],
        "development_train_validation_groups": sorted({row["group"] for row in dev}),
        "test_families": sorted(test_families),
        "development_counts": describe(dev),
        "test_counts": describe(test),
        "excluded_at_annotation": {
            "development_public": public_exclusions,
            "development_synthetic": synthetic_exclusions,
            "test_public": public_test_exclusions,
            "test_synthetic": synthetic_test_exclusions,
        },
    }
    return dev, test, audit


def describe(rows):
    return {
        "examples": len(rows),
        "families": len({row["family"] for row in rows}),
        "cohorts": dict(Counter(row["cohort"] for row in rows)),
        "strategies": {s: sum(row["strategy"] == s for row in rows) for s in STRATEGIES},
    }


def write_json(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
