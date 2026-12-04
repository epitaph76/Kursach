from dataclasses import dataclass, fields
import re

from masking_data import FLAGS, KEYS, MODES, STRATEGIES


@dataclass(frozen=True)
class UsageRequirements:
    value_used: bool | None = None
    cross_row_matching: bool = False
    recover_original: bool = False
    show_original_fragment: bool = False
    realistic_samples: bool = False
    approved_placeholder: bool = False
    shared_key_domain: bool = False
    ciphertext_destination: bool = False

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, bool) and (field.name != "value_used" or value is not None):
                raise ValueError(f"{field.name} must be a Boolean")


@dataclass(frozen=True)
class Recommendation:
    strategy: str | None
    reason: str
    requires_admin_review: bool = True


def _hash_output_fits(sql_type):
    normalized = " ".join(sql_type.strip().lower().split())
    if normalized in ("text", "varchar", "character varying", "bytea"):
        return True
    text_limit = re.fullmatch(r"(?:varchar|character varying)\s*\(\s*(\d+)\s*\)", normalized)
    return bool(text_limit and int(text_limit.group(1)) >= 64)


def _compatible(row, strategy, usage):
    if strategy == "nullify" and (
        row["nullable"] != "1" or (row["mode"] == "static" and row["key"] != "none")
    ):
        return False
    if row["mode"] == "static" and strategy in ("mask", "replace", "generate", "encrypt"):
        if row["unique"] != "0" or row["key"] != "none":
            return False
    if strategy == "mask":
        sql_type = row["sql_type"].lower().split("(", 1)[0].strip()
        return usage.show_original_fragment and sql_type in (
            "text", "varchar", "character varying", "char", "character", "citext"
        )
    if strategy == "replace" and not usage.approved_placeholder:
        return False
    if strategy == "hash":
        return usage.shared_key_domain and _hash_output_fits(row["sql_type"])
    if strategy == "encrypt":
        return usage.ciphertext_destination
    return True


def recommend(row, usage, metadata_ranking=STRATEGIES):
    if row["mode"] not in MODES or row["nullable"] not in FLAGS or row["unique"] not in FLAGS or row["key"] not in KEYS:
        raise ValueError("Invalid column metadata")
    mandatory = [
        strategy
        for required, strategy in (
            (usage.cross_row_matching, "hash"),
            (usage.recover_original, "encrypt"),
            (usage.show_original_fragment, "mask"),
            (usage.realistic_samples, "generate"),
        )
        if required
    ]
    if len(mandatory) > 1 or (usage.value_used is False and mandatory):
        return Recommendation(None, "incompatible_requirements")

    if mandatory:
        strategy = mandatory[0]
        if not _compatible(row, strategy, usage):
            return Recommendation(None, "incompatible_destination")
        return Recommendation(strategy, "required_behavior")

    if usage.value_used is False:
        for strategy in ("nullify", "replace"):
            if _compatible(row, strategy, usage):
                return Recommendation(strategy, "unused_value")
        return Recommendation(None, "no_compatible_placeholder")

    if usage.approved_placeholder and _compatible(row, "replace", usage):
        return Recommendation("replace", "approved_placeholder")

    if usage.value_used is None:
        return Recommendation(None, "insufficient_requirements")
    for strategy in metadata_ranking:
        if strategy != "nullify" and _compatible(row, strategy, usage):
            return Recommendation(strategy, "compatible_model_suggestion")
    return Recommendation(None, "no_compatible_strategy")
