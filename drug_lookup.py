"""Deterministic drug-interaction lookup for Abilify, backed by three tables.

1. data/brand_names.json            brand -> generic   (RxNorm-style map)
2. data/abilify_label_interactions.json   the Abilify label's own rules
                                     (Section 2.7 Table 2, 7.1 Table 25, 7.2)
3. data/fda_cyp_classes.json        FDA's examples of strong/moderate
                                     CYP3A4 and CYP2D6 inhibitors and inducers

Flow for one drug: brand -> generic; if the label's dose table NAMES the drug,
use that row; otherwise look up the drug's CYP class in FDA's table and apply
the label's row for that class. Every line says where it came from, so the
class membership is cited to FDA's table and the dose rule to the label, and
the evaluator can check both. Unknown drugs return "not listed" (which does
NOT mean there is no interaction).

Why a lookup instead of vector search: the label's dose table is flattened
into chunks that compete with long pregnancy/safety sections for the top-3
retrieval slots, so a question naming paroxetine could miss it. An exact name
lookup always finds the row.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

_DATA = Path(__file__).resolve().parent / "data"
LABEL_SRC = "[Source: FDA Label]"
FDA_SRC = "[Source: FDA Drug Interaction Table]"

_CLASS_TEXT = {
    "strong_cyp3a4_inhibitor": "a strong CYP3A4 inhibitor",
    "moderate_cyp3a4_inhibitor": "a moderate CYP3A4 inhibitor",
    "strong_cyp2d6_inhibitor": "a strong CYP2D6 inhibitor",
    "moderate_cyp2d6_inhibitor": "a moderate CYP2D6 inhibitor",
    "strong_cyp3a4_inducer": "a strong CYP3A4 inducer",
    "moderate_cyp3a4_inducer": "a moderate CYP3A4 inducer",
}
_INHIBITOR_CLASSES = {"strong_cyp3a4_inhibitor", "strong_cyp2d6_inhibitor"}
_SELF = {"abilify", "aripiprazole"}


@lru_cache(maxsize=1)
def _tables() -> tuple[dict, dict, dict]:
    label = json.loads((_DATA / "abilify_label_interactions.json").read_text())
    fda = json.loads((_DATA / "fda_cyp_classes.json").read_text())
    brands = json.loads((_DATA / "brand_names.json").read_text())["generic_to_brands"]
    return label, fda, brands


def _norm(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip().lower().replace("’", "'")).strip(" .,;:!?®™")


@lru_cache(maxsize=1)
def _brand_to_generic() -> dict[str, str]:
    _, _, brands = _tables()
    return {_norm(b): generic for generic, bs in brands.items() for b in bs}


@lru_cache(maxsize=1)
def _fda_classes_by_drug() -> dict[str, list[str]]:
    _, fda, _ = _tables()
    out: dict[str, list[str]] = {}
    for cls, drugs in fda["classes"].items():
        for d in drugs:
            out.setdefault(_norm(d), []).append(cls)
    return out


@lru_cache(maxsize=1)
def known_drug_terms() -> list[str]:
    """Every generic and brand name the lookup knows (lowercase). Also used by
    redaction.py so these words are never mistaken for person names."""
    label, _, brands = _tables()
    terms = set(_brand_to_generic()) | set(_fda_classes_by_drug())
    for row in label["dose_table"]["rows"]:
        terms.update(_norm(d) for d in row["named_drugs"])
    for block in ("no_abilify_adjustment", "no_adjustment_of_other_drug"):
        terms.update(_norm(d) for d in label[block]["drugs"])
    for item in label["other_interactions"]:
        terms.update(_norm(d) for d in item["drugs"])
    terms.update(_norm(g) for g in brands)
    return sorted(t for t in terms if t and t not in _SELF)


def _resolve(name: str) -> tuple[str, str | None]:
    """(generic, brand_used_or_None)."""
    n = _norm(name)
    generic = _brand_to_generic().get(n)
    return (generic, name.strip()) if generic else (n, None)


def _classes_for(generic: str) -> list[str]:
    return _fda_classes_by_drug().get(generic, [])


def lookup_drug(name: str) -> dict:
    """Structured result for one drug: generic, brand, classes and source-tagged lines."""
    label, fda, _ = _tables()
    generic, brand = _resolve(name)
    lines: list[str] = []
    if brand:
        lines.append(f"{brand} is a brand name for {generic}.")
    table = label["dose_table"]
    rows = {r["id"]: r for r in table["rows"]}
    classes = _classes_for(generic)
    matched_row = None

    named = [r for r in table["rows"] if generic in r["named_drugs"]]
    if named:
        matched_row = named[0]
        lines.append(f"{LABEL_SRC} The Abilify label's {table['title'].split(':')[0]} names {generic} under "
                     f"\"{matched_row['factor']}\": {matched_row['adjustment']}.")
    else:
        strong_inhib = [c for c in classes if c in _INHIBITOR_CLASSES]
        if strong_inhib or "strong_cyp3a4_inducer" in classes:
            cls = strong_inhib[0] if strong_inhib else "strong_cyp3a4_inducer"
            matched_row = rows["strong_cyp2d6_or_cyp3a4_inhibitor" if strong_inhib else "strong_cyp3a4_inducer"]
            lines.append(f"{FDA_SRC} FDA classifies {generic} as {_CLASS_TEXT[cls]}. "
                         f"(The Abilify label does not name {generic} itself.)")
            lines.append(f"{LABEL_SRC} The label's {table['title'].split(':')[0]} rule for that class, "
                         f"\"{matched_row['factor']}\": {matched_row['adjustment']}.")
        elif classes:
            for cls in classes:
                lines.append(f"{FDA_SRC} FDA classifies {generic} as {_CLASS_TEXT[cls]}.")
            lines.append(f"{LABEL_SRC} The label's {table['title'].split(':')[0]} gives no single-drug adjustment for "
                         "moderate inhibitors or inducers; it covers strong CYP2D6/CYP3A4 inhibitors and strong "
                         "CYP3A4 inducers.")
            if any("inhibitor" in c for c in classes):
                lines.append(f"{LABEL_SRC} {table['notes']['mixed_strength_combinations']}")

    if matched_row is not None:
        note = "inducer_withdrawn" if matched_row["id"] == "strong_cyp3a4_inducer" else "inhibitor_withdrawn"
        lines.append(f"{LABEL_SRC} {table['notes'][note]}")
        lines.append(f"{LABEL_SRC} Exception: {table['notes']['mdd_adjunct_exception']}")

    for item in label["other_interactions"]:
        if generic in item["drugs"]:
            lines.append(f"{LABEL_SRC} Section {item['section']}, {item['drug_class']}: {item['text']}")
    for block in ("no_abilify_adjustment", "no_adjustment_of_other_drug"):
        b = label[block]
        if generic in b["drugs"]:
            lines.append(f"{LABEL_SRC} Section {b['section']}: {b['text'].format(drug=generic)}")

    found = len(lines) > (1 if brand else 0)
    if not found:
        lines.append(f"{generic} is not listed in the Abilify label's drug-interaction tables or in FDA's "
                     "examples of CYP3A4/CYP2D6 inhibitors and inducers. This does not mean there is no "
                     "interaction; check other sources or a pharmacist.")
    return {"drug": name, "generic": generic, "brand": brand, "classes": classes,
            "row_id": matched_row["id"] if matched_row else None, "found": found, "lines": lines}


def format_lookup(results: list[dict]) -> str:
    """Render results (plus any combination rule) as a context block."""
    if not results:
        return ""
    label, fda, _ = _tables()
    table = label["dose_table"]
    rows = {r["id"]: r for r in table["rows"]}
    parts = ["DRUG INTERACTION LOOKUP (from the Abilify label's interaction tables and FDA's CYP inhibitor/inducer table)"]
    for r in results:
        parts.append(f"- {r['generic']}" + (f" (brand: {r['brand']})" if r["brand"] else "") + ":")
        parts.extend(f"    {line}" for line in r["lines"])

    # Two different drugs: one strong CYP2D6 inhibitor + one strong CYP3A4 inhibitor -> quarter dose.
    d6 = {r["generic"] for r in results if "strong_cyp2d6_inhibitor" in r["classes"]}
    a4 = {r["generic"] for r in results if "strong_cyp3a4_inhibitor" in r["classes"]}
    if d6 and a4 and len(d6 | a4) > 1:
        row = rows["strong_cyp2d6_and_cyp3a4_inhibitors"]
        parts.append(f"- Combination ({', '.join(sorted(d6 | a4))}): {LABEL_SRC} \"{row['factor']}\": {row['adjustment']}.")
    if any(FDA_SRC in line or "not listed" in line for r in results for line in r["lines"]):
        parts.append(f"  Note: {fda['caveat']}")
    return "\n".join(parts)


def lookup_text(drug_name: str) -> str:
    """One drug, formatted. Used by the agents' drug_interaction_lookup tool."""
    return format_lookup([lookup_drug(drug_name)])


@lru_cache(maxsize=1)
def _mention_regex() -> re.Pattern:
    terms = sorted(known_drug_terms(), key=len, reverse=True)  # longest first ("lopinavir and ritonavir")
    return re.compile(r"(?<![\w-])(" + "|".join(re.escape(t) for t in terms) + r")(?![\w-])", re.IGNORECASE)


def find_drug_mentions(text: str) -> list[str]:
    """Drug names (generic or brand) mentioned in a question, in order, de-duplicated by generic."""
    seen, out = set(), []
    for m in _mention_regex().finditer(text or ""):
        generic, _ = _resolve(m.group(1))
        if generic not in seen:
            seen.add(generic)
            out.append(m.group(1))
    return out


def lookup_mentions(text: str) -> str:
    """Run the lookup for every drug named in the text ('' if none)."""
    return format_lookup([lookup_drug(name) for name in find_drug_mentions(text)])
