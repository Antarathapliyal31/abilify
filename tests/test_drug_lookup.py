"""Unit tests for the three-table drug interaction lookup. No external APIs needed."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drug_lookup import FDA_SRC, LABEL_SRC, find_drug_mentions, lookup_drug, lookup_mentions, lookup_text


def test_drug_named_in_label_table():
    r = lookup_drug("paroxetine")
    assert r["row_id"] == "strong_cyp2d6_or_cyp3a4_inhibitor"
    text = "\n".join(r["lines"])
    assert "Administer half of usual dose" in text and LABEL_SRC in text
    assert FDA_SRC not in text  # named in the label itself, no FDA class needed
    assert "major depressive disorder" in text  # MDD adjunct exception always included
    assert "adjusted to its original level" in text  # withdrawal note


def test_brand_name_resolves_to_generic():
    r = lookup_drug("Prozac")
    assert r["generic"] == "fluoxetine" and r["brand"] == "Prozac"
    assert r["row_id"] == "strong_cyp2d6_or_cyp3a4_inhibitor"


def test_class_rule_for_drug_not_named_in_label():
    # The label never names ketoconazole; FDA's table classifies it as a strong CYP3A4 inhibitor.
    text = lookup_text("ketoconazole")
    assert f"{FDA_SRC} FDA classifies ketoconazole as a strong CYP3A4 inhibitor" in text
    assert "does not name ketoconazole" in text
    assert "Administer half of usual dose" in text
    assert lookup_drug("Nizoral")["generic"] == "ketoconazole"


def test_strong_inducer_and_its_withdrawal_note():
    text = lookup_text("carbamazepine")
    assert "Double usual dose over 1 to 2 weeks" in text
    assert "reduced to the original level over 1 to 2 weeks" in text
    assert lookup_drug("Tegretol")["generic"] == "carbamazepine"


def test_moderate_inhibitor_has_no_single_drug_row():
    r = lookup_drug("diltiazem")
    assert r["row_id"] is None and "moderate_cyp3a4_inhibitor" in r["classes"]
    assert "no single-drug adjustment" in "\n".join(r["lines"])


def test_label_no_adjustment_and_table_25():
    assert "no dosage adjustment of ABILIFY is required" in lookup_text("lithium")
    loraz = lookup_text("Ativan")
    assert "Monitor sedation and blood pressure" in loraz


def test_unknown_drug_is_not_listed():
    r = lookup_drug("acetaminophen")
    assert not r["found"] and "not listed" in r["lines"][-1]


def test_strong_cyp2d6_plus_strong_cyp3a4_gives_quarter_dose():
    text = lookup_mentions("abilify with Paxil and ketoconazole")
    assert "Combination (ketoconazole, paroxetine)" in text
    assert "Administer a quarter of usual dose" in text


def test_mentions_in_questions():
    assert find_drug_mentions("my mom takes abilify, her doctor added Paxil and St. John's wort") == ["Paxil", "St. John's wort"]
    assert find_drug_mentions("What is the black box warning for Abilify?") == []
    assert find_drug_mentions("Can Abilify be taken with lithium?") == ["lithium"]


def test_data_files_are_consistent():
    data = Path(__file__).resolve().parent.parent / "data"
    label = json.loads((data / "abilify_label_interactions.json").read_text())
    fda = json.loads((data / "fda_cyp_classes.json").read_text())
    # every drug the label's Table 2 names is also in FDA's table under a matching class
    classes = {d: c for c, ds in fda["classes"].items() for d in ds}
    for row in label["dose_table"]["rows"]:
        for d in row["named_drugs"]:
            assert classes.get(d) in row["classes"], d
