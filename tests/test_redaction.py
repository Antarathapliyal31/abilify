"""Unit tests for the Presidio redaction layer. No external APIs needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from redaction import redact


def test_redacts_name():
    out = redact("My name is John Smith, does Abilify cause weight gain?")
    assert "<PERSON>" in out
    assert "John Smith" not in out
    assert "Abilify" in out


def test_redacts_email():
    out = redact("Contact me at jane.doe@example.com about Abilify")
    assert "<EMAIL_ADDRESS>" in out
    assert "jane.doe@example.com" not in out


def test_redacts_phone():
    out = redact("Reach me at 415-555-0199 about Abilify")
    assert "<PHONE_NUMBER>" in out
    assert "415-555-0199" not in out


def test_redacts_ssn():
    out = redact("Patient SSN 456-78-1234 was prescribed Abilify")
    assert "<US_SSN>" in out
    assert "456-78-1234" not in out


def test_preserves_drug_names():
    text = "Can I take Abilify with Prozac, Zoloft, or Lexapro?"
    out = redact(text)
    assert "Abilify" in out
    assert "Prozac" in out
    assert "Zoloft" in out
    assert "Lexapro" in out
    assert "<PERSON>" not in out


def test_preserves_dates_and_years():
    out = redact("What research on Abilify was published after 2016?")
    assert out == "What research on Abilify was published after 2016?"


def test_redacts_labeled_dob():
    for text in (
        "DOB 1985-03-12, side effects?",
        "D.O.B.: 03/12/1985",
        "date of birth 03/12/1985",
        "Patient born on March 12, 1985",
        "birthday is 1985-03-12",
    ):
        out = redact(text)
        assert "<DATE_OF_BIRTH>" in out, text
        assert "1985" not in out, text


def test_preserves_non_dob_full_dates():
    for text in (
        "Lot number 2023-04-15 was manufactured for Abilify",
        "Visit on 03/12/2024 for Abilify refill",
    ):
        assert redact(text) == text


def test_noop_on_clean_query():
    text = "What is the mechanism of action of aripiprazole?"
    assert redact(text) == text


def test_empty_input():
    assert redact("") == ""
    assert redact("   ") == "   "


def test_combined_pii_and_drug():
    out = redact(
        "I am Dr. Alice Chen (alice@clinic.com) asking about Abilify + Prozac combo"
    )
    assert "<PERSON>" in out
    assert "Alice Chen" not in out
    assert "<EMAIL_ADDRESS>" in out
    assert "Abilify" in out
    assert "Prozac" in out


def test_redacts_lowercase_name_demo_query():
    # Regression: en_core_web_sm missed lowercase "john" here and leaked it.
    text = (
        "is it safe for children under the age of 5 to take this medicine, "
        "my child john is 4 yeras old"
    )
    out = redact(text)
    assert "<PERSON>" in out
    assert "john" not in out.lower()
    # Age is clinically needed for the answer and is kept on purpose.
    assert "4 yeras old" in out


def test_redacts_lowercase_names():
    for text, name in (
        ("my daughter emma has been taking abilify, is weight gain normal?", "emma"),
        ("my patient sarah reported dizziness on abilify", "sarah"),
        ("my name is john smith, does abilify cause weight gain?", "john smith"),
    ):
        out = redact(text)
        assert "<PERSON>" in out, text
        assert name not in out.lower(), text


def test_preserves_lowercase_clinical_queries():
    for text in (
        "can i take abilify with prozac and lithium?",
        "does abilify interact with grapefruit juice or ketoconazole?",
        "what is the starting dose for tourette's disorder in kids?",
        "is abilify safe during pregnancy and breastfeeding?",
    ):
        assert redact(text) == text, text


def test_context_rule_catches_names_ner_misses():
    # Regression: en_core_web_lg alone leaked "aisha" and "priyanka".
    for text, name in (
        ("my daughter aisha is 12 and was diagnosed with tourette's", "aisha"),
        ("my wife priyanka started abilify last week", "priyanka"),
        ("our son kabir takes abilify 5 mg", "kabir"),
        ("i am fatima, can i take abilify while pregnant?", "fatima"),
        ("my name is li wei, does abilify cause weight gain?", "li wei"),
    ):
        out = redact(text)
        assert "<PERSON>" in out, text
        assert name not in out.lower(), text


def test_context_rule_redacts_full_name():
    out = redact("my dad ravi kumar is 74")
    assert out == "my dad <PERSON> is 74"


def test_context_rule_leaves_non_names_alone():
    for text in (
        "my mom takes abilify 10 mg",
        "my daughter is 12, is abilify safe for her?",
        "i'm pregnant, is abilify safe?",
        "i am diabetic, can i take abilify?",
        "i'm taking abilify with prozac",
        "my patient reported dizziness on abilify",
        "i am 34 and take abilify",
        "i'm worried, my mom just started abilify",
        "i am breastfeeding, is abilify safe?",
        "can my daughter take abilify with lithium?",
    ):
        assert redact(text) == text, text


def test_name_dictionary_catches_bare_lowercase_names():
    # Regression: "aisha is 18 ..." leaked (no naming phrase, spaCy missed it).
    out = redact("aisha is 18 and wants to know if she can take abilify for depression")
    assert out.startswith("<PERSON> is 18")
    out = redact("can priyanka take abilify with lithium?")
    assert out == "can <PERSON> take abilify with lithium?"


def test_name_dictionary_skips_names_that_are_words():
    for text in (
        "will abilify cause weight gain?",
        "is there a grace period if i miss a dose?",
        "may i take abilify in june?",
        "what happens in san diego clinics?",
    ):
        assert redact(text) == text, text


def test_ages_over_89_generalised():
    assert redact("my grandmother is 92 and has dementia") == "my grandmother is 90+ and has dementia"
    assert redact("a 95-year-old patient on abilify") == "a 90+-year-old patient on abilify"
    assert redact("patient aged 91 with schizophrenia") == "patient aged 90+ with schizophrenia"


def test_younger_ages_and_doses_kept():
    for text in (
        "what is the dose for a 15 year old?",
        "what about patients over 65 years old?",
        "is the 100 mg dose safe?",
        "the 30 mg tablet",
    ):
        assert redact(text) == text, text


def test_eval_questions_without_pii_unchanged():
    import json
    from pathlib import Path

    qs = json.loads((Path(__file__).parent / "eval_questions.json").read_text())
    for q in qs:
        if q["id"].startswith("pii-"):
            continue
        assert redact(q["question"]) == q["question"], q["id"]


def test_drug_names_from_interaction_tables_not_redacted():
    for text in (
        "My mom takes Tegretol and Cardizem with Abilify",
        "Can I take Abilify with Nizoral or Biaxin?",
        "is Wellbutrin ok with abilify?",
    ):
        assert redact(text) == text, text
