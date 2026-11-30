import re
from functools import lru_cache
from typing import Iterable

from presidio_analyzer import (
    AnalyzerEngine,
    EntityRecognizer,
    Pattern,
    PatternRecognizer,
    RecognizerResult,
)
from presidio_analyzer.nlp_engine import NlpEngineProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig

from drug_lookup import known_drug_terms
from pii_names import COMMON_FIRST_NAMES


# Explicit whitelist of entities to redact. Keep tight so that legitimate
# clinical query terms (dates, years, locations, acronyms like "DOB")
# don't get scrubbed and break scope checking or retrieval.
REDACT_ENTITIES: tuple[str, ...] = (
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "US_SSN",
    "CREDIT_CARD",
    "MEDICAL_LICENSE",
    "IP_ADDRESS",
    "IBAN_CODE",
    "US_DRIVER_LICENSE",
    "US_PASSPORT",
    "DATE_OF_BIRTH",
    "AGE_OVER_89",
)


# A full date (year + month + day) in any common layout. Bare years are
# intentionally NOT matched here — queries like "research after 2016" survive.
# Alternation ordered longest-first so the regex engine never commits to a
# prefix (e.g. "1" instead of "12" for the day).
_DATE_RE = (
    r"(?:"
    r"(?:19|20)\d{2}[-/](?:1[0-2]|0[1-9])[-/](?:3[01]|[12]\d|0[1-9])"   # 1985-03-12
    r"|(?:1[0-2]|0?[1-9])[-/](?:3[01]|[12]\d|0?[1-9])[-/](?:19|20)\d{2}"  # 03/12/1985
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*"
    r"\s+\d{1,2},?\s+(?:19|20)\d{2}"                                      # March 12, 1985
    r")"
)

# Label words that indicate a date-of-birth context. The entire label+date
# span is matched as one Presidio hit, so anonymization wipes both (no
# dangling "DOB" word left behind). Context-free dates stay untouched.
_DOB_LABEL = (
    r"(?i)(?:"
    r"\bDOB\b"
    r"|\bD\.O\.B\.?"
    r"|\bdate\s+of\s+birth\b"
    r"|\bborn(?:\s+(?:on|in))?\b"
    r"|\bbirth(?:day|date)\b"
    r")"
)

_DOB_PATTERNS = [
    Pattern(
        name="dob_labeled",
        # Allow up to ~15 chars of filler ("is", "was", ":", " - ") between
        # the label and the date; keep it short to avoid pulling unrelated
        # text into the span.
        regex=rf"{_DOB_LABEL}[\s:,\-]{{0,3}}(?:is|was|=)?[\s:,\-]{{0,5}}{_DATE_RE}",
        score=0.6,
    ),
]

# spaCy NER models can tag common psychiatric drug names
# as PERSON (e.g. "Prozac", "Zoloft"). Allow-list protects legitimate drug
# tokens from being redacted. Lowercase; matched case-insensitively by Presidio.
DRUG_ALLOW_LIST: tuple[str, ...] = (
    "abilify", "aripiprazole",
    "prozac", "fluoxetine",
    "zoloft", "sertraline",
    "lexapro", "escitalopram",
    "celexa", "citalopram",
    "paxil", "paroxetine",
    "effexor", "venlafaxine",
    "cymbalta", "duloxetine",
    "wellbutrin", "bupropion",
    "lithium",
    "lamictal", "lamotrigine",
    "depakote", "valproate", "valproic",
    "risperdal", "risperidone",
    "seroquel", "quetiapine",
    "zyprexa", "olanzapine",
    "haldol", "haloperidol",
    "clozaril", "clozapine",
    "latuda", "lurasidone",
    "vraylar", "cariprazine",
    "rexulti", "brexpiprazole",
    "geodon", "ziprasidone",
    "topamax", "topiramate",
    "xanax", "alprazolam",
    "klonopin", "clonazepam",
    "ativan", "lorazepam",
    "valium", "diazepam",
    "adderall", "ritalin",
)


# --- Context rule for names -------------------------------------------------
# spaCy NER is statistical: it leans on capitalisation and on how often a word
# appeared as a name in its training text, so lowercase or less common names
# ("my daughter aisha", "my wife priyanka") can slip through. This rule is a
# deterministic second detector for PERSON: it redacts the word(s) right after
# phrases people use when naming someone, whatever the spelling or case.
_RELATIONS = (
    "daughter|son|child|kid|baby|mom|mother|mum|dad|father|wife|husband|partner|"
    "spouse|boyfriend|girlfriend|fiance|fiancee|brother|sister|grandmother|grandma|"
    "grandfather|grandpa|granddaughter|grandson|aunt|uncle|cousin|niece|nephew|"
    "friend|roommate|patient|client|stepson|stepdaughter|stepmom|stepdad"
)
_WORD = r"[^\W\d_][\w'\-]*"
# "my daughter aisha ...", "our son arjun ..."
_RELATION_RE = re.compile(
    rf"\b(?:my|our)\s+(?:{_RELATIONS})\s+(?P<name>{_WORD})(?:\s+(?P<last>{_WORD}))?",
    re.IGNORECASE,
)
# "my name is maria", "i'm maria —", "i am fatima, ..." (self-introductions
# must be followed by punctuation / "and" / end, to avoid "i'm taking ...")
_SELF_RE = re.compile(
    rf"\b(?:my\s+name\s+is|name's|i['’]m|i\s+am)\s+(?P<name>{_WORD})"
    rf"(?:\s+(?P<last>{_WORD}))?(?=\s*(?:[,.;:!?—–\-]|\band\b|$))",
    re.IGNORECASE,
)
# Words that follow those phrases but are not names.
_NOT_A_NAME = frozenset("""
is was are were be been being has had have having takes took take taking started
starts start uses used use gets got get and or but who whose which that with on
off in into for to at from of by as about after before since needs need can could
should will would does did do just also currently recently now still already
keeps seems feels felt wants wanted asked says said told tried tries might may
must cannot cant can't isn't wasn't doesn't didn't won't hasn't haven't lives
lived works worked goes went often sometimes always never really very too only
became becomes so not no yes the a an this that these those here there when
where while if then because however although though recently finally
pregnant breastfeeding nursing diabetic epileptic allergic elderly bipolar
schizophrenic depressed anxious suicidal sick ill unwell worried concerned
scared nervous curious confused unsure sure sorry fine okay ok good bad new
old young safe tired dizzy nauseous hungry overweight underweight trying
wondering asking writing calling looking having getting going feeling using
""".split())


def _looks_like_name(word: str) -> bool:
    w = word.lower().strip("'-")
    if len(w) < 2 or w in _NOT_A_NAME or w in DRUG_ALLOW_LIST:
        return False
    # verbs/adjectives that commonly follow these phrases (taking, prescribed,
    # diabetic, anxious) — names rarely end this way
    return not re.search(r"(?:ing|ed|ic|ous|ful|less|ive|ly)$", w)


class NameContextRecognizer(EntityRecognizer):
    """Redacts names introduced by phrases like 'my daughter X' or 'i'm X'."""

    def __init__(self) -> None:
        super().__init__(
            supported_entities=["PERSON"],
            name="NameContextRecognizer",
            supported_language="en",
        )

    def load(self) -> None:  # no model to load
        pass

    def analyze(self, text, entities, nlp_artifacts=None):
        if "PERSON" not in entities:
            return []
        results = []
        for regex in (_RELATION_RE, _SELF_RE):
            for m in regex.finditer(text):
                if not _looks_like_name(m.group("name")):
                    continue
                start, end = m.start("name"), m.end("name")
                last = m.group("last")
                if last and _looks_like_name(last):  # "ravi kumar"
                    end = m.end("last")
                results.append(RecognizerResult("PERSON", start, end, 0.85))
        return results


# --- Ages over 89 ------------------------------------------------------------
# HIPAA Safe Harbor treats ages over 89 as identifying (few people are that
# old), so they are generalised to "90+". Younger ages are kept on purpose:
# answers depend on the label's age cut-offs and an age alone doesn't
# identify anyone. Only the number is replaced, so "92 years old" becomes
# "90+ years old" and the sentence still reads naturally.
_AGE_PATTERNS = (
    # "92 years old", "92-year-old", "92 yrs", "92 yo"
    re.compile(r"\b(?P<n>\d{2,3})\s*-?\s*(?:years?|yrs?|y\.?o\.?)\b(?:[\s-]*old)?", re.I),
    # "aged 92", "age 92", "age: 92", "age of 92"
    re.compile(r"\b(?:aged?|age\s+of)\s*:?\s*(?P<n>\d{2,3})\b", re.I),
    # "my dad is 92 and ...", "she turned 95." (number must end the clause,
    # so "is 100 mg" is never matched)
    re.compile(r"\b(?:is|was|turned|turning)\s+(?P<n>\d{2,3})(?=\s*(?:[,.;!?]|and\b|but\b|$))", re.I),
)


class AgeOver89Recognizer(EntityRecognizer):
    """Flags ages of 90 and above (the number only) as AGE_OVER_89."""

    def __init__(self) -> None:
        super().__init__(supported_entities=["AGE_OVER_89"], name="AgeOver89Recognizer",
                         supported_language="en")

    def load(self) -> None:
        pass

    def analyze(self, text, entities, nlp_artifacts=None):
        if "AGE_OVER_89" not in entities:
            return []
        results = []
        for regex in _AGE_PATTERNS:
            for m in regex.finditer(text):
                if 90 <= int(m.group("n")) <= 130:
                    results.append(RecognizerResult("AGE_OVER_89", m.start("n"), m.end("n"), 0.85))
        return results


@lru_cache(maxsize=1)
def _analyzer() -> AnalyzerEngine:
    cfg = {
        "nlp_engine_name": "spacy",
        # en_core_web_lg, not _sm: the small model relies on capitalisation and
        # misses lowercase names ("my child john is 4"), which leaked PII.
        "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}],
    }
    nlp_engine = NlpEngineProvider(nlp_configuration=cfg).create_engine()
    engine = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
    engine.registry.add_recognizer(
        PatternRecognizer(
            supported_entity="DATE_OF_BIRTH",
            patterns=_DOB_PATTERNS,
        )
    )
    # Second PERSON detector alongside spaCy; a name is redacted if either finds it.
    engine.registry.add_recognizer(NameContextRecognizer())
    # Third PERSON detector: a dictionary of common first names, matched
    # case-insensitively anywhere ("aisha is 18 ..."). The drug allow-list
    # still applies, and names that are normal words are left out of the list.
    engine.registry.add_recognizer(
        PatternRecognizer(
            supported_entity="PERSON",
            name="NameDictionaryRecognizer",
            deny_list=sorted(COMMON_FIRST_NAMES),
            deny_list_score=0.6,
        )
    )
    engine.registry.add_recognizer(AgeOver89Recognizer())
    return engine


@lru_cache(maxsize=1)
def _anonymizer() -> AnonymizerEngine:
    return AnonymizerEngine()


@lru_cache(maxsize=1)
def _allow_list_patterns() -> list[str]:
    """Drug names that must never be redacted: the psychiatric allow-list above plus
    every generic and brand name in the drug interaction tables (e.g. "Tegretol",
    "Cardizem"), which spaCy can otherwise mistake for person names."""
    terms = set(DRUG_ALLOW_LIST) | set(known_drug_terms())
    return [rf"(?i)\b{re.escape(t)}\b" for t in sorted(terms)]


def redact(text: str, entities: Iterable[str] = REDACT_ENTITIES) -> str:
    """Redact PII entities in `text`, replacing each with <ENTITY_TYPE>.

    Returns the input unchanged if no entities are detected.
    """
    if not text or not text.strip():
        return text

    entity_list = list(entities)
    results = _analyzer().analyze(
        text=text,
        language="en",
        entities=entity_list,
        allow_list=_allow_list_patterns(),
        allow_list_match="regex",
        # DATE_OF_BIRTH base score is 0.3; context boost (+0.35) pushes it to
        # 0.65 only when "DOB"/"born"/"date of birth" is nearby. Threshold 0.4
        # blocks bare-date false positives while keeping all other recognizers
        # (PERSON ~0.85, EMAIL 1.0, SSN pattern-5 0.5, etc.).
        score_threshold=0.4,
    )
    if not results:
        return text

    operators = {
        e: OperatorConfig("replace", {"new_value": f"<{e}>"})
        for e in entity_list
    }
    # Generalise very old ages instead of hiding them (see AgeOver89Recognizer).
    operators["AGE_OVER_89"] = OperatorConfig("replace", {"new_value": "90+"})
    anonymized = _anonymizer().anonymize(
        text=text,
        analyzer_results=results,
        operators=operators,
    )
    return anonymized.text
