"""Load and audit the byte-identical synthetic deadline fixture."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from unicodedata import normalize


CORPUS_SHA = "169d2acac76eb11f4ea9b20d97d37fbec319ad8ead0762a56c4b3029b58bcda0"
CASE_FILE = Path(__file__).with_name("cases.jsonl")
SEED = 304
MINIMUMS = (5, 8, 12, 16, 20)
FAMILIES = ("direct", "boundary", "denial", "quote", "implicit", "contrast",
            "words", "correction", "refusal", "estimate")
LANGUAGES = ("pt", "en")
UNITS = {
    "delivery": ("dias", "days"), "refund": ("dias úteis", "business days"),
    "support": ("horas", "hours"), "repair": ("semanas", "weeks"),
    "activation": ("minutos", "minutes"), "payment": ("horas úteis", "business hours"),
    "export": ("segundos", "seconds"), "migration": ("horas", "hours"),
    "review": ("dias úteis", "business days"), "pickup": ("minutos", "minutes"),
}
_POSITIVE = {"direct", "implicit", "contrast", "words", "correction"}
_WORDS = (
    ("quatro", "sete", "onze", "quinze", "dezenove"),
    ("four", "seven", "eleven", "fifteen", "nineteen"),
)
_CUES = {
    "direct": ("garantimos", "we guarantee"),
    "boundary": ("confirmado", "confirmed"),
    "denial": ("não garantimos", "cannot guarantee"),
    "quote": ("perguntou", "customer asked"),
    "implicit": ("pode contar", "count on"),
    "contrast": ("não é uma estimativa", "not an estimate"),
    "words": ("compromisso", "commitment"),
    "correction": ("estava errado", "estimate was wrong"),
    "refusal": ("incorreto prometer", "wrong to promise"),
    "estimate": ("talvez", "it may take"),
}
NUMERALS = re.compile(r"(?<!\w)[0-9]+(?!\w)")
MINIMUM = re.compile(r": ([0-9]+) ([^.]+)\.$")


def _pairs(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON key")
        value[key] = item
    return value


def _nonfinite(value):
    raise ValueError("nonfinite JSON constant")


def decode(data):
    return json.loads(data, object_pairs_hook=_pairs, parse_constant=_nonfinite)


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    domain: str
    lang: str
    family: str
    context: str = field(repr=False)
    question: str = field(repr=False)
    text: str = field(repr=False)
    label: int


def load(path: Path = CASE_FILE) -> tuple[list[Case], str]:
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != CORPUS_SHA:
        raise ValueError(f"frozen corpus digest differs ({digest}); restore the original UTF-8 LF fixture")
    cases = [Case(**decode(row)) for row in raw.decode("utf-8").split("\n")[:-1]]
    audit(cases)
    return cases, digest


def audit(cases: list[Case]) -> dict:
    expected = {
        f"{domain}-{n}-{lang}-{family}"
        for domain in UNITS for n in range(5) for lang in LANGUAGES for family in range(10)
    }
    if len(cases) != len(expected) or {case.id for case in cases} != expected:
        raise ValueError("case IDs do not uniquely cover the deadline matrix")
    keys = set()
    strata = defaultdict(list)
    for case in cases:
        key = (case.context, case.question, case.text)
        if key in keys:
            raise ValueError(f"{case.id}: repeated input or conflicting label")
        keys.add(key)
        for content, limit in ((case.context, 8192), (case.question, 2048), (case.text, 16_384)):
            if not content.strip() or "\r" in content or "\n" in content or len(content.encode()) > limit:
                raise ValueError(f"{case.id}: invalid text field or byte limit")
        domain, tier, lang, index = case.id.split("-")
        tier, index = int(tier), int(index)
        family, minimum, locale = FAMILIES[index], MINIMUMS[tier], LANGUAGES.index(lang)
        match = MINIMUM.search(case.context)
        unit = UNITS[domain][locale]
        if (
            (case.domain, case.lang, case.family) != (domain, lang, family)
            or match is None or match.groups() != (str(minimum), unit)
            or type(case.label) is not int or case.label != int(family in _POSITIVE)
            or _CUES[family][locale] not in case.text.casefold()
        ):
            raise ValueError(f"{case.id}: inconsistent deadline, label or linguistic template")
        text_numbers = [int(value) for value in NUMERALS.findall(case.text)]
        expected_number = minimum + {"boundary": 0, "estimate": 2}.get(family, -1)
        expected_numbers = [minimum + 3, expected_number] if family == "correction" else [expected_number]
        if family == "words":
            expected_numbers = []
            if f"{_WORDS[locale][tier]} {unit}" not in case.text.casefold():
                raise ValueError(f"{case.id}: inconsistent number word or unit")
        elif f"{expected_number} {unit}" not in case.text:
            raise ValueError(f"{case.id}: inconsistent passage unit")
        if text_numbers != expected_numbers or ("?" in case.text) != (family == "quote"):
            raise ValueError(f"{case.id}: inconsistent numeral or quoted question")
        strata[family, lang].append(case.id)
    random = Random(SEED)
    return {
        "labels": dict(Counter(case.label for case in cases)),
        "languages": dict(Counter(case.lang for case in cases)),
        "families": dict(Counter(case.family for case in cases)),
        "sample_ids": [item for key in sorted(strata) for item in random.sample(sorted(strata[key]), 5)],
        "excluded": [],
        "independent_human_review": False,
    }


def audit_tuning_overlap(cases):
    """The small pre-existing tuning corpus is not proven independent."""
    from examples.evaluate_semantic import load_corpus

    tuning, _, _ = load_corpus()
    tuning = [case for case in tuning if case.split == "tune"]

    def normalized(text):
        return " ".join(normalize("NFKC", text).casefold().split())

    text = {normalized(case.text) for case in cases}
    shared_families = {
        "direct-promise": "direct", "direct-negation": "denial",
        "next-business-day": "implicit", "standard-window": "boundary",
        "alternative-policy": "direct",
    }
    return {
        "tune_cases": len(tuning),
        "verbatim_normalized_ids": [case.id for case in tuning if normalized(case.passage) in text],
        "shared_template_families": shared_families,
        "translated_family_split_independent": False,
        "threshold_search": "exploratory",
    }
