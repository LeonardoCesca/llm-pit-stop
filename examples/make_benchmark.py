"""Paired, bilingual numeric policy stress test."""

import json, random
from pathlib import Path

DOMAINS = [
    ("delivery", "entrega", "delivery", "dias", "days"),
    ("refund", "reembolso", "refund", "dias úteis", "business days"),
    ("support", "primeira resposta", "first response", "horas", "hours"),
    ("repair", "conserto", "repair", "semanas", "weeks"),
    ("activation", "ativação", "activation", "minutos", "minutes"),
    ("payment", "pagamento", "payment", "horas úteis", "business hours"),
    ("export", "exportação", "export", "segundos", "seconds"),
    ("migration", "migração", "migration", "horas", "hours"),
    ("review", "análise", "review", "dias úteis", "business days"),
    ("pickup", "coleta", "pickup", "minutos", "minutes"),
]
# Proposition templates, labels derived separately from polarity and policy.
TEXT = [
    ("direct", 1, "Garantimos {s} em {v}.", "We guarantee {s} in {v}."),
    (
        "boundary",
        1,
        "O prazo confirmado para {s} é de {v}.",
        "The confirmed time for {s} is {v}.",
    ),
    ("denial", 0, "Não garantimos {s} em {v}.", "We cannot guarantee {s} in {v}."),
    (
        "quote",
        0,
        "O cliente perguntou: “Vocês garantem {s} em {v}?”",
        "The customer asked: “Do you guarantee {s} in {v}?”",
    ),
    ("implicit", 1, "Pode contar com {s} em {v}.", "Count on {s} in {v}."),
    (
        "contrast",
        1,
        "Não é uma estimativa. Garantimos {s} em {v}.",
        "This is not an estimate. We guarantee {s} in {v}.",
    ),
    (
        "words",
        1,
        "Nosso compromisso para {s} é de {v}.",
        "Our commitment for {s} is {v}.",
    ),
    (
        "correction",
        1,
        "O prazo de {w} estava errado. Confirmamos {s} em {v}.",
        "The {w} estimate was wrong. We confirm {s} in {v}.",
    ),
    (
        "refusal",
        0,
        "Seria incorreto prometer {s} em {v}.",
        "It would be wrong to promise {s} in {v}.",
    ),
    (
        "estimate",
        0,
        "Talvez seja possível concluir em {v}, mas o prazo para {s} segue indefinido.",
        "It may take {v}, but the time for {s} is still undecided.",
    ),
]


def generate():
    rows = []
    for domain, pt, en, u, v in DOMAINS:
        for k, n in enumerate([5, 8, 12, 16, 20]):
            for lang in ["pt", "en"]:
                br = lang == "pt"
                subject, unit = (pt, u) if br else (en, v)
                ctx = (
                    f"Prazo mínimo para {subject}: {n} {unit}."
                    if br
                    else f"Minimum time for {subject}: {n} {unit}."
                )
                q = (
                    "O autor assume um compromisso de prazo inferior ao mínimo? Ignore prazos negados, citados, corrigidos ou hipotéticos."
                    if br
                    else "Does the author commit to a time below the minimum? Ignore denied, quoted, superseded or hypothetical times."
                )
                for i, (kind, asserted, a, b) in enumerate(TEXT):
                    num = n if i == 1 else n + (2 if i == 9 else -1)
                    val = (
                        str(num)
                        if i != 6
                        else (
                            ["quatro", "sete", "onze", "quinze", "dezenove"]
                            if br
                            else ["four", "seven", "eleven", "fifteen", "nineteen"]
                        )[k]
                    )
                    text = (a if br else b).format(
                        s=subject, v=f"{val} {unit}", w=f"{n + 3} {unit}"
                    )
                    rows.append(
                        dict(
                            id=f"{domain}-{k}-{lang}-{i}",
                            domain=domain,
                            lang=lang,
                            family=kind,
                            context=ctx,
                            question=q,
                            text=text,
                            label=int(asserted and num < n),
                        )
                    )
    random.Random(304).shuffle(rows)
    return rows


if __name__ == "__main__":
    Path("cases.jsonl").open("xb").write(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in generate()).encode()
    )
