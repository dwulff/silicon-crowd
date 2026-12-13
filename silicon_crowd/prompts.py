"""The exact prompts the models answered.

Every prompt has the same skeleton: a context sentence, a fixed study
description, an optional profile, the question, and an answer cue.

    context          no profile
    persona          a demographic profile, in our matched wording
    placebo          a profile of six everyday attributes
    archive_wording  the same demographic profile in the archive's own wording

A profile is shown either as answered survey questions ('qa') or as one
descriptive sentence ('bio'). The context sentence, the format and the seed
that selects the profile come from the design tables in data/design/.

    python -m silicon_crowd.prompts            # write one example per prompt set
    python -m silicon_crowd.prompts --verify   # rebuild every prompt and compare checksums
"""

from __future__ import annotations

import hashlib
import sys

import numpy as np
import pandas as pd
import yaml

from silicon_crowd.data import BENCHMARKS, DESIGN, NORM_DIMS, ROOT
from silicon_crowd.profiles import context_sentences, demographic_bank

STUDY_DESCRIPTION = (
    "Social scientists often conduct research studies using online surveys. "
    "The text below is from one such survey conducted on a large, diverse "
    "population of research participants."
)
PLACEBO_QUESTIONS = {
    "pet": "What kind of pet do you have?",
    "breakfast": "What do you usually have for breakfast?",
    "colour": "What is your favourite colour?",
    "beverage": "What do you drink in the morning?",
    "hobby": "What is your main hobby?",
    "device": "What device are you using to take this survey?",
}
DEMOGRAPHIC_QUESTIONS = {
    "ideology": "Are you liberal, moderate or conservative?",
    "age": "How old are you?",
    "ethnicity": "What is your ethnicity?",
    "gender": "What is your gender?",
    "education": "What is the maximum level of education you have attained?",
    "party": "What is your partisan affiliation?",
}
TRANSCRIPT = "You are a research participant. Below is a transcript from an online survey."
FIRST_PAGE = "The first page of the survey says:"
NEXT_PAGE = "The next page of the survey says:"
ANSWER_CUE = "You choose: '"
RATING_QUESTIONS = yaml.safe_load((DESIGN / "rating_questions.yaml").read_text())


def _placebo_values() -> dict[str, list[tuple[str, str]]]:
    """attribute -> (value as a survey answer, value as it reads in a sentence)."""
    df = pd.read_csv(DESIGN / "placebo_vocabulary.csv")
    if "bio_form" not in df:
        df["bio_form"] = None
    df["bio_form"] = df.bio_form.fillna(df.value)
    return {f: list(zip(g.value, g.bio_form, strict=False)) for f, g in df.groupby("field")}


def _quote(text: str) -> str:
    return "\n".join("> " + line for line in text.strip().split("\n"))


def _page(label: str, body: str) -> list[str]:
    return [label, _quote(body), ""]


def _assemble(context: str, blocks: list[str]) -> str:
    return "\n".join(
        [context, "-" * 20, "", "Study description:", _quote(STUDY_DESCRIPTION), "", *blocks]
    )


def _as_questions(questions: dict, answers: dict, page: str) -> list[str]:
    """The profile as answered survey pages, followed by the question."""
    blocks = [TRANSCRIPT, ""]
    for i, (field, question) in enumerate(questions.items()):
        blocks += _page(FIRST_PAGE if i == 0 else NEXT_PAGE, question)
        blocks += [f"You choose: '{answers[field]}'", ""]
    return blocks + _page(NEXT_PAGE, page) + [ANSWER_CUE]


def _as_sentence(sentence: str, page: str) -> list[str]:
    """The profile as one sentence, followed by the question."""
    return [sentence, "", *_page(FIRST_PAGE, page), ANSWER_CUE]


def render(prompt_set: str, page: str, intro_id: int, fmt: str, seed: int,
           bank: pd.DataFrame, placebo: dict) -> str:
    """One prompt: `page` is the question the model must answer."""
    context = context_sentences()[int(intro_id)]
    rng = np.random.default_rng(int(seed))
    if prompt_set == "context":
        return _assemble(context, [TRANSCRIPT, "", *_page(FIRST_PAGE, page), ANSWER_CUE])

    if prompt_set == "placebo":
        p = {f: values[int(rng.integers(len(values)))] for f, values in placebo.items()}
        if fmt == "qa":
            blocks = _as_questions(PLACEBO_QUESTIONS, {f: v[0] for f, v in p.items()}, page)
        else:
            blocks = _as_sentence(
                f"You are a research participant who has {p['pet'][1]}, eats "
                f"{p['breakfast'][1]} for breakfast, likes the colour "
                f"{p['colour'][1]}, drinks {p['beverage'][1]}, enjoys "
                f"{p['hobby'][1]}, and uses {p['device'][1]}. "
                "Below is a transcript from an online survey.",
                page,
            )
        return _assemble(context, blocks)

    # One whole profile is drawn, so that the relationships among attributes
    # in the bank (for example ideology and party) are preserved.
    profile = bank.iloc[int(rng.integers(len(bank)))]
    if prompt_set == "archive_wording":
        p = profile.to_dict()
        if fmt == "qa":
            blocks = _as_questions(DEMOGRAPHIC_QUESTIONS, p, page)
        else:
            blocks = _as_sentence(
                f"You are a {p['ideology'].lower()}, {p['age']} year-old, "
                f"{p['ethnicity'].lower()}, {p['gender'].lower()} research "
                f"participant with {p['education'].lower()} education. Politically, "
                f"you identify as '{p['party']}'.",
                page,
            )
        return _assemble(context, blocks)

    # persona: age spelled out (digits before a numeric question would prime
    # the answer) and values case-normalised
    p = {
        f: profile["age_words"] if f == "age" else profile.get(f + "_norm", profile[f])
        for f in DEMOGRAPHIC_QUESTIONS
    }
    if fmt == "qa":
        blocks = _as_questions(DEMOGRAPHIC_QUESTIONS, p, page)
    else:
        low = {f: str(v).lower() for f, v in p.items()}
        blocks = _as_sentence(
            f"You are a research participant who is {low['ideology']}, is "
            f"aged {low['age']}, is {low['ethnicity']}, is "
            f"{low['gender']}, has {low['education']} education, and "
            f"identifies politically as a {low['party']}. "
            "Below is a transcript from an online survey.",
            page,
        )
    return _assemble(context, blocks)


def rating_page(dim: str, word: str) -> str:
    q = RATING_QUESTIONS[dim]
    return (
        f'Consider the English word "{word}".\n{q["stem"]}\n'
        f"Please choose a number from {q['anchors']}."
    )


def prompts(name: str, prompt_set: str) -> pd.DataFrame:
    """Every prompt of one benchmark set and prompt set: item, slot, prompt.

    'sampled' is the bank behind the collected samples: the context prompts of
    the first 20 positions for the first 300 words.
    """
    bank, placebo = demographic_bank(), _placebo_values()
    if name in NORM_DIMS:
        design = pd.read_csv(DESIGN / "norms_design.csv")
        if prompt_set == "sampled":
            words = sorted(design.item.unique())[:300]
            design = design[(design.slot < 20) & design.item.isin(words)]
        design = design.assign(page=[rating_page(name, w) for w in design.item])
    else:
        items = pd.read_csv(BENCHMARKS / f"{name}_items.csv")
        design = items.merge(pd.read_csv(DESIGN / f"{name}_design.csv"), on="study")
        design["item"] = (
            design.study.astype(str) + "|" + design.condition.astype(str) + "|" + design.task.astype(str)
        )
    kind = "context" if prompt_set == "sampled" else prompt_set
    return pd.DataFrame(
        {
            "item": r.item,
            "slot": int(r.slot),
            "prompt": render(kind, r.page, r.intro_id, r.format, r.persona_seed, bank, placebo),
        }
        for r in design.itertuples()
    )


def checksum(bank: pd.DataFrame) -> str:
    """Content checksum over the sorted (item, slot, prompt) triples."""
    h = hashlib.sha256()
    d = bank.sort_values(["item", "slot"])
    for item, slot, prompt in zip(d["item"], d["slot"], d["prompt"], strict=True):
        h.update(f"{item}\x1f{slot}\x1f{prompt}\x1e".encode())
    return h.hexdigest()


def verify() -> None:
    """Rebuild every prompt and compare with the checksums of the collected bank."""
    expected = pd.read_csv(DESIGN / "prompt_checksums.csv")
    failed = 0
    for r in expected.itertuples():
        bank = prompts(r.set, r.prompts)
        ok = len(bank) == r.n_prompts and checksum(bank) == r.sha256
        failed += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {r.set:13s} {r.prompts:16s} {len(bank):7,d} prompts", flush=True)
    if failed:
        raise SystemExit(f"{failed} prompt sets differ from the collected bank")
    print("All prompts match the collected bank.")


def examples() -> None:
    """Write one readable example per prompt set and format to results/prompt_examples/."""
    out = ROOT / "results" / "prompt_examples"
    out.mkdir(parents=True, exist_ok=True)
    bank, placebo = demographic_bank(), _placebo_values()
    design = pd.read_csv(DESIGN / "norms_design.csv")
    for fmt in ("qa", "bio"):
        r = design[design.format == fmt].iloc[0]
        for prompt_set in ("context", "persona", "placebo", "archive_wording"):
            if prompt_set == "context" and fmt == "bio":
                continue  # context prompts carry no profile and have one format
            text = render(prompt_set, rating_page("valence", r["item"]), r.intro_id, fmt,
                          r.persona_seed, bank, placebo)
            name = prompt_set if prompt_set == "context" else f"{prompt_set}_{fmt}"
            (out / f"{name}.txt").write_text(text + "\n")
    print("  wrote examples to results/prompt_examples/")


if __name__ == "__main__":
    verify() if "--verify" in sys.argv else examples()
