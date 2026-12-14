"""Checks of the scientific conventions the analysis depends on.

    python -m pytest -q

They read the data and the stored analyses, take a few seconds, and do not
need the full reproduction to have run.
"""

import numpy as np
import pandas as pd
import pytest

from silicon_crowd import data, readouts
from silicon_crowd.ensembles import composite_validity, prompt_counts
from silicon_crowd.profiles import respondent_profiles


def test_data_files_are_the_published_versions():
    data.verify_checksums()


def test_benchmarks_have_the_reported_size_and_single_digit_scales():
    for name, contrasts, studies in (("archive", 1455, 65), ("socsci210", 559, 44)):
        items, effects = data.criterion(name)
        assert len(effects) == contrasts and effects.study.nunique() == studies
        assert (items.lo >= 0).all() and (items.hi <= 9).all()
    assert len(data.WORD_NORMS) == 1000


def test_scale_start_and_direction_are_respected():
    L = {
        "lo": np.array([1.0, 0.0]),
        "hi": np.array([5.0, 4.0]),
        "flip": np.array([False, True]),
    }
    np.testing.assert_allclose(
        readouts._to_value(np.array([[1.0, 5.0], [0.0, 4.0]]), L), [[0.0, 1.0], [1.0, 0.0]]
    )


def test_expectation_matches_the_stored_value_of_each_answer():
    """`dist` is stored to five decimals and `value` at full precision."""
    L = data.load("gemma", "valence", "persona")
    stored = pd.read_parquet(data.RESPONSES / "gemma" / "valence__persona.parquet")
    stored = stored.pivot(index="item", columns="slot", values="value").loc[L["cells"], L["slots"]]
    assert np.nanmax(np.abs(readouts.expectation(L) - stored.to_numpy())) < 1e-3


def test_first_20_parameters_do_not_depend_on_later_prompts():
    L = data.load("gemma", "archive", "persona")
    E = readouts.effects(readouts.expectation(L), L)
    first = readouts.mean_pairwise_r(E[:, :20])
    assert readouts.FIT_SLOTS == 20 and abs(first - readouts.mean_pairwise_r(E)) > 1e-4
    changed = E.copy()
    changed[:, 20:] = np.random.default_rng(3).normal(size=changed[:, 20:].shape)
    assert readouts.mean_pairwise_r(changed[:, :20]) == first


def test_a_respondent_keeps_one_profile_within_a_study():
    for name in data.EXP_SETS:
        respondents = respondent_profiles(name)
        assert not respondents.duplicated(["study", "slot"]).any()
        assert set(respondents.groupby("study").size()) == {120}


def test_incomplete_prompt_positions_are_dropped_by_their_own_number(monkeypatch):
    frame = pd.read_parquet(data.RESPONSES / "gemma" / "archive__persona.parquet")
    frame = frame[(frame.slot != 5) | frame.item.isin(frame.item.unique()[:10])]
    monkeypatch.setattr(data.pd, "read_parquet", lambda *a, **k: frame.copy())
    loaded = data.load("gemma", "archive", "persona")
    assert 5 not in loaded["slots"] and 6 in loaded["slots"]
    assert loaded["n_slots"] == 119


def test_a_missing_condition_is_an_error(monkeypatch):
    frame = pd.read_parquet(data.RESPONSES / "gemma" / "archive__persona.parquet")
    frame = frame[frame.item != frame.item.iloc[0]]
    monkeypatch.setattr(data.pd, "read_parquet", lambda *a, **k: frame.copy())
    with pytest.raises(ValueError, match="criterion effects"):
        data.load("gemma", "archive", "persona")


def test_prompt_counts_solve_equation_2():
    params = pd.DataFrame(
        {
            "model": "m",
            "set": "s",
            "arm": ["persona", "context", "placebo", "archive_wording"],
            "riv_prompt": [0.5, 0.5, 0.6, 0.9],
            "rii_prompt": [0.5, 0.9, 0.7, 0.9],
        }
    )
    params["ceiling"] = params.riv_prompt / np.sqrt(params.rii_prompt)
    c = prompt_counts(params).set_index("arm")
    assert set(c.index) == {"persona", "context", "placebo"}
    target = 0.95 * c.ceiling.max()
    assert np.isnan(c.required_prompts["context"]) and not c.reachable["context"]
    for arm in ("persona", "placebo"):
        k = int(c.required_prompts[arm])
        riv, rii = c.riv_prompt[arm], c.rii_prompt[arm]
        assert composite_validity(k, riv, rii) >= target - 1e-12
        assert k == 1 or composite_validity(k - 1, riv, rii) < target


def test_variance_components_sum_to_one():
    part = pd.read_csv(data.PRECOMPUTED / "variance_partition.csv")
    np.testing.assert_allclose(
        part.sum_unique + part.shared_additive + part.non_additive + part.noise, 1, atol=1e-10
    )
    np.testing.assert_allclose(
        part.block_sum_unique + part.block_shared_additive + part.non_additive + part.noise,
        1,
        atol=1e-10,
    )
    assert (part.noise >= 0).all() and (part.non_additive >= 0).all()
    assert (part.loc[part.arm == "context", "profile_block_unique"] == 0).all()


def test_every_persona_belongs_to_a_subgroup():
    """No persona may drop out of a subgroup comparison because of its label."""
    from silicon_crowd.demographics import AGE_GROUPS, model_groups
    from silicon_crowd.profiles import word_profiles

    prof = word_profiles()
    for dim, (young, old) in AGE_GROUPS.items():
        assert not set(young) & set(old)
        g = model_groups(prof, dim)
        assert g["gender (F - M)"].notna().all()
        assert g["education (high - low)"].notna().all()
        age = g["age (old - young)"]
        if dim == "humor":  # the band that straddles the human boundary is left out
            assert set(prof.age[age.isna()]) == {"thirty to thirty-nine"}
        else:
            assert age.notna().all()


def test_scored_socsci210_texts_differ_and_are_not_empty():
    import re

    items, effects = data.criterion("socsci210")
    for frame in (items, effects):
        for c in [c for c in ("study", "condition", "task", "reference") if c in frame]:
            frame[c] = frame[c].astype(str)
    pages = items.set_index(["study", "condition", "task"]).page
    a = pages.loc[list(zip(effects.study, effects.condition, effects.task))].to_numpy()
    b = pages.loc[list(zip(effects.study, effects.reference, effects.task))].to_numpy()
    assert all(re.sub(r"\d+", "#", x) != re.sub(r"\d+", "#", y) for x, y in zip(a, b))
    assert not any("“”" in x or "“”" in y for x, y in zip(a, b))
