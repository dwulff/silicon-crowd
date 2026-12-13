"""Numbers quoted in the text, section by section.

Each entry recomputes one statement of the paper from the analysis results.
Values are written at full precision to results/numbers_in_text.csv and,
rounded, to results/numbers_in_text.md.
"""

import pandas as pd

from silicon_crowd.data import NORM_DIMS, PROMPT_SETS, ROOT, WORD_NORMS, benchmark_of, criterion
from silicon_crowd.results import table
from silicon_crowd.summaries import BENCHMARKS, MODEL_NAMES, across_models, by_model

LABELS = {**BENCHMARKS, **MODEL_NAMES}
ENTRIES = []  # section, statement, key, value, decimals


def say(section, statement, values, decimals=2):
    """Record one statement; `values` is a number or a labelled set of numbers."""
    if not isinstance(values, (dict, pd.Series)):
        values = {"": values}
    for key, value in dict(values).items():
        key = " / ".join(LABELS.get(k, str(k)) for k in (key if isinstance(key, tuple) else (key,)))
        ENTRIES.append((section, statement, key, float(value), decimals))


def per_benchmark(d, value="r"):
    """Benchmark means in paper order."""
    return across_models(d, values=(value,)).set_index("benchmark")[value].loc[list(BENCHMARKS)]


def main():
    ENTRIES.clear()
    one = table("readout_validity")
    many = table("ensemble_validity")
    persona = many[many.arm == "persona"]
    full = many[many.K == 120]

    # ------------------------------------------------------------ benchmarks
    s = "Benchmarks"
    for name in ("archive", "socsci210"):
        _, effects = criterion(name)
        say(s, "Condition contrasts", {name: len(effects)}, 0)
        say(s, "Experiments", {name: effects.study.nunique()}, 0)
    say(s, "Words", len(WORD_NORMS), 0)
    say(s, "Rating dimensions", len(NORM_DIMS), 0)
    counts = table("response_counts")
    say(s, "Banked answers in total", counts.n_rows.sum(), 0)
    say(s, "Banked answers per model", counts.groupby("model").n_rows.sum(), 0)

    # ------------------------------------------------ the silicon sampling gap
    s = "The silicon sampling gap"
    sampled_once = per_benchmark(one[(one.readout == "draws") & (one.n == 1)])
    sampled_ensemble = per_benchmark(one[one.readout == "all_prompts_one_draw"])
    expectation_ensemble = per_benchmark(full[full.arm == "persona"])
    say(s, "One sampled response", sampled_once)
    say(s, "One sampled response from each of 120 persona prompts", sampled_ensemble)
    say(s, "Expectation read-outs of 120 persona prompts", expectation_ensemble)
    best = by_model(full[full.arm == "persona"])
    best = best.loc[best.groupby("benchmark").r.idxmax()].set_index(["benchmark", "model"]).r
    say(s, "Best model, expectation read-outs of 120 persona prompts", best.loc[list(BENCHMARKS)])
    scoring = table("archive_original_scoring").set_index("model")
    say(s, "Archive under the original scoring, expectation read-out", scoring.expectation)
    say(s, "Archive under the original scoring, published GPT-4 predictions on the same cells",
        scoring.gpt4_theirs.iloc[0])
    say(s, "Archive under the original scoring, published human forecasts on the same cells",
        scoring.human_theirs.iloc[0])

    # ----------------------------------------- most of the gap is sampling noise
    s = "Most of the gap is sampling noise"
    same_prompt = per_benchmark(one[(one.readout == "draws") & (one.n == 120)])
    expectation_one = per_benchmark(one[one.readout == "average"])
    say(s, "Mean of 120 sampled responses to one prompt", same_prompt)
    say(s, "Expectation read-out of one prompt", expectation_one)
    say(s, "Greedy decoding of one prompt", per_benchmark(one[one.readout == "greedy"]))
    say(s, "Further gain from averaging 120 persona prompts", expectation_ensemble - expectation_one)
    curve = across_models(persona, ("K",)).pivot(index="K", columns="benchmark", values="r")
    gain = (curve - curve.loc[1]) / (curve.loc[120] - curve.loc[1])
    for k in (8, 12):
        say(s, f"Share of that gain reached with {k} prompts", gain.loc[k, list(BENCHMARKS)])
    # Share of the total gain due to removing decoding noise, model by model.
    keys = ["benchmark", "model"]
    r1 = by_model(one[(one.readout == "draws") & (one.n == 1)]).set_index(keys).r
    e1 = by_model(one[one.readout == "average"]).set_index(keys).r
    e120 = by_model(full[full.arm == "persona"]).set_index(keys).r
    share = (e1 - r1) / (e120 - r1)
    say(s, "Noise share of the total gain, mean of model shares",
        share.groupby("benchmark").mean().loc[list(BENCHMARKS)])
    say(s, "Noise share of the total gain, from model-mean validities",
        (expectation_one - sampled_once) / (expectation_ensemble - sampled_once))
    say(s, "Noise share of the total gain, by model", share.loc[list(BENCHMARKS)])
    say(s, "Gain of 120 draws of one prompt over one draw", same_prompt - sampled_once)
    say(s, "Gain of 120 personas sampled once over one draw", sampled_ensemble - sampled_once)

    # --------------------- averaging reduces prompt bias irrespective of content
    s = "Averaging reduces prompt bias irrespective of content"
    for arm in PROMPT_SETS:
        say(s, f"Expectation read-outs of 120 {arm} prompts", per_benchmark(full[full.arm == arm]))
    say(s, "Archive wording minus matched templates, 120 prompts",
        per_benchmark(full[full.arm == "archive_wording"]) - expectation_ensemble, 4)
    corr = table("demographic_correspondence").set_index(["dim", "split", "model"])
    for split in ("gender (F - M)", "age (old - young)"):
        say(s, f"Valence, {split}: correlation of model and human subgroup difference",
            corr.loc[("valence", split), "r"])
        say(s, f"Valence, {split}: corrected for reliability of the human difference",
            corr.loc[("valence", split), "r_disattenuated"])
    reliability = corr.human_diff_reliability.groupby(["dim", "split"]).first()
    say(s, "Reliability of the human subgroup difference", reliability)
    say(s, "Permutation-null s.d., mean", corr.null_sd.mean())
    matched = table("matched_personas")
    say(s, "Matched minus mismatched personas, mean gain", matched.delta.mean(), 3)
    say(s, "Matched minus mismatched personas, largest gain", matched.delta.max(), 3)
    say(s, "Matched minus mismatched personas, largest gain of the model mean",
        matched.groupby(["dim", "split", "target"]).delta.mean().max(), 3)
    say(s, "Cases in which matched personas beat all 120 prompts",
        (matched.r_matched > matched.r_all).sum(), 0)
    say(s, "Cases compared", len(matched), 0)
    weighted = table("post_stratification")
    change = weighted.r_poststratified - weighted.r_all_prompts
    say(s, "Post-stratification, change in validity", {"mean": change.mean(), "min": change.min(), "max": change.max()}, 4)
    part = table("variance_partition")
    part["ratio"] = part.within_var / part.groupby(["model", "set"]).between_var.transform("mean")
    persona_part = part[part.arm == "persona"]
    say(s, "Six demographic attributes as one block, unique share",
        per_benchmark(persona_part, "profile_block_unique"), 3)
    say(s, "Context sentence, unique share", per_benchmark(persona_part, "unique_framing"), 3)
    say(s, "Re-send noise share", per_benchmark(persona_part, "noise"), 3)
    totals = across_models(part, ("arm",), ("ratio",)).pivot(index="benchmark", columns="arm", values="ratio")
    totals = totals.loc[list(BENCHMARKS)]
    say(s, "Variance across persona prompts relative to context prompts", totals.persona / totals.context, 1)
    say(s, "Variance across persona prompts relative to placebo prompts", totals.persona / totals.placebo, 1)
    brackets = across_models(table("bracketing"), ("arm",), ("bracketing",))
    brackets = brackets.pivot(index="arm", columns="benchmark", values="bracketing")
    say(s, "Bracketing probability on the archive", brackets.loc[list(PROMPT_SETS), "archive"])

    # ---------------------------------- why averaging works, and where it stops
    s = "Why averaging works, and where it stops"
    params = table("composite_parameters")
    params = params[params.arm.isin(PROMPT_SETS)]
    mean_params = across_models(params, ("arm",), ("riv_prompt", "rii_prompt", "ceiling"))
    archive = mean_params[mean_params.benchmark == "archive"].set_index("arm")
    for arm in ("persona", "placebo"):
        say(s, f"Archive, {arm} prompts: diversity", 1 - archive.rii_prompt[arm])
        say(s, f"Archive, {arm} prompts: single-prompt validity", archive.riv_prompt[arm])
        say(s, f"Archive, {arm} prompts: ceiling", archive.ceiling[arm])
    observed = across_models(full[full.arm.isin(PROMPT_SETS)], ("arm",)).set_index(["benchmark", "arm"]).r
    ceilings = mean_params.set_index(["benchmark", "arm"]).ceiling
    say(s, "Largest gap between ceiling and observed validity at 120 prompts",
        (ceilings - observed).abs().max(), 3)
    f = table("forecasts")
    f["absolute_error"] = (f.pred120 - f.obs120).abs()
    errors = across_models(f[f.arm == "persona"], ("n_fit",), ("absolute_error",))
    errors = errors.pivot(index="n_fit", columns="benchmark", values="absolute_error")
    for n in (5, 20):
        say(s, f"Forecast error from the first {n} persona prompts", errors.loc[n, list(BENCHMARKS)], 3)
    say(s, "Constant in the prompt count for 95% of a ceiling", 0.95**2 / (1 - 0.95**2))
    needed = table("prompt_counts")
    needed["benchmark"] = benchmark_of(needed["set"])
    # One value per model; PsychNorms averages the attainable dimensions only.
    needed = needed.groupby(["benchmark", "arm", "model"]).required_prompts.mean()
    for arm in PROMPT_SETS:
        on_archive = needed.loc[("archive", arm)]
        say(s, f"Archive, {arm} prompts: prompts to 95% of the best ceiling, mean", on_archive.mean(), 1)
        say(s, f"Archive, {arm} prompts: models that reach the target", on_archive.notna().sum(), 0)
    say(s, "Twelve persona prompts, expectation read-out", curve.loc[12, list(BENCHMARKS)])

    # ---------------------------------------------------------------- methods
    s = "Methods"
    main_sets = counts[counts.arm.isin(PROMPT_SETS)]
    say(s, "Probability mass on in-scale digits, by model", main_sets.groupby("model").mean_mass.mean())
    mass = by_model(main_sets, values=("mean_mass",))
    say(s, "Probability mass on in-scale digits, lowest model and benchmark", mass.mean_mass.min())
    say(s, "Probability mass on in-scale digits, highest model and benchmark", mass.mean_mass.max())
    say(s, "Archive, our scoring, expectation read-outs of 120 persona prompts",
        e120.loc["archive"])
    say(s, "Reference contrasts scored per draw", scoring.n_scored.iloc[0], 0)
    say(s, "Reference contrasts in the original per draw", scoring.n_theirs.iloc[0], 0)
    say(s, "Original scoring, five sampled calls per prompt", scoring.five_calls)
    sentences = table("context_sentence_validity")
    best_sentence = sentences.groupby("model").r_composite.max()
    say(s, "Cost of rotating context sentences against the best single sentence",
        best_sentence - e120.loc["archive"], 3)
    say(s, "Cost of rotating context sentences, model mean",
        (best_sentence - e120.loc["archive"]).mean(), 3)
    formats = table("profile_format_validity")
    formats = formats[formats.arm == "persona"].groupby("format").r_60.mean()
    say(s, "Transcript format alone, 60 prompts", formats["qa"])
    say(s, "Both formats mixed, 60 prompts", formats["both"])
    design = table("design_counts").set_index(["scope", "quantity"]).value
    say(s, "Demographic profiles in the bank", design["design", "demographic_profiles_in_bank"], 0)
    say(s, "Possible placebo profiles", design["design", "possible_placebo_profiles"], 0)
    for scope in ("norms", "archive", "socsci210"):
        say(s, "Distinct demographic profiles among 120 prompts, mean",
            {scope: design[scope, "distinct_demographic_profiles_mean"]}, 1)
        say(s, "Distinct placebo profiles among 120 prompts, mean",
            {scope: design[scope, "distinct_placebo_profiles_mean"]}, 1)
    curve_check = table("sampling_curve")
    difference = (curve_check.r_empirical - curve_check.r_closed).abs()
    say(s, "Collected versus simulated sampling curve, mean absolute difference", difference.mean(), 3)
    say(s, "Collected versus simulated sampling curve, largest difference", difference.max(), 3)
    shape = table("bias_shape")
    shape["benchmark"] = benchmark_of(shape["set"])
    say(s, "Biases per curve", shape.groupby(["benchmark", "model", "arm"]).n_biases.sum().groupby("benchmark").max(), 0)
    valence = shape[(shape["set"] == "valence") & (shape.arm == "persona")].set_index("model")
    say(s, "Share of valence words with a significant dip test, persona prompts",
        valence.share_items_dip_p_lt_05, 3)
    say(s, "Share of items with |skew| above 0.5, mean", shape.share_items_abs_skew_gt_half.mean())
    zero = table("zero_effects")
    for scale in ("binary", "wider"):
        z = zero[zero.scale == scale]
        say(s, f"SocSci210 contrasts with both conditions on a {scale} scale", z.n_effects.iloc[0], 0)
        say(s, f"Share of prompts with identical probabilities, {scale} scale, model mean",
            z.share_zero_effects.mean())
        say(s, f"Share of prompts with identical probabilities, {scale} scale, by model",
            z.set_index("model").share_zero_effects)
    temperature = table("temperature").groupby(["model", "T"])[["r_1prompt", "r_20prompt"]].mean()
    say(s, "One prompt, ten sampled responses, by temperature", temperature.r_1prompt)
    say(s, "Twenty prompts, ten sampled responses each, by temperature", temperature.r_20prompt)

    write()


def write():
    out = pd.DataFrame(ENTRIES, columns=["section", "statement", "key", "value", "decimals"])
    out.drop(columns="decimals").to_csv(ROOT / "results" / "numbers_in_text.csv", index=False)
    lines = ["# Numbers quoted in the text", "",
             "Generated by `paper/numbers_in_text.py`. Full precision is in `numbers_in_text.csv`.", ""]
    for section, block in out.groupby("section", sort=False):
        lines += [f"## {section}", ""]
        for statement, rows in block.groupby("statement", sort=False):
            values = ", ".join(
                (f"{r.key} " if r.key else "") + f"{r.value:,.{int(r.decimals)}f}"
                for r in rows.itertuples()
            )
            lines.append(f"- {statement}: {values}")
        lines.append("")
    (ROOT / "results" / "numbers_in_text.md").write_text("\n".join(lines))
    print(f"  wrote results/numbers_in_text.md and .csv ({len(out)} values)")


if __name__ == "__main__":
    main()
