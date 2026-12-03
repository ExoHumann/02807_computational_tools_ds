"""Check paired search evidence and export outcome, transition and song-level tables."""

import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fetch_sample import OUT


def summarize(frame, dims):
    """Count every paired transition, including unchanged decisions and regressions."""
    records = []
    for key, rows in frame.groupby(dims, sort=False):
        item = dict(zip(dims, key if isinstance(key, tuple) else (key,), strict=True))
        item.update(songs=rows.group_id.nunique(), clips=len(rows))
        for mode in ("excerpt", "extended"):
            for outcome in ("correct", "wrong", "none"):
                item[f"{mode}_{outcome}"] = int((rows[mode] == outcome).sum())
        for a, b in itertools.product(("correct", "wrong", "none"), repeat=2):
            item[f"{a}_to_{b}"] = int(((rows.excerpt == a) & (rows.extended == b)).sum())
        item["delta_correct"] = item["extended_correct"] - item["excerpt_correct"]
        records.append(item)
    return pd.DataFrame(records)


def figure(conditions):
    """Print exact counts and use one consistent scale across both coverage regions."""
    cells = conditions.query("rule == 0.02 and known == 1")
    names = pd.unique(cells.condition)
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 6.3), sharey=True)
    labels = {"clean": "Clean", "slow": "0.90× speed", "fast": "1.10× speed", "fast_crowd_-5": "1.10× + crowd −5 dB"}

    def label(x):
        if x in labels:
            return labels[x]
        family, snr = x.split("_")
        level = "0" if int(snr) == 0 else snr.replace("-", "−")
        return f"{family.capitalize()} {level} dB"

    for ax, reg in zip(axes, ("inside", "outside"), strict=True):
        r = cells[cells.region == reg].set_index("condition").loc[names]
        values = r[["excerpt_correct", "extended_correct"]].to_numpy()
        ax.imshow(values, vmin=0, vmax=36, cmap="Blues", aspect="auto")
        for (i, j), n in np.ndenumerate(values):
            ax.text(j, i, str(n), ha="center", va="center", fontsize=10, color="white" if n >= 22 else "#14283e")
        ax.set_title(f"{reg.capitalize()} the original excerpt", fontsize=13, pad=12)
        ax.set_yticks(range(len(names)), [label(x) for x in names])
        ax.set_xticks([0, 1], ["Excerpts", "Extended"])
        ax.tick_params(length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Correct titles out of 36 clips per condition", x=0.56, fontsize=16, fontweight="bold")
    fig.text(
        0.01,
        0.012,
        "12 songs × 3 starts. Same clips and frozen 2% development rule in both indexes. Noise levels are music-to-noise ratios.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(OUT / "coverage.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def verify_decisions(candidates, predictions, queries, rules):
    """Replay ranking, calibrated acceptance and title correctness from the original candidate scores."""
    truth = queries.set_index("query").sort_index()
    assert not candidates.duplicated(["query", "group_id"]).any()
    for key, rule in rules.items():
        scores = candidates.cosine.astype("float32") + np.float32(rule["weight"]) * candidates.landmark.astype(
            "float32"
        )
        ranked = candidates.assign(score=scores).sort_values("score", ascending=False, kind="stable").groupby("query")
        best = ranked.nth(0).set_index("query").sort_index()
        second = ranked.nth(1).set_index("query").sort_index()
        saved = predictions.loc[predictions.rule == float(key)].set_index("query").sort_index()
        for rows in (saved, best, second):
            np.testing.assert_array_equal(rows.index, truth.index)
        gap = best.score.astype("float64") - second.score.astype("float64")
        accept = (best.score >= rule["score"]) & (gap >= rule["gap"])
        correct = truth.known.astype(bool) & (best.group_id == truth.group_id)
        outcome = np.where(accept, np.where(correct, "correct", "wrong"), "none")
        np.testing.assert_array_equal(saved.winner, best.track_id)
        np.testing.assert_array_equal(saved.winner_group, best.group_id)
        np.testing.assert_array_equal(saved.accepted, accept)
        np.testing.assert_array_equal(saved.outcome, outcome)
        np.testing.assert_allclose(saved.score, best.score, atol=1e-6, rtol=0)
        np.testing.assert_allclose(saved.gap, gap, atol=1e-6, rtol=0)


def main():
    """Rebuild the figure and all outcome tables using the checked-in evidence on CPU."""
    meta = pd.read_csv(OUT / "queries.csv")
    samples = pd.read_csv(OUT / "sample.csv")
    align = pd.read_csv(OUT / "alignments.csv").set_index("track_id")
    baseline, extended = [json.loads((OUT / f"{mode}_run.json").read_text()) for mode in ("excerpt", "extended")]
    for k in ("indexed_tracks", "indexed_groups", "absent_groups", "rules", "matcher_commit", "queries", "gpu"):
        assert baseline[k] == extended[k], k
    assert len(meta) == meta.sha256.nunique() == meta["query"].nunique() == 1248
    assert (meta.groupby(["known", "group_id", "region", "condition"]).size() == 3).all()
    assert (meta.snr_db - meta.measured_snr_db).abs().max() < 0.001
    timings = align.loc[meta.track_id]
    a = timings.start_s.to_numpy()
    b = a + timings.excerpt_s.to_numpy()
    inside = meta.region == "inside"
    assert ((meta.start_s[inside] >= a[inside] + 0.49) & (meta.end_s[inside] <= b[inside] - 0.49)).all()
    assert ((meta.start_s[~inside] >= b[~inside] + 0.49) | (meta.end_s[~inside] <= a[~inside] - 0.49)).all()
    base = pd.read_csv(OUT / "excerpt_predictions.csv")
    ext = pd.read_csv(OUT / "extended_predictions.csv")
    paired = base.merge(ext, on=["query", "rule"], validate="one_to_one", suffixes=("_excerpt", "_extended"))
    assert len(paired) == 2 * len(meta) and (paired.groupby("query").size() == 2).all()
    paired = paired.rename(columns={"outcome_excerpt": "excerpt", "outcome_extended": "extended"})
    paired = paired.merge(meta, on="query", validate="many_to_one").merge(
        samples[["track_id", "title", "artist"]], on="track_id", validate="many_to_one"
    )
    assert not ((paired.known == 0) & ((paired.excerpt == "correct") | (paired.extended == "correct"))).any()
    for name, dims in [
        ("totals", ["rule", "known"]),
        ("regions", ["rule", "known", "region"]),
        ("conditions", ["rule", "known", "region", "condition"]),
        ("songs", ["rule", "known", "track_id", "title", "region"]),
    ]:
        table = summarize(paired, dims)
        table.to_csv(OUT / f"{name}.csv", index=False)
        if name == "conditions":
            figure(table)
    failure_tables = []
    for mode in ("excerpt", "extended"):
        candidates = pd.read_csv(OUT / f"{mode}_pool.csv.gz")
        verify_decisions(candidates, base if mode == "excerpt" else ext, meta, baseline["rules"])
        pool = candidates.merge(
            meta[["query", "group_id"]], on="query", suffixes=("_candidate", "_truth"), validate="many_to_one"
        )
        in_pool = set(pool.loc[pool.group_id_candidate == pool.group_id_truth, "query"])
        detail = paired.loc[(paired.known == 1) & (paired.rule == 0.02)].copy()
        detail["stage"] = np.select(
            [
                detail[mode] == "correct",
                ~detail["query"].isin(in_pool),
                detail["winner_group_" + mode] != detail.group_id,
            ],
            ["correct", "missing_from_candidates", "candidate_outranked"],
            default="right_winner_rejected",
        )
        detail["index"] = mode
        failure_tables.append(detail.groupby(["index", "region", "condition", "stage"]).size().rename("clips"))
    pd.concat(failure_tables).reset_index().to_csv(OUT / "search_stages.csv", index=False)
    meta_titles = pd.read_csv(OUT / "returned_tracks.csv").set_index("track_id")
    wrong = []
    for mode in ("excerpt", "extended"):
        rows = (
            paired.loc[
                paired[mode] == "wrong",
                ["query", "rule", "known", "track_id", "title", "region", "condition", "winner_" + mode],
            ]
            .rename(columns={"winner_" + mode: "returned_id"})
            .copy()
        )
        rows["index"] = mode
        rows["returned_title"] = rows.returned_id.map(meta_titles.title)
        rows["returned_artist"] = rows.returned_id.map(meta_titles.artist)
        wrong.append(rows)
    pd.concat(wrong).to_csv(OUT / "wrong_titles.csv", index=False)
    controls = [pd.read_csv(OUT / f"{mode}_archived_controls.csv") for mode in ("excerpt", "extended")]
    history = controls[0].merge(
        controls[1], on=["query", "rule", "absent_group"], validate="one_to_one", suffixes=("_excerpt", "_extended")
    )
    for mode in ("excerpt", "extended"):
        history[mode] = np.where(history["accepted_" + mode], "wrong", "none")
    history["group_id"] = history.absent_group
    assert len(history) == 1024
    summarize(history, ["rule"]).to_csv(OUT / "archived_control_totals.csv", index=False)
    errors = history.loc[history.accepted_excerpt | history.accepted_extended].copy()
    for side in ("excerpt", "extended"):
        errors["returned_title_" + side] = (
            errors["winner_" + side].map(meta_titles.title).where(errors["accepted_" + side])
        )
    errors.to_csv(OUT / "archived_wrong_titles.csv", index=False)
    for name in ("totals", "regions"):
        table = pd.read_csv(OUT / f"{name}.csv")
        print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
