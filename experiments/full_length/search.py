"""Compare two Large indexes using the released GPU shortlist, verifier and frozen rules."""

import argparse
import hashlib
import io
import itertools
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path.cwd()
CACHE = ROOT / "data/large/coverage"
OUT = Path(__file__).resolve().parent
PIN = "46b339f1520a5629d039f01b3934ca237beef8d0"
sys.path.append(str(ROOT / "data/medium/.venv/Lib/site-packages"))
os.environ.setdefault("CUPY_CACHE_DIR", str(ROOT / "data/large/fresh/cupy-cache"))
import cupy as cp
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly


def blob(name):
    return subprocess.check_output(["git", "show", f"{PIN}:{name}"])


def pinned(module):
    """Load original sources with their repository filenames so their data paths resolve."""
    path = f"scripts/{module}.py"
    mod = types.ModuleType(module)
    mod.__file__ = str(ROOT / path)
    sys.modules[module] = mod
    exec(compile(blob(path), mod.__file__, "exec"), mod.__dict__)  # noqa: S102 -- fixed local Git object
    return mod


base = pinned("acoustic_baseline")
catalogue = pinned("acoustic_catalogue")
search = pinned("acoustic_search")
offsets_module = pinned("acoustic_offsets")
evaluation = pinned("acoustic_evaluation")
from landmark_verify import Verifier, peaks, query_audio

RULES = json.loads(blob("reports/acoustic-results.json"))["methods"]["dual"]
RULES = {k: RULES[k]["rule"] for k in ("0.01", "0.02")}


def extended_neural():
    """Append new windows using the same seeded hashes and recording-level scoring."""
    from gpu_retrieval import GPUAngularLSH

    model = search.NeuralIndex.__new__(search.NeuralIndex)
    model.mapping, absent = base.groups()
    extra_ids = pd.read_csv(OUT / "added_windows.csv").track_id.to_numpy(dtype="i4")
    with np.load(ROOT / "data/large/references.npz") as d:
        tid = d["track_id"]
        keep = ~np.isin([model.mapping[int(t)] for t in tid], list(absent))
        ids = np.r_[tid[keep], extra_ids]
        refs = np.vstack([d["vectors"][keep], np.load(CACHE / "additional_vectors.npy")])
    assert all(model.mapping[t] not in absent for t in extra_ids)
    model.lsh = GPUAngularLSH(cp.asarray(refs), cp.asarray(ids), bits=10, tables=64, seed=2807)
    labels, inv = np.unique([model.mapping[t] for t in ids], return_inverse=True)
    model.codes, model.keys = cp.asarray(inv, dtype="i4"), cp.zeros(len(labels), dtype="u8")
    model.kernel = cp.RawKernel(search.KERNEL, "grouped")
    unique, counts = np.unique(ids, return_counts=True)
    order = np.argsort(ids, kind="stable")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    positions = np.arange(counts.max())
    rows = order[np.minimum(starts[:, None] + positions, len(ids) - 1)]
    model.track_windows = cp.asarray(np.where(positions < counts[:, None], rows, -1), dtype="i4")
    model.track_index = np.full(unique.max() + 1, -1, dtype="i4")
    model.track_index[unique] = np.arange(len(unique))
    return model


def extension():
    """Create overlapping 30 s landmark references so all offsets fit the original CUDA kernels."""
    adds = []
    docs = []
    sample = pd.read_csv(OUT / "sample.csv").query("known == 1")
    aligned = pd.read_csv(OUT / "alignments.csv").set_index("track_id")
    for tid in sample.track_id:
        raw, sr = sf.read(CACHE / "full" / f"{tid:06}.mp3", dtype="float32", always_2d=True)
        x = resample_poly(raw.mean(axis=1), 8000, sr)
        width = 30 * 8000
        starts = sorted({*range(0, len(x) - width + 1, 20 * 8000), len(x) - width})
        original = aligned.loc[tid]
        for start in starts:
            if start / 8000 >= original.start_s and (start + width) / 8000 <= original.start_s + original.excerpt_s:
                continue
            part = 1000000 + len(adds)
            adds.append((part, tid, catalogue.batch_peaks([x[start : start + width]])[0]))
            docs.append({"part": part, "track_id": tid, "start_s": start / 8000, "end_s": (start + width) / 8000})
    pd.DataFrame(docs).to_csv(OUT / "added_landmarks.csv", index=False)
    return adds


class RecordingVerifier:
    """Return the strongest valid alignment across the original and added reference passages."""

    def __init__(self, verifier, parts):
        self.verifier, self.parts = verifier, parts

    def match(self, q, tracks):
        lists = [self.parts.get(t, (t,)) for t in tracks]
        flat = list(itertools.chain.from_iterable(lists))
        scores = self.verifier.match(q, flat)
        return np.maximum.reduceat(scores, np.r_[0, np.cumsum([len(x) for x in lists])[:-1]].astype(int))


class RecordingVotes:
    """Pool raw votes by song before applying the original top-64 nomination cutoff."""

    def __init__(self, index, parents):
        self.index, self.parents = index, parents

    def search(self, q, k=64):
        ids, votes = self.index.search(q, k=k + len(self.parents))
        best = {}
        for tid, vote in zip(ids, votes, strict=True):
            t = self.parents.get(tid, tid)
            best[t] = max(best.get(t, 0), int(vote))
        ordered = sorted(best, key=lambda t: (-best[t], t))[:k]
        return np.array(ordered, dtype="i4"), np.array([best[t] for t in ordered])


def indexes(extended):
    sys.path.insert(0, str(base.FRESH / "pinned_lsh"))
    ids, boundaries, all_peaks = catalogue.load_catalogue()
    mapping, absent = base.groups()
    sample = pd.read_csv(OUT / "sample.csv")
    catalogue_ids = set(ids.tolist())
    assert not (absent & {mapping[t] for t in ids})
    for r in sample.itertuples():
        assert (r.track_id in catalogue_ids) == bool(r.known)
        assert (int(r.group_id) in absent) != bool(r.known)
    features = list(np.split(all_peaks, boundaries[1:-1]))
    parts, parents = {}, {}
    if extended:
        add = extension()
        for piece, song, p in add:
            parts.setdefault(song, [song]).append(piece)
            parents[piece] = song
            features.append(p)
        ids = np.r_[ids, [p for p, _, _ in add]].astype("i4")
        boundaries = np.r_[0, np.cumsum([len(x) for x in features])].astype("i4")
        all_peaks = np.concatenate(features)
    verifier = Verifier(ids, features)
    raw = offsets_module.OffsetIndex(ids, boundaries, all_peaks)
    if extended:
        raw, verifier = RecordingVotes(raw, parents), RecordingVerifier(verifier, parts)
    acoustic = search.AlignedNominations(raw, verifier)
    neural = extended_neural() if extended else search.NeuralIndex()
    assert set(np.unique(neural.lsh.tracks.get())) == catalogue_ids
    details = {
        "indexed_tracks": len(catalogue_ids),
        "indexed_groups": len({mapping[t] for t in catalogue_ids}),
        "neural_windows": len(neural.lsh.refs),
        "landmark_references": len(ids),
        "absent_groups": len(absent),
    }
    return neural, acoustic, verifier, details


def score(model, waveform, vector):
    """Run the same serial dual search as the published live benchmark."""
    neural, acoustic, verifier, _ = model
    v = cp.asarray(vector)
    q = peaks(waveform, 24000, gpu=True)
    tids, cos = neural.shortlist(v, 5)
    proposals = search.acoustic_source(acoustic, q)
    proposals = proposals[search.distinct(proposals, neural.mapping, 5)]
    seen = {neural.mapping[t] for t in tids}
    added = [t for t in proposals if neural.mapping[t] not in seen]
    if added:
        cos = np.r_[cos, neural.score(v, added)]
        tids = np.r_[tids, added]
    lm = verifier.match(q, tids)
    return tids, np.array([neural.mapping[t] for t in tids]), cos, lm


def decision(tids, groups, cos, lm, rule):
    combined = cos + rule["weight"] * lm
    order = np.argsort(-combined, kind="stable")
    a, b = order[:2]
    s = float(combined[a])
    gap = s - float(combined[b])
    return int(tids[a]), int(groups[a]), s, gap, bool(s >= rule["score"] and gap >= rule["gap"])


def replay(model):
    """Check that decisions from the real GPU path reproduce the pinned original queries."""
    original = np.load(io.BytesIO(blob("reports/acoustic-nominations.npz")))
    vectors = np.load(base.FRESH / "queries-embedded.npz")["vectors"]
    results = {}
    for target, rule in RULES.items():
        g, _, answer = evaluation.decisions(original, "dual", rule)
        results[target] = np.where(answer, g[:, 0], -1)
    for i, waveform in enumerate(itertools.islice(query_audio(), 24)):
        scores = score(model, waveform, vectors[i])
        for target, rule in RULES.items():
            _, group, _, _, yes = decision(*scores, rule)
            assert (group if yes else -1) == results[target][i], (i, target, group, results[target][i])
    print("Verified archived decisions on 24 original queries at both rules", flush=True)


def historical_controls(model, mode):
    """Replay all original held-out absent groups as an independent control panel."""
    old = np.load(io.BytesIO(blob("reports/acoustic-nominations.npz")))
    vecs = np.load(base.FRESH / "queries-embedded.npz")["vectors"]
    chosen = (old["phase"] == "test") & ~old["known"]
    assert chosen.sum() == 512 and len(np.unique(old["group_id"][chosen])) == 256
    expected = {key: evaluation.decisions(old, "dual", rule) for key, rule in RULES.items()}
    results = []
    for i, wave in enumerate(query_audio()):
        if not chosen[i]:
            continue
        scores = score(model, wave, vecs[i])
        for target, rule in RULES.items():
            tid, grp, s, gap, yes = decision(*scores, rule)
            archived_groups, _, archived_answer = expected[target]
            archived = int(archived_groups[i, 0]) if archived_answer[i] else -1
            if mode == "excerpt":
                assert (grp if yes else -1) == archived, (i, target, grp, archived)
            results.append((i, target, int(old["group_id"][i]), tid, grp, s, gap, yes, archived))
    frame = pd.DataFrame(
        results,
        columns=[
            "query",
            "rule",
            "absent_group",
            "winner",
            "winner_group",
            "score",
            "gap",
            "accepted",
            "archived_answer",
        ],
    )
    frame.to_csv(OUT / f"{mode}_archived_controls.csv", index=False)
    print(f"{mode} archived control false accepts: {frame.groupby('rule').accepted.sum().to_dict()}", flush=True)


def main(mode, controls_only=False):
    t = time.perf_counter()
    model = indexes(mode == "extended")
    if controls_only:
        historical_controls(model, mode)
        return
    if mode == "excerpt":
        replay(model)
    vectors = np.load(CACHE / "query_vectors.npy")
    clips = np.load(CACHE / "audio.npy", mmap_mode="r")
    manifest = pd.read_csv(OUT / "queries.csv")
    assert len(vectors) == len(clips) == len(manifest)
    print(f"{mode} index ready after {time.perf_counter() - t:.1f}s: {model[-1]}", flush=True)
    records, pools = [], []
    since = time.perf_counter()
    for row, v, wave in zip(manifest.itertuples(), vectors, clips, strict=True):
        assert hashlib.sha256(wave.tobytes()).hexdigest() == row.sha256
        scores = score(model, wave, v)
        for tid, gid, cosine, landmark in zip(*scores, strict=True):
            pools.append((row.query, int(tid), int(gid), float(cosine), float(landmark)))
        for target, rule in RULES.items():
            tid, group, s, gap, yes = decision(*scores, rule)
            outcome = ("correct" if row.known and group == row.group_id else "wrong") if yes else "none"
            records.append((row.query, target, tid, group, s, gap, yes, outcome))
        if (row.query + 1) % 256 == 0:
            print(f"{mode} {row.query + 1}/{len(clips)} in {time.perf_counter() - since:.1f}s", flush=True)
    pd.DataFrame(
        records, columns=["query", "rule", "winner", "winner_group", "score", "gap", "accepted", "outcome"]
    ).to_csv(OUT / f"{mode}_predictions.csv", index=False)
    pd.DataFrame(pools, columns=["query", "track_id", "group_id", "cosine", "landmark"]).to_csv(
        OUT / f"{mode}_pool.csv.gz", index=False
    )
    (OUT / f"{mode}_run.json").write_text(
        json.dumps(
            dict(
                **model[-1],
                rules=RULES,
                matcher_commit=PIN,
                gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                queries=len(clips),
                search_wall_s=time.perf_counter() - since,
                archived_queries_replayed=24 if mode == "excerpt" else 0,
            ),
            indent=2,
        )
    )
    print(f"Finished {mode}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["excerpt", "extended"])
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    main(args.mode, args.controls_only)
