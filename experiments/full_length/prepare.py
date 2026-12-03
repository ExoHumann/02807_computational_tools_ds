"""Align excerpt audio, generate paired synthetic queries and encode only new audio on CUDA."""

import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fetch_sample import CACHE, OUT
from scipy import signal

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from afp.data import load_audio, segment
from afp.embed import MuQBackbone
from afp.fingerprint import MIN_RMS, load_head

SR = 24000
WIDTH = 10 * SR
PROFILES = [
    ("clean", 1, "", None),
    ("slow", 0.90, "", None),
    ("fast", 1.10, "", None),
    *[(f"{kind}_{snr:+d}", 1, kind, snr) for kind in ("speech", "background", "crowd") for snr in (10, 0, -5)],
    ("fast_crowd_-5", 1.10, "crowd", -5),
]


def match_anchor(x, y):
    """Find a centered, energy-normalized waveform correlation peak in the full recording."""
    a = x.astype("f8")
    y = y.astype("f8") - y.mean(dtype="f8")
    n = len(y)

    def sums(v):
        c = np.r_[0, np.cumsum(v)]
        return c[n:] - c[:-n]

    corr = signal.correlate(a, y, mode="valid", method="fft")
    denom = np.sqrt(np.maximum(1e-15, (sums(a * a) - sums(a) ** 2 / n) * np.dot(y, y)))
    scores = corr / denom
    i = int(np.argmax(scores))
    others = np.r_[scores[: max(0, i - 4000)], scores[i + 4001 :]]
    return i / 4000, float(scores[i]), float(np.max(others, initial=-1))


def align(full, excerpt):
    """Locate the excerpt with its central 24 s and independently check three 5 s anchors."""
    x, y = [signal.resample_poly(s, 1, 6) for s in (full, excerpt)]
    duration = len(y) / 4000
    starts, quality = [], []
    for t, length in [(2, min(24, duration - 4)), (2, 5), (duration / 2 - 2.5, 5), (duration - 7, 5)]:
        j = round(t * 4000)
        if starts:
            expected = round(starts[0] * 4000) + j
            lo, hi = max(0, expected - 1600), min(len(x), expected + round(length * 4000) + 1600)
        else:
            lo, hi = 0, len(x)
        time, score, second = match_anchor(x[lo:hi], y[j : j + round(length * 4000)])
        time += lo / 4000
        if not starts and score - second < 0.02:
            raise ValueError(f"Ambiguous long anchor: {score}, {second}")
        starts.append(time - j / 4000)
        quality.append(score)
    return np.median(starts), duration, np.ptp(starts), min(quality), starts, quality


def positions(end, offset, excerpt_len, tid):
    """Stratify three offsets over each allowable time span, with a half-second guard."""
    rng = np.random.default_rng(tid + 280724)
    choices = np.arange(0.5, end - 11.5, 0.01)
    for kind, ok in [
        ("inside", (choices >= offset + 0.5) & (choices + 11 <= offset + excerpt_len - 0.5)),
        ("outside", (choices + 11 <= offset - 0.5) | (choices >= offset + excerpt_len + 0.5)),
    ]:
        values = choices[ok]
        for take, part in enumerate(np.array_split(values, 3)):
            yield kind, take, round(float(rng.choice(part)) * SR)


def rms(x):
    return np.sqrt(np.mean(np.square(x, dtype="f8")))


def make_noise(kind, bank, seed):
    """Form one stable masker per passage and kind for identical noise across SNR levels."""
    rng = np.random.default_rng(seed)

    def voice():
        return np.roll(bank[rng.integers(len(bank))].astype("f4") / 32768, rng.integers(WIDTH))

    if kind == "speech":
        return voice()
    if kind == "background":
        return signal.lfilter([1], [1, -0.96], rng.standard_normal(WIDTH)).astype("f4")
    babble = sum(voice() for _ in range(8))
    return (
        babble + 0.32 * np.r_[np.zeros(1920), babble[:-1920]] + 0.18 * np.r_[np.zeros(3530), babble[:-3530]]
    ).astype("f4")


def encode(sources, model, head):
    """Use the frozen benchmark's 8-window FP32 batch and mean pooling."""
    output = []
    with torch.inference_mode():
        for i in range(0, len(sources), 8):
            batch = torch.from_numpy(np.array(sources[i : i + 8])).cuda()
            y = model.model(batch, output_hidden_states=True).last_hidden_state.mean(dim=1).float()
            output.append(head(y).cpu().numpy())
    return np.concatenate(output)


def main():
    torch.set_num_threads(4)
    sample = pd.read_csv(OUT / "sample.csv")
    bank = np.load("data/medium/data/processed/speech_test.npy", mmap_mode="r")
    clips = np.lib.format.open_memmap(
        CACHE / "audio.npy", mode="w+", dtype="f4", shape=(len(sample) * 6 * len(PROFILES), WIDTH)
    )
    manifest, aligns, windows, ref_rows = [], [], [], []
    with zipfile.ZipFile("data/large/fma_large.zip") as archive:
        for row in sample.itertuples():
            tid = row.track_id
            path = CACHE / "full" / f"{tid:06}.mp3"
            full = load_audio(path)
            excerpt = load_audio(io.BytesIO(archive.read(f"fma_large/{tid // 1000:03}/{tid:06}.mp3")))
            offset, length, spread, quality, shift, scores = align(full, excerpt)
            aligns.append(
                {
                    "track_id": tid,
                    "start_s": offset,
                    "excerpt_s": length,
                    "full_s": len(full) / SR,
                    "spread_s": spread,
                    "minimum_correlation": quality,
                    "offsets": json.dumps(shift),
                    "correlations": json.dumps(scores),
                }
            )
            pd.DataFrame(aligns).to_csv(OUT / "alignments.csv", index=False)
            print(f"Aligned {tid}: {offset:.3f}s, min r={quality:.3f}, spread={spread:.4f}s", flush=True)
            if spread > 0.10 or quality < 0.75 or offset < -0.1 or offset + length > len(full) / SR + 0.1:
                raise ValueError(f"Unverified alignment for {tid}")
            if row.known:
                slices, starts = segment(full)
                for window, start in zip(slices, starts, strict=True):
                    if start >= offset and start + 10 <= offset + length or rms(window) < MIN_RMS:
                        continue
                    windows.append(window.copy())
                    ref_rows.append({"track_id": tid, "start_s": float(start)})
            for region, take, start in positions(len(full) / SR, offset, length, tid):
                noises = {
                    k: make_noise(k, bank, (tid * 10 + take * 2 + int(region == "outside")) * 10 + j)
                    for j, k in enumerate(("speech", "background", "crowd"))
                }
                for label, speed, kind, snr in PROFILES:
                    use = round(WIDTH * speed)
                    assert (
                        (start / SR >= offset and (start + use) / SR <= offset + length)
                        if region == "inside"
                        else ((start + use) / SR <= offset or start / SR >= offset + length)
                    )
                    x = full[start : start + use].copy()
                    if speed != 1:
                        x = signal.resample_poly(x, WIDTH // np.gcd(WIDTH, use), use // np.gcd(WIDTH, use))[:WIDTH]
                    measured = None
                    if kind:
                        n = noises[kind] * (rms(x) / rms(noises[kind]) * 10 ** (-snr / 20))
                        measured = 20 * np.log10(rms(x) / rms(n))
                        assert abs(measured - snr) < 0.001
                        x = x + n
                    x = np.asarray(x / max(1.0, np.abs(x).max() / 0.98), dtype="f4")
                    idx = len(manifest)
                    clips[idx] = x
                    manifest.append(
                        {
                            "query": idx,
                            "track_id": tid,
                            "group_id": int(row.group_id),
                            "known": row.known,
                            "region": region,
                            "take": take,
                            "start_s": start / SR,
                            "end_s": (start + use) / SR,
                            "condition": label,
                            "speed": speed,
                            "noise": kind,
                            "snr_db": snr,
                            "measured_snr_db": measured,
                            "sha256": hashlib.sha256(x.tobytes()).hexdigest(),
                        }
                    )
    clips.flush()
    pd.DataFrame(manifest).to_csv(OUT / "queries.csv", index=False)
    pd.DataFrame(ref_rows).to_csv(OUT / "added_windows.csv", index=False)
    snapshot = (
        ROOT
        / "data/medium/hf-cache/hub/models--OpenMuQ--MuQ-large-msd-iter/snapshots/0562a57814f6f8bbd9fdea0a25921a2fce1a841a"
    )
    backbone = MuQBackbone(device="cuda", repo=str(snapshot))
    head = load_head(ROOT / "data/medium/models/projection_head.pt").cuda().eval()
    print(
        f"Encoding {len(clips)} queries and {len(windows)} new reference windows on {torch.cuda.get_device_name()}",
        flush=True,
    )
    for name, sources in [("query_vectors", clips), ("additional_vectors", windows)]:
        vectors = encode(sources, backbone, head)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
        np.save(CACHE / (name + ".npy"), vectors)
    print("Encoding complete", flush=True)


if __name__ == "__main__":
    main()
