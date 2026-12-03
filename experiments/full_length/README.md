# What happens when the clip comes from the rest of the song?

On 12 sampled FMA recordings, indexing the full songs raised the number of correct titles for **outside-excerpt clips from 92/468 to 374/468**. Every song gained matches. For 468 clips inside the excerpt, the gain was four. The matcher, its thresholds and each query waveform were held fixed.

The [main report](../../reports/report-draft.pdf) asks what happens when more songs compete. Here the catalogue contains the same songs in both runs. Only the amount of audio indexed for 12 of them changes. The test clips are synthetic variations of 72 known-song passages. The result measures coverage for those passages; extending every competing song would require a separate test.

**Replay on a laptop.** From the repository root, run `uv run python experiments/full_length/summarize.py` in the default project environment. This checks the saved candidates against both decision rules and rebuilds the figure and tables from the files in this folder. It needs no GPU, music files or model weights. [Per-condition counts](conditions.csv) · [Per-song counts](songs.csv)

## Paired results

The primary operating point was selected previously on a different development panel with a 2% false-accept target. A title counts as correct when the accepted recording group matches the source. All 12 sampled known tracks have singleton groups.

| 10-second query | Unique songs | Clips | Excerpt index, correct / wrong / no title | Extended index, correct / wrong / no title | New correct titles |
|---|---:|---:|---:|---:|---:|
| Inside the original excerpt | 12 | 468 | 370 / 0 / 98 | 374 / 0 / 94 | +4 |
| Wholly outside the original excerpt | 12 | 468 | 92 / 0 / 376 | 374 / 0 / 94 | +282 |
| All known-song clips | 12 | 936 | 462 / 0 / 474 | 748 / 0 / 188 | +286 |
| Sampled absent songs | 4 | 312 | 0 / 0 / 312 | 0 / 0 / 312 | 0 |
| Archived absent-song controls | 256 | 512 | 0 / 11 / 501 | 0 / 11 / 501 | 0 |

All 286 gains were clips that previously got no title. Every previous correct answer survived. The archived control panel returned the same 11 wrong recording groups on the same 11 queries under both indexes. The four sampled absent songs also belong to that archived cohort. The two panels use different waveforms and should be reported separately. [All paired transitions](regions.csv) · [Archived controls](archived_control_totals.csv) · [Returned titles on archived mistakes](archived_wrong_titles.csv)

At the stricter 1% development target, correct titles rose from **334 to 611 of 936**. The gains were 4 inside and 273 outside. Both indexes made zero wrong calls on the synthetic known and absent panels, and both made 10 false accepts on the 512 archived controls. A development target describes threshold selection. The observed false-accept rate on those archived controls was 2.15% at the primary rule and 1.95% at the stricter rule. [Both operating points](totals.csv)

![Correct titles by noise level and speed inside and outside the excerpt](coverage.png)

Every plotted cell contains 36 clips from 12 songs at three starts each. All conditions are synthetic. For clips outside the excerpt, full-song coverage recovered every clean clip (14 → 36), every slowed clip (7 → 36) and every sped-up clip (13 → 36). With simulated crowd noise 5 dB louder than the music, the improvement was 1 → 6. Adding 1.10× playback speed to that mix produced 0 → 2.

Across all 936 known clips, the extended matcher missed 188. For **163**, the true song never entered the candidate set. For **25**, it ranked first but the lead over the runner-up was too small. In the fastest, loud-crowd condition alone, the true song was missing from 65 of 72 candidate sets across both regions. Testing candidate retrieval under overlapping voices would address the larger observed source of error. [Search-stage breakdown](search_stages.csv) · [All condition counts and paired transitions](conditions.csv) · [Counts by song](songs.csv)

## What changed in the index

The actual searchable benchmark contains **105,180 tracks in 102,236 recording groups** after excluding all 512 groups designated absent in the original experiment. The two runs use the same catalogue IDs. The excerpt index has 462,163 neural windows. The extended index adds 267 windows from the 12 known full recordings on the existing 10-second window and 5-second stride, skipping silence and windows wholly covered by the old excerpt. It retains the original references.

The landmark verifier works on short passages. The extension adds 84 overlapping 30-second passages on a 20-second stride, including a final passage at the end of each song. Each passage maps to its original title. The implementation takes the strongest raw vote per title before the top-64 cutoff and the strongest coherent match across that title’s passages. This lets all passages compete without giving a title multiple shortlist places. The two runs share the same seeded LSH tables, acoustic speed probes, candidate limits, model, projection head, fusion weight and acceptance rules. The stored candidate scores allow the decisions to be independently reconstructed. [Added neural windows](added_windows.csv) · [Landmark passages](added_landmarks.csv) · [Pinned matcher](https://github.com/nickiliak/02807_computational_tools_ds/commit/46b339f1520a5629d039f01b3934ca237beef8d0)

## How the clips were made

The sample was chosen from metadata before scoring. Known recordings were drawn outside the original development and test cohorts, among searchable singleton groups with a genre label and a duration of 90–180 seconds. Selection prioritized distinct artists and genres. The result covers 12 known songs in 12 genres. Four additional singleton songs came from the original held-out absent set. Only the 12 known songs entered the full-length extension. No thresholds were fitted on these outcomes. [Track list](sample.csv)

The fetcher read the archive directory and 16 individual MP3 members. Every request required status 206 and matching range, length, archive size and ETag before reading. Total payload was **79,153,392 bytes (75.49 MiB)** against a hard 128 MiB limit. The complete archive is 943,642,698,636 bytes. File CRCs and SHA-256 digests were checked or recorded. [Transfer ledger](download.json) · [FMA dataset](https://github.com/mdeff/fma)

We located each excerpt using a global 24-second waveform correlation and checked three 5-second anchors near that location. The global peak had to exceed every alternative at least one second away by 0.02. On all 16 recordings the local offsets agreed at 4 kHz resolution and the minimum anchor correlation exceeded 0.88. Local anchor checks allow for short passages repeated elsewhere in the song. Three starts per region were drawn from different parts of the allowable range. Each query kept at least a half-second boundary margin, including its full source span at the fastest speed. [Alignment evidence](alignments.csv) · [Waveform hashes, offsets and measured noise levels](queries.csv)

Each start produced 13 ten-second queries at 24 kHz. They cover clean audio, 0.90× and 1.10× playback, three noise types each at +10, 0 and −5 dB music-to-noise ratio, and 1.10× playback with −5 dB crowd noise. Speech uses held-out LibriSpeech clips. Background noise uses filtered random noise. Crowd noise combines eight voices with short echoes. The same noise waveform was reused across levels for a given passage. Each mixture’s music-to-noise ratio was measured before a common gain adjustment. Every query hash was checked in both search runs.

This is a paired coverage experiment on **72 known-song passages** (12 × 6) with correlated synthetic variants. The clip-level percentages describe this panel. Extending all 105,180 recordings would also add competing passages from other songs, which this experiment cannot measure. Actual phone and concert recordings would test room acoustics, microphones and real crowd conditions.

## Repeat the original GPU measurement

Run these commands from the repository root on the existing GPU workstation. The fetcher reuses local MP3s after checking their CRC. It still reads the remote directory to verify member metadata. Keep the first-run transfer ledger when comparing network use across runs. Cached prerequisites are the Large excerpt archive, frozen references, original group/cohort files, acoustic peak shards, pinned LSH support, original queries, FMA metadata, held-out speech bank, MuQ checkpoint and Medium projection head. The original matcher Git object and its pinned dependencies must be present. The scripts run MuQ with the Medium PyTorch CUDA environment and retrieval with the project's CuPy CUDA environment.

The catalogue and GPU caches are described in [the acoustic matcher experiment](https://github.com/nickiliak/02807_computational_tools_ds/pull/10). The small [track label file](returned_tracks.csv) contains the FMA titles and artists for incorrect answers observed in the saved panels. It replaces the full metadata archive for the CPU replay.

```powershell
data/medium/.venv/Scripts/python experiments/full_length/fetch_sample.py
data/medium/.venv/Scripts/python experiments/full_length/prepare.py
.venv/Scripts/python experiments/full_length/search.py excerpt
.venv/Scripts/python experiments/full_length/search.py extended
.venv/Scripts/python experiments/full_length/search.py excerpt --controls-only
.venv/Scripts/python experiments/full_length/search.py extended --controls-only
.venv/Scripts/python experiments/full_length/summarize.py
```

The excerpt run checks both decisions on 24 original queries. The archived control run checks both decisions on every original held-out absent query against the pinned benchmark. The summary checks paired keys, song counts, waveform uniqueness, SNRs and region boundaries. Intermediate audio stays in `data/large/coverage`. The CSVs, compressed candidate scores and figure sit beside this file. Both searches ran on an RTX 4090. The synthetic search loops including evidence collection took about 13 seconds each using precomputed embeddings. These timings exclude waveform preparation, query encoding and index construction. [Excerpt run](excerpt_run.json) · [Extended run](extended_run.json)
