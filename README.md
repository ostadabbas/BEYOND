<div align="center">

# BEYOND

### A Dataset for Seven Layers of Human Interaction Understanding beyond Action Recognition

[![Project page](https://img.shields.io/badge/project%20page-live-2ea44f)](https://ostadabbas.github.io/BEYOND/)
[![Status](https://img.shields.io/badge/CVPR%202027-under%20review-blue)](#)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)](#install)
[![Dataset](https://img.shields.io/badge/dataset-released%20at%20camera--ready-lightgrey)](#data)

**[Project page](https://ostadabbas.github.io/BEYOND/)** · **[Benchmark](#the-beyond-mistake-benchmark)** · **[Quick start](#quick-start)** · **[Scoring](#scoring)**

ACLAB, Northeastern University

</div>

---

Recognizing what people do does not tell you what they meant to do, what it caused, or how they react when something goes wrong.
**BEYOND** is a multimodal dataset of two-person interaction that connects seven layers of understanding beyond action recognition:
**intention evidence, motor activity, physical interaction, object-state change, procedural outcome, feedback, and correction**.
This repository holds the code behind the numbers and the benchmark in the paper: how the benchmark questions are built from the
audited labels, how every model is run on the same inputs, and how the answers are scored.

> **Browse it first:** the [project page](https://ostadabbas.github.io/BEYOND/) has video clips with their audited labels,
> the dataset statistics, every benchmark result, and the hardware setup. It needs no install and works offline when downloaded.

## At a glance

| | |
|---|---|
| Sessions | 86 two-person sessions, 102 task episodes |
| Duration | 13.84 interaction hours, 67.2 view-hours |
| Domains | assembly & repair, cooking, games & puzzles, sports & fitness |
| Annotations | 31,126 human-audited labels across eight types (speech, action, keystep, interaction, object-state change, flag, phase, mistake) |
| Mistakes | 560 audited, organic mistakes |
| Views and sensors | head cameras, room cameras, audio, eye gaze, head IMU, hand tracking, PPG, wrist sEMG and IMU, bar IMUs, all on one clock |
| Benchmark | **Beyond-Mistake**: anticipate, detect, identify the first response to, and complete the correction of real mistakes |

## The Beyond-Mistake benchmark

Each question shows a model the **8 seconds before a query time**, in every stream, and nothing after it. Labels may use hindsight
(the partner's reaction, what happened next); what a model sees never does. Clips end before the first audited reaction to the
mistake, so the correction cannot give the answer away.

| Task | Query time `q` | Question |
|---|---|---|
| `mk_anticipate` | onset − lead (1, 2, 4, 8 s) | Will this person start a mistake in the next 10 s? |
| `mk_detect` | onset + 0.5 s | Did a mistake just begin? |
| `mk_intervene` | as detect, on corrected mistakes | Does the person fix it alone, or does the partner step in? |
| `mk_type` | as detect | Which of four mistake types is it? |
| `mk_recovered` | during or after the correction | Has it been fixed yet? |
| `mk_who` | 1 s after the fix | Who fixed it: the person or the partner? |

**Negatives** come in two kinds, scored together and printed apart: *clean* clips (same episode and person, no mistake or correction
nearby) and *look-alikes* (drafts a human reviewer rejected, at least 10 s from any real mistake).
**Groups** (recording day × task domain) are the unit for the bootstrap and for cross-fitting, so one day's participants never
appear on both sides of a split.

## What is in this repository

```
bench/
├── mk_items_v5.py      build the frozen items from the audited labels
├── mk_items_v6.py      v5 anchors + the audited wording overlay (who, kind, description)
├── mk_probe_v5.py      validity probes: is the answer readable once more of the mistake is visible?
├── build_bundle.py     cut one self-contained 8 s clip per unique (episode, t0, t1)
├── run.py              open-weight models (Qwen3-VL, Qwen3-Omni) under any input condition
├── semg_tokens.py      wrist sEMG as native tokens for a VLM
├── wording_v6.py       view / identity sentences shared by every runner
├── or_run.py           hosted models through OpenRouter, same items and clips
├── or_agent.py         agentic entry: the model chooses what to look at (look, zoom, sensors)
├── onellm_run.py       OneLLM-7B zero-shot
├── omnisense_head.py   light fusion head over frozen video features + raw sensor windows
├── sensor_baseline.py  sensor-only control (no video, audio, or text)
└── score_v5.py         grouped-bootstrap scoring with no-model floors
```

```mermaid
flowchart LR
    L[audited labels] --> I[mk_items_v5 / v6]
    I --> B[build_bundle]
    I --> R[run.py]
    B --> O[or_run / or_agent]
    R --> A[answers.jsonl]
    O --> A
    S[sensor_baseline / omnisense_head] --> A
    A --> C[score_v5]
```

## Install

Python 3.10+. The item builders and the scorer use only the standard library. The sensor baseline needs `numpy` and `scikit-learn`; clip cutting and the hosted-model runners need `numpy`, `opencv-python`, and `ffmpeg` on the path; the open-weight runners need `torch` and `transformers`. Qwen3-Omni needs a GPU with about 141 GB (one H200); Qwen3-VL-8B runs on smaller cards at reduced frame counts.

```bash
pip install numpy scikit-learn opencv-python torch transformers
```

## Quick start

```bash
# 1. questions from the audited labels (deterministic: same labels, same seed, byte-identical items)
python bench/mk_items_v5.py --root <dataset root> --out mk_v5.jsonl
python bench/mk_items_v6.py --root <dataset root> --overlay mk_wording_v6.json --out mk_v6.jsonl

# 2. run a model on exactly the same inputs
python bench/run.py mk_v6.jsonl --model qwen3vl --cond all --out answers/qwen3vl_all.jsonl

#    hosted models and the agentic run (reads OPENROUTER_API_KEY from the environment)
python bench/build_bundle.py mk_v5.jsonl --data <dataset root> --out bundle
python bench/or_run.py mk_v6.jsonl --bundle bundle --model <openrouter id> --cond all --out answers/hosted.jsonl
python bench/or_agent.py mk_v6.jsonl --bundle bundle --data <dataset root> --model <openrouter id> --out answers/agent.jsonl

# 3. score
python bench/score_v5.py mk_v5.jsonl answers/*.jsonl --json results.json
```

### Input conditions (`--cond`)

| Condition | What the model gets |
|---|---|
| `none` | the question only: a text baseline, since a question answerable without watching is broken |
| `ego` | the head camera of the person asked about |
| `exo` | one room camera |
| `all` | both head cameras and the room cameras, as one mosaic |
| `all+audio` | plus both headset microphones (omni models) |
| `all+audio+sig` | plus gaze, head motion, wrist motion, voice activity, and sEMG drawn under every frame |

## Scoring

`score_v5.py` counts only eligible items and treats unparsed answers as wrong.

- **Yes/no tasks** (anticipate, detect, recovered, intervene): balanced accuracy, `(TPR + TNR) / 2`, where TNR averages the clean and
  look-alike specificities. Both are also printed.
- **Multi-way tasks** (type, who): accuracy.
- **Intervals:** 95% bootstrap over *groups* (recording day × domain), so all questions of a group stay together.
- **Floors:** always-A, always-B, and majority rows are printed per task, so every score has its no-model baseline beside it.

## Data

The dataset and the benchmark files are released by the camera-ready deadline. Until then the
[project page](https://ostadabbas.github.io/BEYOND/) shows representative clips, the label types, and all aggregate statistics.
Personal attributes are reported only in aggregate; faces are blurred in the material shown for review.

## Notes

- API keys are read from the environment (`OPENROUTER_API_KEY`) or an `--env` file, never from the repository, and are never printed.
- `onellm_run.py` expects a local OneLLM checkout (`ONELLM`) and checkpoint (`ONELLM_CKPT`); see its header.
- This repository is deliberately minimal: it contains what is needed to reproduce the published benchmark numbers, not the capture
  and annotation tooling.

## Citation

A BibTeX entry will be added when the paper is published.

## Contact

ACLAB, Northeastern University · [github.com/ostadabbas](https://github.com/ostadabbas)
