# Demystifying Interleaved Visual Reasoning

Official codebase and aggregated benchmark tables for **Demystifying Interleaved Visual Reasoning**.

- **Project Page:** [https://demystifying-interleave.github.io/demystifying-interleaved-visual-reasoning/](https://demystifying-interleave.github.io/demystifying-interleaved-visual-reasoning/)
- **Evaluation Traces & Results (Hugging Face):** [demystifying-interleave-visual-reasoning/result](https://huggingface.co/datasets/demystifying-interleave-visual-reasoning/result)

---

## Overview

Unified multimodal models can generate an intermediate *"thinking image"* mid-reasoning, read it back into context, and continue generating text before producing a final answer. This repository provides the evaluation, causal intervention, mechanistic probing, and controlled retraining code used to dissect interleaved visual reasoning across **4 unified model families**, **30 benchmarks**, **17 paired image-swap interventions**, and **8 controlled training ablations**:

1. **Inference Modes (`standard`, `latent`, `direct`, `textcot`)** — Comparing decoded-pixel feedback (`standard`), raw generation-latent feedback (`latent`), direct answering without drawing (`direct`), and text-only chain-of-thought (`textcot`).
2. **Paired Image-Swap Interventions & Internal Mechanism** — Prefix-replay framework freezing pre-image reasoning tokens while replacing only the thinking image across 17 counterfactual conditions, ground-truth visual oracles, input-slot readability checks, layer-window attention knockouts, and hidden-state linear probes.
3. **Controlled Training Ablations** — Eight matched retraining recipes initialized from `BAGEL-7B-MoT` (`T1 interleaved`, `T3 readonly`, `T4 blackimg`, `T4 meanimg`, `T6 noimg`, `T6' noimgclean`, `T2 text`, `T5 answer`), plus cross-architecture SFT patches for `Show-o2-1.5B` and `VILA-U-7B`.

---

## Repository Structure

```text
├── bagel_repo/                # BAGEL / ThinkMorph inference & training stack with latent feedback support
├── VLMEvalKit_Thinkmorph/     # VLMEvalKit evaluation suite (thinkmorph & thinkmorph_latent)
├── patches/                   # Patches & configs for ThinkMorph ablations, Show-o2, and VILA-U
│   ├── ThinkMorph/            # 8 controlled training ablation YAML configs & dataset/trainer overlays
│   ├── Show-o/                # Show-o2-1.5B interleaved CoT dataset, trainer & configs
│   └── vila-u/                # VILA-U-7B interleaved CoT dataset, trainer & configs
├── scripts/
│   ├── eval_*_fast.py         # Sharded Stage-1 evaluation drivers (ThinkMorph, SenseNova-U1, Show-o2, VILA-U)
│   ├── demystify/             # Stage-2 prefix-replay 17 image swaps, GT oracles, readability & mechanism probes
│   ├── data/                  # 30-benchmark TSV builder & ThinkMorph training data converters
│   ├── train/                 # Stage-3 BAGEL/ThinkMorph controlled retraining data prep & launcher
│   ├── experiments/           # Multi-GPU experiment runners (30-bench eval, layer knockout, mechanism, readcheck)
│   ├── setup/                 # Model weight, benchmark TSV, and third-party repo setup scripts
│   ├── report/                # 30-benchmark score aggregation (scores30.py)
│   └── site/                  # Project website data, gallery, and animation builders
├── docs/
│   ├── standard_vs_latent.md  # Line-by-line code walkthrough of Standard vs. Latent feedback
│   └── scores/                # Aggregated 30-benchmark accuracy tables (scores30.json, scores30_tables.md)
└── env.example.sh             # Environment variable template ($LUMM_ROOT, $LUMM_MODELS, $LMUData)
```

---

## Quick Start

### 1. Environment & Data Setup

Configure paths via `env.example.sh`, then download base checkpoints and benchmark TSVs:

```bash
source env.example.sh
bash scripts/setup/download_models.sh
bash scripts/setup/download_lmudata.sh
python3 scripts/data/download_benchmarks.py
python3 scripts/data/build_bench_tsv.py
```

### 2. Stage 1 — Inference Modes (`standard`, `latent`, `direct`)

```bash
# Fast sharded evaluator (ThinkMorph / BAGEL checkpoints)
python3 scripts/eval_thinkmorph_fast.py --datasets VStarBench                      # standard
python3 scripts/eval_thinkmorph_fast.py --datasets VStarBench --latent             # latent
python3 scripts/eval_thinkmorph_fast.py --datasets VStarBench --direct --no-think  # direct

# SenseNova-U1 / U1.5 zero-shot interleaved evaluator
python3 scripts/eval_sensenova_fast.py --model-path $LUMM_MODELS/SenseNova-U1-8B-MoT-SFT --mode standard --img-cap-policy conclude

# Official VLMEvalKit_Thinkmorph driver
cd VLMEvalKit_Thinkmorph
python3 run.py --model thinkmorph        --data VStarBench --mode infer
python3 run.py --model thinkmorph_latent --data VStarBench --mode infer
```

See [`docs/standard_vs_latent.md`](docs/standard_vs_latent.md) for a line-by-line map of the `standard` vs. `latent` feedback implementation.

### 3. Stage 2 — Paired Image-Swap Interventions & Mechanism Analysis

```bash
# Trace pre-image reasoning and replay 17 counterfactual image conditions
bash scripts/demystify/run_intervene.sh thinkmorph "0 1 2 3" 2 trace
bash scripts/demystify/run_intervene.sh thinkmorph "0 1 2 3" 2 replay
python3 scripts/demystify/analyze_intervene.py results/stage2_hub/thinkmorph

# Layer-window attention knockout & ViT/VAE hidden-state mechanism probes
bash scripts/experiments/stage2_lko.sh
bash scripts/experiments/stage2_mech.sh
python3 scripts/demystify/mech_analyze.py results/stage2_mech/thinkmorph
```

### 4. Stage 3 — Controlled Training Ablations

```bash
# Prepare ThinkMorph training parquets for all ablation variants
python3 scripts/train/prep_thinkmorph_train.py

# Launch a controlled retraining variant from BAGEL-7B-MoT (e.g., interleaved_full, readonly, blackimg, meanimg, noimg_full, noimgclean_full, text, answer)
bash scripts/train/train_tm_ablation.sh noimgclean_full 8000
```

---

## Citation

```bibtex
@article{demystifying2026interleaved,
  title   = {Demystifying Interleaved Visual Reasoning},
  author  = {Anonymous Authors},
  journal = {arXiv preprint},
  year    = {2026}
}
```
