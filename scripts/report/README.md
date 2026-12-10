# scripts/report — numbers and heat-map slides for the 2026-12 write-up

Run everything with the system `python3` (needs pandas) from any directory; paths resolve from the repo root.
`results/` must be the Inspire results dir (override with `LUMM_RESULTS`), and `LUMM_ROOT` must hold
`data/LMUData` (default: `../latent-umm-root` next to the repo).

| script | what it does |
|---|---|
| `scores30.py` | Rebuilds every 30-subset table from `results/` → `docs/scores/scores30.json` + `docs/scores/scores30_tables.md`. Run this first whenever new results are scored. |
| `e30.py` | Shared helpers: the 30 subsets and 6 categories, panorama core-11 parser, `core_inspire` (scores our own result dirs), `ext` (reads `ext_scores.json`), `cats` (category means), `load_scores`. |
| `heat.py` | Slides `q2-draw` (standard − direct) and `ablation-core` (training ablations, core 11). |
| `heat2.py` | Slides `stage2-tm`, `sn-u1*` / `sn-u15` (17 interventions × 11 subsets), `maze-oracle`, `q1-latent`, `ext-controls`; `write_30` also writes an older `training-results`, which `write_tr.py` overwrites. |
| `permodel.py` | Current layout (2026-12-07): one Stage-1 page per model with all inference modes (`tm-modes`, `sn-*-modes`), the true-image oracle merged into `sn-readcheck`, and `training-results` with the Bagel and official rows. Supersedes `heat.write6/write15`, `heat2.write_oracle/write_30` and `write_tr.py`, kept for reference. |
| `write_tr.py` | Slide `training-results` (30 subsets, each variant vs its same-data reference). |
| `figs.py` | The Slides format caps a slide at 200 boxes, so each heat grid is rendered to a PNG with playwright and the grid swapped for an `<img>`. `render <ids>` → `docs/deck_2026-12-07/figs/<id>.png`; `swap <urls.json>` puts the uploaded image URLs into the slides. |

Order to regenerate the deck (`DECK_DIR` defaults to `docs/deck_2026-12-07/project`):

    python3 scripts/report/scores30.py
    cd scripts/report && python3 -c "import heat2; heat2.write_stage2()" && python3 permodel.py
    python3 figs.py render <ids>     # then upload the PNGs and run: python3 figs.py swap urls.json

Inputs besides `results/`: `docs/results_panorama_2026-12-02.md` (Stage-1 core 11, ThinkMorph Stage 2 §6.1) and
`results/demystify_sn/*.json` (SenseNova Stage 2). Numbers typed into the scripts by hand: the oracle table in
`heat2.write_oracle`, the ThinkMorph trainfmt maze 73.3 / 21.8 in `heat2.write_30`, and the core-11 rows of
`heat.write15`; all three come from result dirs listed in `docs/results_2026-12-07.md`.
