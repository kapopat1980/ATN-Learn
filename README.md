# ATN-Learn

Code and result tables for "ATN-Learn: Attention-, Time- and Network-Aware Personalization of Micro-Learning Content Using a Constrained Contextual Bandit" (Kalpesh Popat, Marwadi University). Manuscript under preparation.

**Everything here is a simulation study.** Learners, mastery, attention, abandonment and learner-network pairing are simulated. The proxy attention signal is behavioural and unvalidated. Results are mostly ties or losses against collaborative filtering and popularity on learning gain; see the paper's Results and Limitations.

## Contents
- `atn_learn.py` - single-file experiment code (numpy and scipy only; pandas is used only for table inspection). Run `python atn_learn.py --selftest` first.
- `ATN_Learn_Experiments_v3.ipynb` - notebook that regenerates the tables (not run on Kaggle by the author; run it before relying on it).
- `results/progress_reward/` - the pre-specified surprise-weighted reward runs (seeds 700-709; `--reward_mode progress` or `band`), one folder per run.
- `results/` - all runs combined: `all_per_seed.csv`, `all_summary.csv`, `all_comparisons.csv` (column `run` names the run directory used in the paper) and `all_configs.json`.
- `scripts/` - shell scripts used for the tuning (validation seeds 300-307) and held-out test (seeds 400-409).

## Seeds used in the paper
0-9 development; 100-109 confirmatory; 200-209 real 5G traces; 300-307 validation; 400-409 held-out test; 500-509 EdNet-calibrated items.

## Data (not included)
- **Raca et al. 5G dataset** (GPL-3.0): https://github.com/uccmisl/5Gdataset . Unzip `5G-production-dataset.zip` and pass `--trace_dir <folder> --trace_col DL_bitrate`. The README does not state the unit of `DL_bitrate`; the code assumes kbit/s (unverified).
- **EdNet** (CC BY-NC 4.0, non-commercial): https://github.com/riiid/ednet . Download EdNet-KT1 user files and the Contents zip (`questions.csv`), then:
  `python atn_learn.py --kt1_dir <KT1 folder> --questions_csv <questions.csv> --make_items ednet_items.npz`
  and pass `--items_file ednet_items.npz`. Only item skill, difficulty and answer time are used; learner trajectories are not replayed.

## Example
```
python atn_learn.py --mode main --seed0 500 --seeds 10 --learners 60 --ablation --beta 0.1 --ts_v 0.1 --lam 0.5 \
  --trace_dir 5G-production-dataset --trace_col DL_bitrate --items_file ednet_items.npz --out ed_default
```
Known-budget and match-reward runs add `--known_budget 1 --reward_mode match`. Surprise-weighted rewards use `--reward_mode progress` or `--reward_mode band`. Results can differ slightly across numpy builds for linear Thompson sampling and one ablation.

## Licence
Code: MIT (see LICENSE). Data sets keep their own licences.

## Added analyses
- `analysis/ednet_validity.py <KT1 folder> <questions.csv>` - real-data check of the attention proxy and an observational difficulty-matching check (Sections 6.12). Run with `python -I`.
- Runs `t30_syn` (30-seed synthetic replication, seeds 600-629) and `ed_default`, `ed_def_b`, `ed_def_c` (EdNet-calibrated default, seeds 500-529) are in the combined result files.

## Citation
Archived on Zenodo: https://doi.org/10.5281/zenodo.25033162 . See `CITATION.cff`.
