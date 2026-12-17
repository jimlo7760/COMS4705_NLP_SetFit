# Few-shot BANKING77 intent classification: a controlled study of SetFit

COMS 4705 (Fall 2026) final project.

| Folder | Contents |
| --- | --- |
| [`proposal/`](proposal/) | Submitted proposal (`main.tex`, `main.pdf`), the earlier placeholder draft (`SetFit_BANKING77_Proposal.tex`), the course template (`template.tex`), the data audit (`data_audit.json`) and the Chinese notes (`README_CN.md`, `SetFit_BANKING77_Chinese_Guide.md`). |
| [`milestone/`](milestone/) | Milestone report (`COMS4705_Milestone_Report.tex`, `.pdf`), its figure, bibliography, the course milestone template and `results_log_template.csv`. |
| [`experiments/`](experiments/) | The `setfit_study` pipeline, tests, the Colab notebook and the Colab and GCP VM guides. |
| [`data/`](data/) | The raw BANKING77 CSVs and the cleaned validation, test and few-shot training splits the pipeline built from them. See [Data](#data). |
| [`final_report/`](final_report/) | Final report (`COMS4705_Final_Report.tex`, `.pdf`), its bibliography, figures, generated tables and number macros. |
| `results_final/` | Generated locally by the final protocol. The repository includes the final tables and figures. See [Final-report results](#final-report-results). |
| [`results/`](results/) | Output of the milestone run (per-run records, predictions, summary tables, the LaTeX results table and the tuning-curve figure). See [Milestone results](#milestone-results). |

The pipeline writes `data/` and its results folder (`results_final/` by default; the milestone run
is in `results/`) next to `experiments/`, so they stay at the top level.

Each LaTeX folder compiles on its own with pdfLaTeX: open the folder in Overleaf, or run
`pdflatex` / `bibtex` inside it.

To run the experiments, see [`experiments/COLAB_SETUP.md`](experiments/COLAB_SETUP.md) or
[`experiments/GCP_VM_SETUP.md`](experiments/GCP_VM_SETUP.md).

## Verification and regression tests

The pair sampler now rejects infeasible requests before sampling and checks neighbor indices,
labels, uniqueness and embedding validity. On identical CPU inputs, the ordered pairs matched
the original sampler across all 24 configurations. The checkpoint regression test now compares
the milestone schedule (steps 50 and 100) against validation every ten steps from step zero.
The suite includes 29 new sampler cases and six new prediction-alignment cases. All 57 tests passed.

From a full checkout with the [experiment dependencies](experiments/requirements.txt) installed,
run the following commands from the repository root on macOS or Linux. Use a fresh output directory.

```bash
PYTHONPATH=experiments python -m pytest -q experiments/tests verification
python verification/audit.py --out ../banking77-audit
```

The [audit](verification/audit.py) reconstructs the eight nested samples, checks for cross-split
overlap, verifies random pairs and recomputes test metrics from the 18 milestone and 36 follow-up
prediction files. It also checks the final tables against the frozen controls and published error
transitions. The archived runs use separate protocols. The dedicated final-run predictions are
absent, so the audit cannot recompute final macro-F1 for the adapted models.

To check the two nearest other-intent neighbors per anchor, use the public model revisions
recorded in the follow-up runs. The optional commands below require the Hugging Face CLI.
Without model paths the audit explicitly skips this step.

```bash
hf download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --include 'model.safetensors' '*.json' 'vocab.txt' --local-dir ../models/st
hf download nreimers/MiniLM-L6-H384-uncased --revision 3276f0fac9d818781d7a1327b3ff818fc4e643c0 --include 'pytorch_model.bin' '*.json' 'vocab.txt' --local-dir ../models/base
HF_HUB_OFFLINE=1 python verification/audit.py --out ../banking77-full --models ../models
```

The CPU checks used Python 3.12.16, PyTorch 2.8.0, Transformers 4.57.3, NumPy 2.3.5,
pandas 2.2.3, scikit-learn 1.8.0 and pytest 8.4.2. Use LF line endings for the checked-in splits.
The code archive in `final_report/` contains source and tests. The audit and its prediction
fixtures use the repository's `data/`, `results/` and `final_report/tables/` directories.

## Data

Built by the `data` stage of `setfit_study.run_all` from the PolyAI BANKING77 release
(77 intents). The protocol, source URLs and SHA-256 hashes of every file are recorded in
[`data/split_manifest.json`](data/split_manifest.json); the pipeline checks these hashes before it
reuses the folder.

Cleaning: strip outer whitespace, drop 4 redundant training rows, and drop the 6 training texts
that also occur in the test set (listed in the manifest). That leaves 9,993 clean training rows.
The validation set is 10% of each class (seed 2026); the remaining 9,028 rows form the pool the
few-shot samples are drawn from.

| File | Rows | Contents |
| --- | ---: | --- |
| `raw/train.csv`, `raw/test.csv` | 10,003 / 3,080 | Original BANKING77 files, columns `text,category`. |
| `label_map.json` | 77 | Intent names; a row's `label_id` is its index in this list. |
| `val.csv` | 965 | Validation split, used for tuning and checkpoint selection. |
| `test.csv` | 3,080 | Full original test set, scored once per final run. |
| `train_k8_seed{0,11,22,33}.csv` | 616 each | 8 examples per intent. |
| `train_k32_seed{0,11,22,33}.csv` | 2,464 each | 32 examples per intent. For each seed the 8-shot sample is nested inside the 32-shot one. |
| `split_manifest.json` | | Protocol, audit counts, removed overlap texts and file hashes. |

The cleaned CSVs share the columns `row_id,text,label,label_id`. Seed 0 is used only for tuning on
validation; seeds 11, 22 and 33 are the final runs.

## Final-report results

The final report ([`final_report/`](final_report/)) uses a revised protocol, run in December 2026
(see [`experiments/GCP_VM_SETUP.md`](experiments/GCP_VM_SETUP.md), section 8):

- each method's learning rate **and update budget** are tuned on seed-0 validation, with
  checkpoints every 10 updates up to update 100; a budget on the edge of its grid got up to two
  extensions (see [selected budgets](final_report/tables/main_results.tex));
- every method also starts from the non-contrastive base checkpoint of all-MiniLM-L6-v2
  (`nreimers/MiniLM-L6-H384-uncased`);
- **SetFit-HN**: 2 of each text's 4 negatives are its nearest other-intent training texts under the
  initial encoder (reuses SetFit's locked settings).

Test macro-F1 (%), mean ± SD over seeds 11, 22 and 33, and the paired difference from Frozen+LR
(mean [min, max]) ([Table 1](final_report/tables/main_results.tex)):

| Encoder | Method | Macro-F1, 8-shot | Macro-F1, 32-shot | Δ vs Frozen+LR, 8-shot | Δ vs Frozen+LR, 32-shot | (lr, updates), 8-shot | (lr, updates), 32-shot |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all-MiniLM-L6-v2 | Frozen+LR | 78.8 ± 0.3 | 87.3 ± 0.2 | – | – | – | – |
| all-MiniLM-L6-v2 | CE tuning | 81.8 ± 0.6 | 89.2 ± 0.3 | +2.9 [+2.2, +3.7] | +1.9 [+1.4, +2.3] | 3e-05, 2,400 | 1e-05, 16,000 |
| all-MiniLM-L6-v2 | SetFit | 78.8 ± 0.2 | 87.2 ± 0.2 | 0.0 [-0.1, +0.1] | -0.1 [-0.1, 0.0] | 1e-05, 300 | 1e-05, 300 |
| all-MiniLM-L6-v2 | SetFit-HN | 82.1 ± 0.6 | 88.8 ± 0.6 | +3.2 [+2.4, +3.9] | +1.6 [+1.1, +2.0] | 1e-05, 300 | 1e-05, 300 |
| MiniLM-L6 base | Frozen+LR | 39.0 ± 1.8 | 55.9 ± 0.2 | – | – | – | – |
| MiniLM-L6 base | CE tuning | 76.3 ± 0.3 | 88.1 ± 0.1 | +37.4 [+35.3, +38.7] | +32.2 [+32.0, +32.3] | 3e-05, 2,400 | 3e-05, 16,000 |
| MiniLM-L6 base | SetFit | 60.4 ± 2.5 | 74.5 ± 0.8 | +21.4 [+16.5, +24.5] | +18.6 [+17.8, +19.5] | 3e-05, 1,200 | 3e-05, 4,000 |
| MiniLM-L6 base | SetFit-HN | 58.8 ± 4.3 | 75.1 ± 0.6 | +19.9 [+16.2, +21.9] | +19.2 [+18.6, +19.8] | 3e-05, 1,200 | 3e-05, 4,000 |

Training time of each locked setting, re-run alone on the GPU on the seed-0 sample
([timing summary](final_report/tables/timing_summary.csv)):

| Method (all-MiniLM-L6-v2) | Train time (s), 8-shot | Train time (s), 32-shot |
| --- | ---: | ---: |
| Frozen+LR | 1.4 | 2.7 |
| CE tuning | 96.7 | 594.8 |
| SetFit | 25.5 | 41.5 |
| SetFit-HN | 24.0 | 40.3 |

`results_final/` has the same layout as `results/` (below), plus `timing_summary.csv`,
`per_class_test_scores.csv`, `per_class_differences.csv`, `figures/budget_curves.{pdf,png}`,
`error_analysis/st_seed11_k8_correctness_sample_labeled.csv` (the 40 drawn errors with one
annotator's categories) and `logs/driver_status.txt` (the order of all stages, extensions and
locks). The report's figures, tables and every number its text cites are generated by
[`experiments/make_report_assets.py`](experiments/make_report_assets.py) into
`final_report/figures/` and `final_report/tables/`.

## Milestone results

All runs use `sentence-transformers/all-MiniLM-L6-v2` on one NVIDIA L4 GPU with FP16 autocast.
Learning rates were tuned on seed 0 (validation only) and then locked
([`results/selected_hparams.json`](results/selected_hparams.json)): CE tuning uses 3e-5 with a
head learning rate of 1e-3, and SetFit uses 1e-5, for both shot counts.

Test results, mean ± SD over seeds 11, 22 and 33
(from [`results/summary.csv`](results/summary.csv)):

| Method | Macro-F1, 8-shot | Macro-F1, 32-shot | Accuracy, 8-shot | Accuracy, 32-shot | Train time (s), 8-shot | Train time (s), 32-shot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen+LR | **0.788 ± 0.003** | **0.873 ± 0.002** | **0.798** | **0.874** | 0.7 | 1.7 |
| CE tuning | 0.706 ± 0.015 | 0.836 ± 0.002 | 0.724 | 0.841 | 12.2 | 37.6 |
| SetFit | 0.786 ± 0.002 | 0.871 ± 0.002 | 0.796 | 0.873 | 18.0 | 63.6 |

On every seed, SetFit beats CE tuning by 3.3 to 9.4 macro-F1 points, but finishes 0.03 to 0.28
points below Frozen+LR while training 16 to 50 times longer
([`results/paired_differences.csv`](results/paired_differences.csv)). The same table in LaTeX is
[`results/table_main.tex`](results/table_main.tex).

| Path | Contents |
| --- | --- |
| `results_log.csv` | One row per final run: test and validation scores, timing breakdown, peak GPU memory, environment. |
| `summary.csv` | Mean and SD per method and shot count (the table above). |
| `paired_differences.csv` | Per-seed differences in test macro-F1 and accuracy between methods, and the ratio of their training times. |
| `tuning_summary.csv` | Seed-0 validation scores for every learning-rate candidate. |
| `selected_hparams.json` | The locked learning rates and the selection rule. |
| `table_main.tex` | Main results table for the report. |
| `figures/tuning_curves.{pdf,png}` | Validation macro-F1 and training loss (CE loss, SetFit pair loss) over encoder updates for the tuning runs. |
| `confusable_pairs.json` | The five most-confused intent pairs, locked from seed-0 8-shot Frozen+LR validation predictions. |
| `confusable_pairs_test.csv` | Test confusion rate on those pairs for each final run. |
| `error_analysis/seed11_k8_correctness_sample.csv` | 40 seed-11 8-shot test examples, 10 from each cell: both right, both wrong, SetFit fixes a Frozen+LR error, SetFit breaks a Frozen+LR success. |
| `runs/<run_id>.json` | Full record of each run: config, environment, scores, per-class recall and training curve. |
| `preds/<run_id>_{val,test}.csv` | Per-example predictions (`row_id,true_id,pred_id,true_label,pred_label`). |
| `env/<stage>_<time>.json` | Python, CUDA and GPU details and `pip freeze` for each pipeline stage. |
| `smoke/` | Records and predictions from the 10-update smoke test; not used in the results. |

Run IDs read `<method>_k<shots>_seed<seed>[_lr<lr>][_hlr<head lr>]_<phase>`, where the phase is
`tuning` (validation only) or `final` (scored once on test). The stage logs in `results/logs/`
are not tracked in Git, since `*.log` is ignored.

## Final follow-up experiments

The follow-up code is in `experiments/setfit_study/followup*.py`.
It evaluates earlier SetFit checkpoints, compares 1,000- and
2,000-update CE schedules, and repeats the comparison with the
base MiniLM encoder.

The experiment protocol and reproduction commands are documented in
[experiments/FOLLOWUP_README.md](experiments/FOLLOWUP_README.md).
Dependencies are listed in `experiments/requirements-followup.txt`.

New experiment records, validation/test predictions, tables and figures
are in `results/final_followup/`.
Stage logs are in `results/followup_logs/`.

The existing milestone data and results are preserved.
