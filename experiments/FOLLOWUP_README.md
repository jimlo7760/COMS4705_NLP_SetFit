# BANKING77 representation-adaptation follow-ups

This study compares frozen sentence representations, pairwise SetFit adaptation,
and supervised cross-entropy fine-tuning for fine-grained banking intent detection.
The follow-ups examine checkpoint selection, the CE training budget and schedule,
and the role of the initial encoder.

## Implementation

`setfit_study/followup.py` defines the experiment grid and validation/test stages.
`followup_train.py` implements training and checkpoint selection, and
`followup_report.py` aggregates records and predictions. These modules reuse the
existing encoder, pair sampler, data splits, and evaluation functions.
`final_followup.ipynb` provides a notebook interface to the same command-line pipeline.

The initial encoders are `sentence-transformers/all-MiniLM-L6-v2` and
`nreimers/MiniLM-L6-H384-uncased`. The underlying methods and checkpoints are
attributed in the project bibliography and model cards. No new architecture is claimed.

## Experimental protocol

BANKING77 has 77 intent labels. The fixed 8/32-shot training subsets contain
616/2,464 examples and share 965 labeled validation examples. Seed 0 is used for
learning-rate selection; final runs use seeds 11, 22, and 33.

- Early checkpoints: SetFit evaluates update 0 and every 10 updates through 100,
  retaining the original later grid and 300/1,000-update learning-rate schedules.
  Frozen+LR is rerun on the same machine.
- CE budget: 32-shot runs compare 1,000 and 2,000 updates. Each starts from the
  initial encoder; warmup and linear decay span the respective update budget.
  This comparison changes both the budget and its associated schedule.
- Base encoder: both tuned methods select an encoder learning rate from
  1e-5 and 3e-5 on seed-0 validation. The CE head rate is fixed at 1e-3.

The study includes 44 formal runs (8 tuning and 36 final-seed runs), plus six
smoke checks. Checkpoints are selected by validation macro-F1, with earlier
checkpoints retained on ties. Final test evaluation is a separate locked stage.
The follow-ups were motivated by the milestone results; the official test set
is reused for the predefined comparisons.

## Reproduction

From the repository root, on a CUDA-enabled machine:

```bash
bash experiments/bootstrap_followup.sh gpu
bash experiments/run_followup.sh audit
bash experiments/run_followup.sh smoke --device cuda
bash experiments/run_followup.sh smoke --smoke-model base --device cuda
bash experiments/run_followup.sh early --device cuda
bash experiments/run_followup.sh ce --device cuda
bash experiments/run_followup.sh base-tune --device cuda
bash experiments/run_followup.sh base-select
bash experiments/run_followup.sh base-final --device cuda
bash experiments/run_followup.sh report
bash experiments/run_followup.sh lock-test
bash experiments/run_followup.sh test --device cuda
bash experiments/run_followup.sh report
```

`requirements-followup.txt` records dependencies. The setup script preserves an
available PyTorch installation and otherwise installs the reference build.
Completed runs are skipped; an interrupted unfinished run restarts from its
initialization. Runtime and source consistency are checked within an output directory.

## Recorded results

The completed GPU study is recorded in `results/final_followup/`:

- `runs/`: training configurations, validation histories and selected checkpoints.
- `test/` and `preds/`: test metrics and row-level validation/test predictions.
- `analysis/`: aggregate scores, paired differences and error diagnostics.
- `figures/`: validation curves and encoder comparisons.
- `protocol.json`, `base_selection.json`, `test_lock.json`, `environment.json`
  and `pip_freeze.txt`: protocol, selection and provenance records.

`results/followup_logs/` contains stage logs. Files prefixed `existing_` summarize
the earlier milestone predictions. The 40-request diagnostic sample is balanced
across correctness groups and is not a prevalence estimate. Qualitative annotations
are not included in the quantitative results.

Recorded tables and figures can be inspected without training. Reproduction of
model inference requires the selected model artifacts or fresh training because
large checkpoint files are excluded from the lightweight result archive.

```bash
python3 experiments/package_followup.py
```

This exports `final_followup_results.zip`, containing lightweight records, predictions,
figures and logs, without model weights or the full project source.
