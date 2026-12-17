runs.csv: one row per completed new training run. test columns stay empty until the test stage.
summary.csv: means and sample SD across available seeds; check n before reporting.
paired_setfit_minus_frozen.csv: same seed/size/initial model, differences in percentage points.
existing_*: recomputed OLD milestone predictions; not new training results.
human_review_40.csv: blank human annotations, not completed human judgments.
Do not compare CPU and GPU wall times as method effects. CE-2000 also stretches the LR schedule.
Early-grid cost includes more validation/LR fits; it is not the original coarse-grid cost.
