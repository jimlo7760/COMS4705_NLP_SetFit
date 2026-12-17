"""Single source of truth for the study protocol (mirrors the proposal).

Change a value here only if you also report the change in the milestone/final
report ("changes since the proposal").

Final-report protocol (changes since the milestone, after the TA's feedback):
  * the update budget is tuned jointly with the learning rate on seed-0 validation
    (BUDGETS), instead of one fixed cap per training size;
  * checkpoints are validated every 10 updates up to update 100, then every
    EVAL_EVERY updates (the milestone validated only every 50/100);
  * every method can start from either encoder in ENCODERS (encoder ablation);
  * SetFit-HN: the proposal's optional hard-negative variant of SetFit.
The milestone run used the earlier code (code fingerprint f84d502ab77e561e) and is kept
unchanged in results/.
"""

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
# all-MiniLM-L6-v2 was contrastively fine-tuned from this checkpoint (its model card):
# same architecture and tokenizer, but no sentence-level training.
BASE_MODEL_ID = "nreimers/MiniLM-L6-H384-uncased"
ENCODERS = {"st": MODEL_ID, "base": BASE_MODEL_ID}
DEFAULT_ENCODER = "st"

# Output folder under the project root. The milestone run is in results/.
RESULTS_DIRNAME = "results_final"

# --- data source (author-released CSVs) and the audit numbers from the proposal ---
DATA_BASE_URL = ("https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
                 "master/banking_data/")
RAW_FILES = {"train": "train.csv", "test": "test.csv"}
RAW_SHA256 = {  # copied from data_audit.json in the proposal folder
    "train": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
# data.py recomputes all of these and stops if any differs. Do not edit them to
# make a failing check pass: find out why the source changed and report it.
EXPECTED_COUNTS = {
    "original_train": 10003,
    "original_test": 3080,
    "label_conflicts": 0,
    "redundant_train_rows": 4,
    "cross_split_train_texts": 6,
    "clean_train": 9993,
    "n_classes": 77,
    "validation": 965,
    "pool": 9028,
    "min_pool_per_class": 32,
}

# --- seeds and sizes ---
VAL_SEED = 2026            # validation split (and the error-analysis sample)
TUNING_SEED = 0            # learning-rate and budget selection only; never scored on test
FINAL_SEEDS = (11, 22, 33)
SHOTS = (8, 32)            # nested: the 8-shot set is a prefix of the 32-shot set
LEARNING_RATES = (1e-5, 3e-5)

# --- encoder training (CE tuning and SetFit) ---
MAX_LENGTH = 128
BATCH_SIZE = 32            # sentences for CE, pairs (= 64 sentences) for SetFit
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
WARMUP_FRAC = 0.10
MAX_UPDATES = {8: 300, 32: 1000}   # milestone caps (smoke test and offline tests use these)
EVAL_EVERY = {8: 50, 32: 100}      # coarse checkpoint interval
DENSE_EVAL_UNTIL = 100             # ... plus a checkpoint every DENSE_EVAL_EVERY updates
DENSE_EVAL_EVERY = 10              #     up to DENSE_EVAL_UNTIL
N_POS, N_NEG = 4, 4        # SetFit partners per anchor
N_HARD = 2                 # SetFit-HN: negatives per anchor taken from nearest other-label texts
ENCODE_BATCH_SIZE = 256    # inference only
CE_HEAD_LR = 1e-3          # CE's 77-way head: own learning rate, locked at the milestone

# --- logistic regression used by Frozen+LR and SetFit ---
LR_PARAMS = dict(solver="lbfgs", C=1.0, fit_intercept=True, max_iter=2000)

# --- method names (match the report) ---
FROZEN, CE, SETFIT, SETFIT_HN = "Frozen+LR", "CE tuning", "SetFit", "SetFit-HN"
METHODS = (FROZEN, CE, SETFIT, SETFIT_HN)
TUNED_METHODS = (CE, SETFIT)       # SetFit-HN reuses SetFit's locked settings (proposal)
METHOD_SLUG = {FROZEN: "frozen", CE: "ce", SETFIT: "setfit", SETFIT_HN: "setfithn"}
SLUG_METHOD = {v: k for k, v in METHOD_SLUG.items()}

# Update budgets, tuned jointly with the learning rate on seed-0 validation. Each grid holds
# the milestone cap and extends in the direction the milestone's validation curves pointed:
# shorter for SetFit (best at its first checkpoint), longer for CE (best at or near its last).
# Both methods get 2 learning rates x 3 budgets = 6 tuning runs per training size.
BUDGETS = {
    SETFIT: {8: (50, 100, 300), 32: (100, 300, 1000)},
    CE: {8: (300, 600, 1200), 32: (1000, 2000, 4000)},
}
