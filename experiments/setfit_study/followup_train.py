"""Validation-only follow-ups, reusing the milestone encoder, pairs and metrics.

Original training modules are unchanged. Checkpoints saved here are final selected
models, not optimizer-resume checkpoints. An interrupted unfinished run restarts;
completed JSON records are skipped by followup.py.
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import config as C
from .evaluate import compute_metrics, fit_logreg, predictions_frame
from .pairs import build_setfit_pairs
from .utils import (TimeLedger, batches, linear_warmup_decay, log, make_grad_scaler,
                    peak_memory_mb, reset_peak_memory, set_seed, snapshot, wall_clock)


def eval_steps(method, k, total, dense=True):
    if method == "frozen":
        return [0]
    original = set(range(C.EVAL_EVERY[k], total + 1, C.EVAL_EVERY[k]))
    original.add(total)
    if method == "setfit" and dense:
        original.update([0, *range(10, min(100, total) + 1, 10)])
    return sorted(original)


def _rng_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def _restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state_all(state[3])


def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def train(job, train, val, labels, factory, device, use_amp, artifact_dir):
    """No test frame accepted. All checkpoint choices use validation macro-F1."""
    set_seed(job["seed"])
    rng = np.random.default_rng(job["seed"])
    enc = factory()
    method = job["method"]
    head = nn.Linear(enc.dim, len(labels)).to(device) if method == "ce" else None
    model = nn.ModuleDict({"encoder": enc, "head": head}) if head is not None else enc
    texts = train.text.tolist()
    y = train.label_id.to_numpy()
    y_val = val.label_id.to_numpy()
    reset_peak_memory(device)
    ledger = TimeLedger(device)
    t0 = wall_clock(device)
    history, loss_curve = [], []
    best_score, best_step, best_state = -1., None, None

    def validate(step, mean_loss=None):
        nonlocal best_score, best_step, best_state
        # Save/restore RNG so adding evaluations cannot change future dropout draws.
        saved_rng = _rng_state()
        try:
            if method != "ce":
                with ledger.section("checkpoint_train_embedding"):
                    X = enc.encode(texts)
                with ledger.section("checkpoint_lr_fit"):
                    clf, lr_info = fit_logreg(X, y)
                with ledger.section("checkpoint_validation"):
                    pred = clf.predict(enc.encode(val.text.tolist()))
            else:
                lr_info = {}
                with ledger.section("checkpoint_validation"), torch.no_grad():
                    X_val = enc.encode(val.text.tolist())
                    pred = head(torch.as_tensor(X_val, device=device)).argmax(-1).cpu().numpy()
            m = compute_metrics(y_val, pred, len(labels))
            with ledger.section("checkpoint_selection"):
                if m["macro_f1"] > best_score:
                    best_score, best_step, best_state = m["macro_f1"], step, snapshot(model)
            history.append(dict(step=step, train_loss=mean_loss,
                                val_macro_f1=m["macro_f1"], val_accuracy=m["accuracy"],
                                **lr_info))
            log(f"{job['id']} step {step}: val F1 {m['macro_f1']:.5f}")
        finally:
            _restore_rng(saved_rng)

    total = job["updates"]
    points = set(job["eval_steps"])
    # Match original pair construction and shuffle stream before step-0 validation.
    if method == "setfit":
        with ledger.section("pair_build"):
            a, b, z = build_setfit_pairs(y, rng, C.N_POS, C.N_NEG)
        n_items = len(z)
    else:
        n_items = len(texts)
    if method == "frozen":
        # The baseline fits LR once. Validation does not select among baseline
        # checkpoints, so it is outside the baseline's training interval.
        with ledger.section("final_train_embedding"):
            X = enc.encode(texts)
        with ledger.section("final_lr_fit"):
            classifier, classifier_info = fit_logreg(X, y)
        frozen_wall = wall_clock(device) - t0
        with ledger.section("baseline_validation"):
            pred = classifier.predict(enc.encode(val.text.tolist()))
            m = compute_metrics(y_val, pred, len(labels))
        best_score, best_step, best_state = m["macro_f1"], 0, snapshot(model)
        history.append(dict(step=0, train_loss=None, val_macro_f1=best_score,
                            val_accuracy=m["accuracy"], **classifier_info))
        log(f"{job['id']} step 0: val F1 {best_score:.5f}")
    elif 0 in points:
        validate(0)
    if method != "frozen":
        groups = [{"params": enc.parameters(), "lr": job["lr"]}]
        if head is not None:
            groups.append({"params": head.parameters(), "lr": job["head_lr"]})
        opt = torch.optim.AdamW(groups, weight_decay=C.WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, linear_warmup_decay(total, C.WARMUP_FRAC))
        scaler = make_grad_scaler(use_amp)
        stream = batches(n_items, C.BATCH_SIZE, rng)
        loss_window = []
        for step in range(1, total + 1):
            idx = next(stream)
            with ledger.section("encoder_update"):
                model.train()
                if method == "setfit":
                    n = len(idx)
                    vectors = enc([texts[i] for i in a[idx]] + [texts[i] for i in b[idx]])
                    similarity = (vectors[:n] * vectors[n:]).sum(-1)
                    loss = F.mse_loss(similarity, torch.as_tensor(z[idx], device=device))
                else:
                    logits = head(enc([texts[i] for i in idx]))
                    loss = F.cross_entropy(logits, torch.as_tensor(y[idx], device=device))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
                sched.step()
                loss_window.append(float(loss.detach()))
            if step % 10 == 0 or step == total:
                loss_curve.append([step, float(np.mean(loss_window))])
                loss_window = []
            if step in points:
                validate(step, loss_curve[-1][1] if loss_curve else None)
                history[-1]["next_update_learning_rates"] = sched.get_last_lr()
    if best_state is None:
        raise RuntimeError("No checkpoint was evaluated")
    model.load_state_dict(best_state)
    if method == "setfit":
        with ledger.section("final_train_embedding"):
            X = enc.encode(texts)
        with ledger.section("final_lr_fit"):
            classifier, classifier_info = fit_logreg(X, y)
    elif method == "ce":
        classifier, classifier_info = None, {}
    training_wall = frozen_wall if method == "frozen" else wall_clock(device) - t0

    # Serialization is separately timed, outside the training wall interval.
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    disk_start = time.perf_counter()
    atomic_torch_save({"model_state": best_state, "job": job,
                       "labels": labels, "dim": enc.dim,
                       "best_step": best_step}, artifact_dir / "best.pt")
    if classifier is not None:
        joblib.dump(classifier, artifact_dir / "classifier.joblib")
    disk_sec = time.perf_counter() - disk_start
    if method == "ce":
        with torch.no_grad():
            prediction = head(torch.as_tensor(enc.encode(val.text.tolist()), device=device)).argmax(-1).cpu().numpy()
    else:
        prediction = classifier.predict(enc.encode(val.text.tolist()))
    check = compute_metrics(y_val, prediction, len(labels))
    if abs(check["macro_f1"] - best_score) > 1e-8:
        raise RuntimeError("Restored checkpoint does not reproduce its validation score")
    coarse = [h for h in history if h["step"] > 0 and
              (h["step"] % C.EVAL_EVERY[job["k"]] == 0 or h["step"] == total)]
    coarse_best = max(coarse, key=lambda h: (h["val_macro_f1"], -h["step"])) if coarse else None
    result = dict(job=job, best_step=best_step, best_val_macro_f1=best_score,
                  coarse_grid_best=coarse_best, history=history, loss_curve=loss_curve,
                  n_pairs=n_items if method == "setfit" else 0,
                  n_train=len(train), n_val=len(val), test_macro_f1=None,
                  timing={"training_wall_sec": training_wall,
                          "components_sec": dict(ledger.seconds), "artifact_write_sec": disk_sec},
                  peak_gpu_memory_mib=peak_memory_mb(device), classifier_info=classifier_info)
    return result, predictions_frame(val, prediction, labels)


def evaluate_saved(job, test, labels, factory, device, artifact_dir):
    """Only called after protocol/selection locking by the separate test stage."""
    enc = factory()
    saved = torch.load(Path(artifact_dir) / "best.pt", map_location="cpu", weights_only=True)
    if saved["job"] != job or saved["labels"] != labels:
        raise RuntimeError("Saved model provenance mismatch")
    if job["method"] == "ce":
        head = nn.Linear(enc.dim, len(labels)).to(device)
        model = nn.ModuleDict({"encoder": enc, "head": head})
        model.load_state_dict(saved["model_state"])
        with torch.no_grad():
            prediction = head(torch.as_tensor(enc.encode(test.text.tolist()), device=device)).argmax(-1).cpu().numpy()
    else:
        enc.load_state_dict(saved["model_state"])
        clf = joblib.load(Path(artifact_dir) / "classifier.joblib")
        prediction = clf.predict(enc.encode(test.text.tolist()))
    return compute_metrics(test.label_id, prediction, len(labels)), predictions_frame(test, prediction, labels)
