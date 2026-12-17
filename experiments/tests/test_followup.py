"""Offline regression checks; these do not validate CUDA or real model accuracy."""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from setfit_study import config as C
from setfit_study.common import RunData, RunSpec
from setfit_study.followup import make_job, plan, select_base
from setfit_study.followup_train import eval_steps, evaluate_saved, train
from setfit_study.followup_report import align_predictions
from setfit_study.train_setfit import run_setfit
from setfit_study.utils import read_json, write_json
from test_pipeline import DummyEncoder


def small_data():
    labels = [f"class{i}" for i in range(3)]
    def frame(n):
        return pd.DataFrame([dict(row_id=c*n+i, text=f"class{c} word{i%4} id{i}",
                                  label=labels[c], label_id=c) for c in range(3) for i in range(n)])
    return frame(8), frame(6), labels


def test_explicit_grids():
    assert eval_steps("setfit", 8, 300) == [0,10,20,30,40,50,60,70,80,90,100,150,200,250,300]
    assert eval_steps("setfit", 32, 1000) == sorted(set(range(0,101,10)) | set(range(100,1001,100)))
    assert eval_steps("ce", 32, 2000) == list(range(100,2001,100))


def test_dense_validation_preserves_legacy_trajectory(tmp_path, monkeypatch):
    tr, va, labels = small_data()
    dev = torch.device("cpu")
    job = make_job("test", "sentence", "setfit", 8, 11, 1e-3, updates=100)
    result, _ = train(job, tr, va, labels, DummyEncoder, dev, False, tmp_path / "sf")
    # Recreate the milestone cadence only for this control.
    monkeypatch.setattr(C, "DENSE_EVAL_UNTIL", 0)
    old, _ = run_setfit(RunSpec(C.SETFIT, 8, 11, "tuning", lr=1e-3,
                               max_updates=100, eval_every=50),
                        RunData(tr, va, None, labels), lambda _encoder: DummyEncoder(), dev, False)
    assert [h["step"] for h in old["history"]] == [50, 100]
    assert [h["step"] for h in result["history"]] == list(range(0, 101, 10))
    dense_by_step = {h["step"]:h["val_macro_f1"] for h in result["history"]}
    for h in old["history"]:
        assert dense_by_step[h["step"]] == pytest.approx(h["val_macro_f1"], abs=1e-10)
    np.testing.assert_allclose(result["loss_curve"], old["loss_curve"], rtol=0, atol=1e-8)
    assert result["best_val_macro_f1"] >= old["best_val_macro_f1"]


@pytest.mark.parametrize("method", ["frozen", "setfit", "ce"])
def test_saved_model_reproduces_validation(tmp_path, method):
    tr, va, labels = small_data()
    job = make_job("test", "sentence", method, 8, 11,
                   None if method == "frozen" else 1e-3,
                   updates=0 if method == "frozen" else 10)
    r, valpred = train(job, tr, va, labels, DummyEncoder, torch.device("cpu"), False, tmp_path)
    scores, pred = evaluate_saved(job, va, labels, DummyEncoder, torch.device("cpu"), tmp_path)
    assert scores["macro_f1"] == pytest.approx(r["best_val_macro_f1"])
    assert pred.equals(valpred)
    assert r["test_macro_f1"] is None
    if method == "frozen":
        components = r["timing"]["components_sec"]
        assert components.get("checkpoint_lr_fit", 0) == 0
        assert "final_lr_fit" in components


def test_row_alignment_and_integrity():
    a = pd.DataFrame(dict(row_id=[0,1], true_id=[0,1], pred_id=[1,1]))
    b = a.iloc[::-1].copy()
    p = align_predictions(a, b)
    assert (p.true_id_frozen == p.true_id_setfit).all()
    with pytest.raises(ValueError):
        align_predictions(a, b.iloc[:1])
    b.loc[b.row_id == 0, "true_id"] = 1
    with pytest.raises(ValueError):
        align_predictions(a, b)


def test_planned_run_counts(tmp_path):
    root = tmp_path
    write_json(root / "results" / "selected_hparams.json",
               {C.SETFIT:{"8":{"lr":1e-5},"32":{"lr":1e-5}},
                C.CE:{"8":{"lr":3e-5},"32":{"lr":3e-5}}})
    assert len(plan("early", root, root)) == 12
    assert len(plan("ce", root, root)) == 6
    assert len(plan("base-tune", root, root)) == 8
    write_json(root / "base_selection.json", {"rates":{m:{"8":1e-5,"32":3e-5} for m in ("setfit","ce")}})
    assert len(plan("base-final", root, root)) == 18


def test_selection_ties_and_lock(tmp_path):
    from setfit_study.followup import digest
    protocol = {"test":"protocol"}
    for m in ("setfit", "ce"):
        for k in (8,32):
            for lr in C.LEARNING_RATES:
                job = make_job("base_tune", "base", m, k, 0, lr)
                write_json(tmp_path / "runs" / (job["id"]+".json"),
                           {"best_val_macro_f1":0.5,"protocol_sha256":digest(protocol)})
    result = select_base(tmp_path, protocol)
    assert result["rates"]["setfit"]["8"] == 1e-5
    assert select_base(tmp_path, protocol) == result
    job = make_job("base_tune", "base", "setfit", 8, 0, 3e-5)
    write_json(tmp_path / "runs" / (job["id"]+".json"),
               {"best_val_macro_f1":0.9,"protocol_sha256":digest(protocol)})
    with pytest.raises(RuntimeError):
        select_base(tmp_path, protocol)


def test_execute_then_locked_test_and_skip(tmp_path, monkeypatch):
    from setfit_study import followup
    tr, va, labels = small_data()
    data = tmp_path / "data"
    data.mkdir()
    tr.to_csv(data / "train_k8_seed11.csv", index=False)
    va.to_csv(data / "val.csv", index=False)
    # Training must succeed even though no test CSV exists.
    write_json(data / "label_map.json", labels)
    protocol = {"models":{"sentence":"dummy"}, "model_revisions":{"sentence":"dummy-revision"}}
    output = tmp_path / "new_results"
    job = make_job("early", "sentence", "frozen", 8, 11)
    args = (job, tmp_path, output, protocol, torch.device("cpu"), False)
    first = followup.execute(*args, factory_override=DummyEncoder)
    assert first["test_macro_f1"] is None
    assert not (data / "test.csv").exists()
    assert followup.execute(*args, factory_override=DummyEncoder) == first
    altered = dict(job, lr=1e-4)
    with pytest.raises(RuntimeError):
        followup.execute(altered, *args[1:], factory_override=DummyEncoder)
    followup.lock_test(output, protocol)
    va.to_csv(data / "test.csv", index=False)
    monkeypatch.setattr(followup, "factory_for", lambda *a, **kw: DummyEncoder)
    followup.test_locked(tmp_path, output, protocol, torch.device("cpu"), False)
    result = output / "test" / (job["id"] + ".json")
    assert result.exists()
    stamp = result.stat().st_mtime_ns
    followup.test_locked(tmp_path, output, protocol, torch.device("cpu"), False)
    assert result.stat().st_mtime_ns == stamp


def test_test_lock_rejects_modified_classifier(tmp_path, monkeypatch):
    from setfit_study import followup
    tr, va, labels = small_data()
    data = tmp_path / "data"
    data.mkdir()
    tr.to_csv(data / "train_k8_seed11.csv", index=False)
    va.to_csv(data / "val.csv", index=False)
    va.to_csv(data / "test.csv", index=False)
    write_json(data / "label_map.json", labels)
    protocol = {"models":{"sentence":"dummy"}, "model_revisions":{"sentence":"dummy"}}
    output = tmp_path / "new_results"
    job = make_job("early", "sentence", "frozen", 8, 11)
    followup.execute(job, tmp_path, output, protocol, torch.device("cpu"), False,
                     factory_override=DummyEncoder)
    followup.lock_test(output, protocol)
    artifact = output / "checkpoints" / job["id"] / "classifier.joblib"
    artifact.write_bytes(artifact.read_bytes() + b"changed")
    with pytest.raises(RuntimeError, match="LR changed"):
        followup.test_locked(tmp_path, output, protocol, torch.device("cpu"), False)


def test_report_works_before_test_scores_exist(tmp_path):
    from setfit_study.followup_report import report
    tr, va, labels = small_data()
    (tmp_path / "data").mkdir()
    va.to_csv(tmp_path / "data/test.csv", index=False)
    output = tmp_path / "results/new"
    for method in ("frozen", "setfit"):
        job = make_job("early", "sentence", method, 8, 11,
                       None if method == "frozen" else 1e-3,
                       updates=0 if method == "frozen" else 10)
        result, _ = train(job, tr, va, labels, DummyEncoder, torch.device("cpu"),
                           False, output / "checkpoints" / job["id"])
        result.update(model_revision="dummy", env={"device":"cpu", "code_fingerprint":"test"})
        write_json(output / "runs" / (job["id"]+".json"), result)
    frame = report(tmp_path, output)
    assert len(frame) == 2 and frame.test_macro_f1.isna().all()
    paired = pd.read_csv(output / "analysis/paired_setfit_minus_frozen.csv")
    assert len(paired) == 1 and paired.test_delta_f1_pp.isna().all()
    assert (output / "figures/early.png").exists()
