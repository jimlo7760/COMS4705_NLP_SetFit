"""Final-project follow-ups. Run from experiments/: python -m setfit_study.followup --help."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pandas as pd
import torch

from . import config as C
from .data import build_splits, load_labels, load_split, load_train, make_nested_samples
from .followup_train import eval_steps, evaluate_saved, train
from .models import SentenceEncoder
from .utils import env_info, log, read_json, sha256_file, write_json

MODELS = {"sentence": "sentence-transformers/all-MiniLM-L6-v2",
          "base": "nreimers/MiniLM-L6-H384-uncased"}
BRANCH_BASE = "752b2024a22d7f7ca64ee581c56b81e1151e550e"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def source_hash():
    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def audit_data(root):
    """Compare existing split rows semantically, without rewriting teammate files.

    Repository raw CSV bytes differ from original download hashes (CSV serialization).
    We record both hashes and reconstruct exact row IDs/text/labels/order. Any semantic
    mismatch stops the run; a hash mismatch alone is recorded rather than concealed.
    Test labels are checked only in this one-time provenance audit, not model selection.
    """
    root = Path(root)
    raw = root / "data" / "raw"
    rebuilt = build_splits(pd.read_csv(raw / "train.csv", keep_default_na=False),
                           pd.read_csv(raw / "test.csv", keep_default_na=False),
                           expected=C.EXPECTED_COUNTS)
    columns = ["row_id", "text", "label", "label_id"]
    def compare(actual, expected):
        pd.testing.assert_frame_equal(actual[columns].reset_index(drop=True),
                                      expected[columns].reset_index(drop=True), check_dtype=False)
    compare(load_split(root, "val"), rebuilt["val"])
    compare(load_split(root, "test"), rebuilt["test"])
    assert load_labels(root) == rebuilt["labels"]
    for seed in (0, 11, 22, 33):
        samples = make_nested_samples(rebuilt["pool"], seed)
        for k in (8, 32):
            compare(load_train(root, k, seed), samples[k])
        assert set(samples[8].row_id) <= set(samples[32].row_id)
    names = ["val.csv", "test.csv", "label_map.json"] + [
        f"train_k{k}_seed{s}.csv" for s in (0, 11, 22, 33) for k in (8, 32)]
    raw_hashes = {s: sha256_file(raw / f"{s}.csv") for s in ("train", "test")}
    return {"audit": rebuilt["audit"], "semantic_splits_match": True,
            "file_sha256": {n: sha256_file(root / "data" / n) for n in names},
            "raw_sha256": raw_hashes, "proposal_raw_sha256": C.RAW_SHA256,
            "raw_byte_hashes_match": raw_hashes == C.RAW_SHA256}


def ensure_protocol(root, output, resolve_models=True):
    output = Path(output)
    path = output / "protocol.json"
    data = audit_data(root)
    if path.exists():
        protocol = read_json(path)
        if protocol["source_sha256"] != source_hash():
            raise RuntimeError("Code changed after protocol lock. Use a new output directory.")
        if protocol["data"]["file_sha256"] != data["file_sha256"]:
            raise RuntimeError("Data changed after protocol lock.")
        return protocol
    if not resolve_models:
        return None
    from huggingface_hub import HfApi
    revisions = {name: HfApi().model_info(mid).sha for name, mid in MODELS.items()}
    protocol = {"version": 1, "source_sha256": source_hash(), "base_repo_commit": BRANCH_BASE,
                "data": data, "models": MODELS, "model_revisions": revisions,
                "shots": [8, 32], "final_seeds": [11, 22, 33], "tuning_seed": 0,
                "learning_rates": list(C.LEARNING_RATES), "ce_head_lr": 1e-3,
                "setfit_updates": C.MAX_UPDATES,
                "ce_updates": {"8": 300, "32": 2000},
                "schedule": "fresh training; 10% warmup + linear decay over the stated cap",
                "ce_interpretation": "2000-step CE stretches the schedule; it is a budget-and-schedule check",
                "setfit_grid": "0,10,...,100 plus original 50/100 grid through original cap",
                "base_lr_selection": "seed 0 validation, two candidate rates, earliest checkpoint on ties",
                "test_policy": "separate evaluation of validation-selected models; follow-ups are result-driven"}
    write_json(path, protocol)
    return protocol


def make_job(group, model, method, k, seed, lr=None, updates=None, dense=True):
    updates = (0 if method == "frozen" else
               ((300 if k == 8 else 2000) if method == "ce" else C.MAX_UPDATES[k])) if updates is None else updates
    name = f"{group}_{model}_{method}_k{k}_s{seed}"
    if lr is not None:
        name += f"_lr{lr:g}"
    name += f"_u{updates}"
    return dict(id=name, group=group, model=model, method=method, k=k, seed=seed,
                lr=lr, head_lr=1e-3 if method == "ce" else None, updates=updates,
                eval_steps=eval_steps(method, k, updates, dense=dense))


def plan(stage, root, output, shots=(8, 32), seeds=(11, 22, 33)):
    jobs = []
    if stage == "smoke":
        return [make_job("smoke", "sentence", m, 8, 0,
                         None if m == "frozen" else 1e-5,
                         updates=0 if m == "frozen" else 10) for m in ("frozen", "setfit", "ce")]
    if stage in ("early", "ce"):
        selection = read_json(Path(root) / "results" / "selected_hparams.json")
        for k in shots:
            for seed in seeds:
                if stage == "early":
                    jobs += [make_job("early", "sentence", "frozen", k, seed),
                             make_job("early", "sentence", "setfit", k, seed,
                                      selection[C.SETFIT][str(k)]["lr"])]
                elif k == 32:
                    jobs += [make_job("ce_budget", "sentence", "ce", k, seed,
                                      selection[C.CE][str(k)]["lr"], updates=n)
                             for n in (1000, 2000)]
        return jobs
    if stage == "base-tune":
        return [make_job("base_tune", "base", m, k, 0, lr)
                for k in shots for m in ("setfit", "ce") for lr in C.LEARNING_RATES]
    if stage == "base-final":
        selected = read_json(Path(output) / "base_selection.json")
        for k in shots:
            for seed in seeds:
                for m in ("frozen", "setfit", "ce"):
                    lr = None if m == "frozen" else selected["rates"][m][str(k)]
                    jobs.append(make_job("base_final", "base", m, k, seed, lr))
        return jobs
    raise ValueError(stage)


def factory_for(job, protocol, device, amp, encode_batch=256):
    """Load a pinned snapshot, preserving the original SentenceEncoder wrapper."""
    from huggingface_hub import snapshot_download
    name = job["model"]
    path = snapshot_download(protocol["models"][name], revision=protocol["model_revisions"][name],
                             allow_patterns=["config.json", "model.safetensors", "pytorch_model.bin",
                                             "tokenizer*", "vocab.txt", "special_tokens_map.json"])
    def factory():
        enc = SentenceEncoder(model_id=path, device=device, use_amp=amp)
        original_encode = enc.encode
        def encode(texts, batch_size=encode_batch):
            return original_encode(texts, batch_size=batch_size)
        enc.encode = encode
        return enc
    return factory


def execute(job, root, output, protocol, device, amp, encode_batch=256, factory_override=None):
    out = Path(output)
    record = out / "runs" / (job["id"] + ".json")
    if record.exists():
        old = read_json(record)
        if old["job"] != job or old["protocol_sha256"] != digest(protocol):
            raise RuntimeError("Completed run configuration changed")
        log(f"SKIP completed {job['id']}")
        return old
    tr, va = load_train(root, job["k"], job["seed"]), load_split(root, "val")
    labels = load_labels(root)
    factory = factory_override or factory_for(job, protocol, device, amp, encode_batch)
    result, pred = train(job, tr, va, labels, factory, device, amp, out / "checkpoints" / job["id"])
    result.update(protocol_sha256=digest(protocol), env=env_info(device),
                  model_id=protocol["models"][job["model"]],
                  model_revision=protocol["model_revisions"][job["model"]],
                  encode_batch_size=encode_batch, amp_fp16=bool(amp))
    pred_dir = out / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred.to_csv(pred_dir / f"{job['id']}_val.csv", index=False)
    write_json(record, result)
    return result


def select_base(output, protocol):
    out = Path(output)
    path = out / "base_selection.json"
    selected = {"protocol_sha256": digest(protocol), "rates": {}, "validation_candidates": {}}
    for method in ("setfit", "ce"):
        selected["rates"][method] = {}
        for k in (8, 32):
            candidates = []
            for lr in C.LEARNING_RATES:
                job = make_job("base_tune", "base", method, k, 0, lr)
                r = read_json(out / "runs" / (job["id"] + ".json"))
                if r["protocol_sha256"] != digest(protocol):
                    raise RuntimeError("Tuning protocol mismatch")
                candidates.append([r["best_val_macro_f1"], lr])
            selected["rates"][method][str(k)] = sorted(candidates, key=lambda x: (-x[0], x[1]))[0][1]
            selected["validation_candidates"][f"{method}_k{k}"] = candidates
    if path.exists() and read_json(path) != selected:
        raise RuntimeError("Base learning-rate selection is already locked")
    write_json(path, selected)
    return selected


def lock_test(output, protocol):
    """Freeze the complete planned comparison before any new test labels are scored."""
    out = Path(output)
    wanted = []
    for path in sorted((out / "runs").glob("*.json")):
        r = read_json(path)
        if r["job"]["group"] in ("early", "ce_budget", "base_final"):
            if r["protocol_sha256"] != digest(protocol):
                raise RuntimeError("Protocol mismatch")
            wanted.append({"id": r["job"]["id"], "run_sha256": sha256_file(path),
                           "model_sha256": sha256_file(out / "checkpoints" / r["job"]["id"] / "best.pt"),
                           "classifier_sha256": sha256_file(out / "checkpoints" / r["job"]["id"] / "classifier.joblib")
                           if r["job"]["method"] != "ce" else None})
    if not wanted:
        raise RuntimeError("No final-seed models to lock")
    lock = {"protocol_sha256": digest(protocol), "models": wanted,
            "note": "All listed models and checkpoints were chosen with validation only."}
    path = out / "test_lock.json"
    if path.exists() and read_json(path) != lock:
        raise RuntimeError("Test model list already locked. Do not add test-driven variants.")
    write_json(path, lock)
    return lock


def test_locked(root, output, protocol, device, amp, encode_batch=256):
    out = Path(output)
    lock = read_json(out / "test_lock.json")
    if lock["protocol_sha256"] != digest(protocol):
        raise RuntimeError("Test lock protocol mismatch")
    test = load_split(root, "test")
    labels = load_labels(root)
    for entry in lock["models"]:
        rid = entry["id"]
        result_path = out / "test" / (rid + ".json")
        if result_path.exists():
            log(f"SKIP tested {rid}")
            continue
        record_path = out / "runs" / (rid + ".json")
        artifact = out / "checkpoints" / rid
        if sha256_file(record_path) != entry["run_sha256"] or sha256_file(artifact / "best.pt") != entry["model_sha256"]:
            raise RuntimeError("Selected model changed after lock")
        if entry["classifier_sha256"] is not None and sha256_file(artifact / "classifier.joblib") != entry["classifier_sha256"]:
            raise RuntimeError("Selected LR changed after lock")
        r = read_json(record_path)
        if r.get("amp_fp16") != bool(amp) or r.get("encode_batch_size") != encode_batch:
            raise RuntimeError("Test inference precision/batch must match the selected run")
        job = r["job"]
        scores, preds = evaluate_saved(job, test, labels, factory_for(job, protocol, device, amp, encode_batch),
                                        device, artifact)
        preds.to_csv(out / "preds" / f"{rid}_test.csv", index=False)
        write_json(result_path, {"id": rid, "protocol_sha256": digest(protocol),
                                 "test_env": env_info(device), **scores})
        log(f"TEST {rid}: F1 {scores['macro_f1']:.5f}")
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--output", type=Path)
    p.add_argument("--stage", required=True, choices=["audit", "plan", "smoke", "early", "ce",
        "base-tune", "base-select", "base-final", "report", "lock-test", "test"])
    p.add_argument("--shots", nargs="+", type=int, choices=[8, 32], default=[8, 32])
    p.add_argument("--seeds", nargs="+", type=int, choices=[11, 22, 33], default=[11, 22, 33])
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--encode-batch-size", type=int, default=256)
    p.add_argument("--smoke-model", choices=["sentence", "base"], default="sentence")
    args = p.parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Check nvidia-smi and PyTorch installation.")
    amp = device.type == "cuda" and not args.no_amp
    root = args.root.resolve()
    out = (args.output or root / "results" / "final_followup").resolve()
    if args.stage == "audit":
        audit = audit_data(root)
        write_json(out / "data_audit.json", audit)
        print(json.dumps(audit, indent=2))
        return 0
    if args.stage == "report":
        from .followup_report import report
        report(root, out)
        return 0
    if args.stage == "plan":
        for stage in ("early", "ce", "base-tune"):
            jobs = plan(stage, root, out, args.shots, args.seeds)
            print(stage, len(jobs), "runs", sum(j["updates"] for j in jobs), "updates")
            for j in jobs:
                print(" ", j["id"], "validation steps:", j["eval_steps"])
        print("base-final: 18 runs after seed-0 validation selection; all formal training: 44 runs")
        return 0
    protocol = ensure_protocol(root, out)
    if args.stage == "base-select":
        print(json.dumps(select_base(out, protocol), indent=2))
        return 0
    if args.stage == "lock-test":
        # Require the full predeclared grid, so restricted --seeds work cannot silently
        # become a selectively tested subset of favorable runs.
        required = sum([plan(s, root, out) for s in ("early", "ce", "base-final")], [])
        missing = [j["id"] for j in required if not (out / "runs" / (j["id"] + ".json")).exists()]
        if missing:
            raise RuntimeError(f"Complete all 36 final-seed runs before test lock; missing {missing}")
        print(json.dumps(lock_test(out, protocol), indent=2))
        return 0
    if args.stage == "test":
        test_locked(root, out, protocol, device, amp, args.encode_batch_size)
        return 0
    jobs = plan(args.stage, root, out, args.shots, args.seeds)
    if args.stage == "smoke" and args.smoke_model == "base":
        jobs = [make_job("smoke", "base", j["method"], 8, 0, j["lr"], updates=j["updates"])
                for j in jobs]
    info = env_info(device)
    info.update(amp_fp16=bool(amp), encode_batch_size=args.encode_batch_size, threads=args.threads)
    env_path = out / "environment.json"
    if env_path.exists():
        previous = read_json(env_path)
        for field in ("device", "gpu", "torch", "transformers", "sklearn", "numpy", "pandas",
                      "amp_fp16", "encode_batch_size", "threads"):
            if previous.get(field) != info.get(field):
                raise RuntimeError(f"Runtime changed ({field}). Use a separate output directory, or restore the same runtime.")
    else:
        write_json(env_path, info)
    freeze = subprocess.run([os.sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (out / "pip_freeze.txt").write_text(freeze)
    for i, job in enumerate(jobs, 1):
        log(f"[{i}/{len(jobs)}] {job['id']} on {device}")
        execute(job, root, out, protocol, device, amp, args.encode_batch_size)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
