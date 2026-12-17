"""Recompute follow-up tables/figures and existing full-test error transitions."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import read_json


def align_predictions(left, right):
    required = {"row_id", "true_id", "pred_id"}
    if not required <= set(left) or not required <= set(right):
        raise ValueError("Prediction file missing identifiers/labels")
    if left.row_id.duplicated().any() or right.row_id.duplicated().any():
        raise ValueError("Prediction row IDs must be unique")
    if set(left.row_id) != set(right.row_id):
        raise ValueError("Methods have different test row IDs")
    p = left.merge(right, on="row_id", suffixes=("_frozen", "_setfit"), validate="one_to_one")
    if not (p.true_id_frozen == p.true_id_setfit).all():
        raise ValueError("Gold labels disagree after row-ID alignment")
    return p


def existing_errors(root, out):
    """Uses old predictions only; does not train or retune a model."""
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    originals = [read_json(p) for p in (root / "results" / "runs").glob("*.json")]
    counts, per_class, examples = [], [], []
    texts = pd.read_csv(root / "data" / "test.csv", keep_default_na=False)
    for k in (8, 32):
        for seed in (11, 22, 33):
            records = {r["method"]: r for r in originals
                       if r["phase"] == "final" and r["shots_per_intent"] == k
                       and r["sample_and_optimizer_seed"] == seed}
            if not {"Frozen+LR", "SetFit"} <= set(records):
                continue
            def load(method):
                return pd.read_csv(root / "results" / "preds" / (records[method]["run_id"] + "_test.csv"))
            p = align_predictions(load("Frozen+LR"), load("SetFit"))
            f = p.pred_id_frozen == p.true_id_frozen
            s = p.pred_id_setfit == p.true_id_setfit
            p["correctness_group"] = np.select([f & s, ~f & s, f & ~s],
                                                ["both_correct", "fixed", "introduced"], default="both_wrong")
            counts.append(dict(k=k, seed=seed, n=len(p), both_correct=int((f&s).sum()),
                               fixed=int((~f&s).sum()), introduced=int((f&~s).sum()),
                               both_wrong=int((~f&~s).sum()), net_correct=int(s.sum()-f.sum())))
            for cls, q in p.groupby("true_id_frozen"):
                rf = float((q.pred_id_frozen == cls).mean())
                rs = float((q.pred_id_setfit == cls).mean())
                per_class.append(dict(k=k, seed=seed, label_id=cls,
                    label=q.true_label_frozen.iloc[0], n=len(q), frozen_recall=rf,
                    setfit_recall=rs, delta_recall_pp=100*(rs-rf)))
            if k == 8 and seed == 11:
                joined = p.merge(texts[["row_id", "text"]], on="row_id", validate="one_to_one")
                # Retain the team's existing selection when available; otherwise
                # recreate a deterministic balanced diagnostic sample.
                source = root / "results" / "error_analysis" / "seed11_k8_correctness_sample.csv"
                if source.exists():
                    ids = pd.read_csv(source).row_id
                    sample = joined.set_index("row_id").loc[ids].reset_index()
                else:
                    sample = pd.concat([g.sample(min(10, len(g)), random_state=2026)
                                        for _, g in joined.groupby("correctness_group")])
                sample["human_error_type"] = ""
                sample["human_comment"] = ""
                sample["reviewer"] = ""
                sample["review_status"] = "not_reviewed"
                examples.append(sample)
    pd.DataFrame(counts).to_csv(out / "existing_correctness_transitions.csv", index=False)
    per = pd.DataFrame(per_class)
    per.to_csv(out / "existing_per_class_recall.csv", index=False)
    if len(per):
        stability = per.groupby(["k", "label_id", "label"]).delta_recall_pp.agg(["min", "max", "mean"]).reset_index()
        stability["mixed_signs_across_seeds"] = (stability["min"] < 0) & (stability["max"] > 0)
        stability.to_csv(out / "existing_class_stability.csv", index=False)
    if examples:
        # Never overwrite an already human-annotated file.
        review = out / "human_review_40.csv"
        if not review.exists():
            pd.concat(examples).to_csv(review, index=False)
    return counts


def report(root, output):
    out = Path(output)
    tables = out / "analysis"
    tables.mkdir(parents=True, exist_ok=True)
    rows, curves = [], []
    for path in sorted((out / "runs").glob("*.json")):
        r = read_json(path)
        j = r["job"]
        tpath = out / "test" / (j["id"] + ".json")
        test = read_json(tpath) if tpath.exists() else {}
        rows.append(dict(run_id=j["id"], group=j["group"], model=j["model"], method=j["method"],
                         k=j["k"], seed=j["seed"], updates=j["updates"], lr=j["lr"],
                         best_step=r["best_step"], val_macro_f1=r["best_val_macro_f1"],
                         test_macro_f1=test.get("macro_f1"), test_accuracy=test.get("accuracy"),
                         training_sec=r["timing"]["training_wall_sec"],
                         peak_gpu_memory_mib=r["peak_gpu_memory_mib"],
                         model_revision=r["model_revision"], device=r["env"]["device"],
                         gpu=r["env"].get("gpu"), code_fingerprint=r["env"]["code_fingerprint"]))
        curves.extend([{**{k: j[k] for k in ("id", "group", "model", "method", "k", "seed", "updates")},
                        **h} for h in r["history"]])
    frame = pd.DataFrame(rows)
    frame.to_csv(tables / "runs.csv", index=False)
    pd.DataFrame(curves).to_csv(tables / "validation_curves.csv", index=False)
    if len(frame):
        keys = ["group", "model", "method", "k", "updates", "lr"]
        frame.groupby(keys, dropna=False).agg(
            n=("seed", "size"), val_f1_mean=("val_macro_f1", "mean"),
            val_f1_sd=("val_macro_f1", "std"), test_f1_mean=("test_macro_f1", "mean"),
            test_f1_sd=("test_macro_f1", "std"), training_sec_mean=("training_sec", "mean")
        ).reset_index().to_csv(tables / "summary.csv", index=False)
        paired = []
        for group in ("early", "base_final"):
            subset = frame[frame.group == group]
            for (k, seed), g in subset.groupby(["k", "seed"]):
                by = g.set_index("method")
                if {"frozen", "setfit"} <= set(by.index):
                    f, s = by.loc["frozen"], by.loc["setfit"]
                    paired.append(dict(group=group, k=k, seed=seed,
                        val_delta_f1_pp=100*(s.val_macro_f1-f.val_macro_f1),
                        test_delta_f1_pp=(100*(s.test_macro_f1-f.test_macro_f1)
                            if pd.notna(s.test_macro_f1) and pd.notna(f.test_macro_f1) else np.nan),
                        training_time_ratio=s.training_sec/f.training_sec))
        pd.DataFrame(paired, columns=["group", "k", "seed", "val_delta_f1_pp",
            "test_delta_f1_pp", "training_time_ratio"]).to_csv(tables / "paired_setfit_minus_frozen.csv", index=False)
        plots = out / "figures"
        plots.mkdir(exist_ok=True)
        for name, subset in (("early", [r for r in curves if r["group"] == "early" and r["method"] == "setfit"]),
                             ("ce_budget", [r for r in curves if r["group"] == "ce_budget"])):
            if not subset:
                continue
            fig, ax = plt.subplots(figsize=(7, 4))
            cf = pd.DataFrame(subset)
            for rid, g in cf.groupby("id"):
                g = g.sort_values("step")
                ax.plot(g.step, 100*g.val_macro_f1, marker=".", label=rid.replace(name+"_sentence_", ""))
            ax.set(xlabel="Optimizer updates", ylabel="Validation macro-F1 (%)", title=name.replace("_", " "))
            ax.legend(fontsize=7)
            fig.tight_layout()
            for extension in ("png", "pdf"):
                fig.savefig(plots / f"{name}.{extension}", dpi=170)
            plt.close(fig)
        # Initial-encoder comparison: same pooling/data; use CE-2000 for sentence
        # k32, matching the new base-encoder schedule. Older CE8 is context only.
        formal = frame[frame.group.isin(["early", "base_final", "ce_budget"])]
        formal = formal[~((formal.group == "ce_budget") & (formal.updates == 1000))]
        for metric, label in (("val_macro_f1", "Validation"), ("test_macro_f1", "Test")):
            available = formal.dropna(subset=[metric])
            if available.empty:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
            for ax, k in zip(axes, (8, 32)):
                methods = ("frozen", "setfit", "ce")
                for offset, (name, color) in enumerate((("sentence", "#386cb0"), ("base", "#fdb462"))):
                    g = available[(available.k == k) & (available.model == name)]
                    means, sds = [], []
                    for method in methods:
                        values = g.loc[g.method == method, metric]
                        means.append(100*values.mean() if len(values) else np.nan)
                        sds.append(100*values.std(ddof=1) if len(values) > 1 else 0)
                    ax.bar(np.arange(3)+(offset-.5)*.35, means, .35, yerr=sds,
                           label=name, color=color, capsize=3)
                ax.set_xticks(range(3), methods)
                ax.set_title(f"{k}-shot")
                ax.set_ylabel(f"{label} macro-F1 (%)")
                ax.legend(fontsize=8)
            fig.suptitle(f"Initial encoder comparison ({label.lower()}; check run counts)")
            fig.tight_layout()
            for extension in ("png", "pdf"):
                fig.savefig(plots / f"encoder_{label.lower()}.{extension}", dpi=170)
            plt.close(fig)
    existing_errors(root, tables)
    (tables / "READ_ME.txt").write_text(
        "runs.csv: one row per completed new training run. test columns stay empty until the test stage.\n"
        "summary.csv: means and sample SD across available seeds; check n before reporting.\n"
        "paired_setfit_minus_frozen.csv: same seed/size/initial model, differences in percentage points.\n"
        "existing_*: recomputed OLD milestone predictions; not new training results.\n"
        "human_review_40.csv: blank human annotations, not completed human judgments.\n"
        "Do not compare CPU and GPU wall times as method effects. CE-2000 also stretches the LR schedule.\n"
        "Early-grid cost includes more validation/LR fits; it is not the original coarse-grid cost.\n")
    print(f"Analysis written to {tables}")
    return frame
