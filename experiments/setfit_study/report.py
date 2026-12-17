"""Aggregate finished runs: results log, summaries, LaTeX table, curves, confusable pairs,
per-class scores and the error-analysis sample."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .utils import log, read_json, write_json

# Column order of COMS4705_Milestone_Draft/results_log_template.csv, then extras.
TEMPLATE_COLUMNS = [
    "method", "shots_per_intent", "sample_and_optimizer_seed", "test_macro_f1", "test_accuracy",
    "training_wall_sec_total", "pair_build_sec", "encoder_update_sec",
    "checkpoint_train_embedding_sec", "checkpoint_lr_fit_sec", "checkpoint_validation_sec",
    "final_lr_fit_sec", "test_inference_sec_separate", "peak_gpu_memory_mb",
    "lr_checkpoint_fits_expected_max", "lr_checkpoint_fits_observed", "notes",
]
EXTRA_COLUMNS = [
    "encoder", "phase", "run_id", "learning_rate", "head_lr", "max_updates", "n_checkpoints",
    "best_step", "best_val_macro_f1", "val_macro_f1", "val_accuracy", "final_train_embedding_sec",
    "train_sec_no_selection", "val_within_cos", "val_between_cos", "val_cos_gap", "gpu", "amp_fp16",
    "truncation_train", "truncation_val", "truncation_test", "code_fingerprint", "created_utc",
]
METHOD_ORDER = {m: i for i, m in enumerate(C.METHODS)}
ENCODER_ORDER = {e: i for i, e in enumerate(C.ENCODERS)}
ENCODER_LABEL = {"st": "all-MiniLM-L6-v2", "base": "MiniLM-L6 base"}

# Figure styling (dataviz reference palette, light mode; one hue per method, fixed order).
SERIES = {C.SETFIT: "#2a78d6", C.CE: "#eb6834", C.SETFIT_HN: "#1a9e77"}
TEXT_PRIMARY, TEXT_SECONDARY, GRID, BASELINE = "#0b0b0b", "#52514e", "#e4e3df", "#52514e"


# ----------------------------------------------------------------------------- loading
def results_dir(root) -> Path:
    return Path(root) / C.RESULTS_DIRNAME


def load_runs(res_dir, phases=("tuning", "final")) -> list:
    runs = [read_json(p) for p in sorted((Path(res_dir) / "runs").glob("*.json"))]
    return [r for r in runs if r.get("phase") in phases]


def _sum(*vals):
    vals = [v for v in vals if v is not None]
    return float(sum(vals)) if vals else None


def runs_frame(runs: list) -> pd.DataFrame:
    rows = []
    for r in runs:
        t = r.get("timing", {})
        notes = []
        if r.get("phase") == "tuning":
            notes.append("tuning run: validation only")
        fc = r.get("final_classifier") or {}
        if fc and not fc.get("lr_converged", True):
            notes.append("final LR hit max_iter")
        if r.get("head_lr") is not None:
            notes.append(f"CE head lr {r['head_lr']:g}")
        tr = r.get("truncation_rate") or {}
        geo = r.get("val_geometry") or {}
        rows.append({
            "method": r["method"], "shots_per_intent": r["shots_per_intent"],
            "sample_and_optimizer_seed": r["sample_and_optimizer_seed"],
            "test_macro_f1": r.get("test_macro_f1"), "test_accuracy": r.get("test_accuracy"),
            **{k: t.get(k) for k in ("training_wall_sec_total", "pair_build_sec", "encoder_update_sec",
                                     "checkpoint_train_embedding_sec", "checkpoint_lr_fit_sec",
                                     "checkpoint_validation_sec", "final_lr_fit_sec",
                                     "test_inference_sec_separate", "final_train_embedding_sec")},
            "peak_gpu_memory_mb": r.get("peak_gpu_memory_mb"),
            "lr_checkpoint_fits_expected_max": r.get("lr_checkpoint_fits_expected_max"),
            "lr_checkpoint_fits_observed": r.get("lr_checkpoint_fits_observed"),
            "notes": "; ".join(notes),
            "encoder": r.get("encoder", C.DEFAULT_ENCODER),
            "phase": r["phase"], "run_id": r["run_id"], "learning_rate": r.get("learning_rate"),
            "head_lr": r.get("head_lr"), "max_updates": r.get("max_updates") or None,
            "n_checkpoints": len(r.get("history") or []) or None,
            "best_step": r.get("best_step"),
            "best_val_macro_f1": r.get("best_val_macro_f1"), "val_macro_f1": r.get("val_macro_f1"),
            "val_accuracy": r.get("val_accuracy"),
            # one training run at the locked budget, without checkpoint selection
            "train_sec_no_selection": _sum(t.get("pair_build_sec"), t.get("encoder_update_sec"),
                                           t.get("final_train_embedding_sec"), t.get("final_lr_fit_sec")),
            "val_within_cos": geo.get("within_cos"), "val_between_cos": geo.get("between_cos"),
            "val_cos_gap": geo.get("gap"),
            "gpu": (r.get("env") or {}).get("gpu"),
            "amp_fp16": r.get("amp_fp16"), "truncation_train": tr.get("train"),
            "truncation_val": tr.get("val"), "truncation_test": tr.get("test"),
            "code_fingerprint": (r.get("env") or {}).get("code_fingerprint"),
            "created_utc": r.get("created_utc"),
        })
    df = pd.DataFrame(rows, columns=TEMPLATE_COLUMNS + EXTRA_COLUMNS)
    if len(df):
        df = df.assign(_e=df["encoder"].map(ENCODER_ORDER), _m=df["method"].map(METHOD_ORDER)).sort_values(
            ["phase", "_e", "shots_per_intent", "_m", "sample_and_optimizer_seed", "learning_rate",
             "max_updates"], na_position="first").drop(columns=["_e", "_m"])
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------- tables
def summarize_final(df: pd.DataFrame) -> pd.DataFrame:
    final = df[df["phase"] == "final"]
    if final.empty:
        return pd.DataFrame()
    g = final.groupby(["encoder", "method", "shots_per_intent"])
    out = g.agg(n_seeds=("sample_and_optimizer_seed", "nunique"),
                learning_rate=("learning_rate", "first"), max_updates=("max_updates", "first"),
                test_macro_f1_mean=("test_macro_f1", "mean"), test_macro_f1_sd=("test_macro_f1", "std"),
                test_accuracy_mean=("test_accuracy", "mean"), test_accuracy_sd=("test_accuracy", "std"),
                val_macro_f1_mean=("val_macro_f1", "mean"),
                best_step_median=("best_step", "median"),
                train_wall_sec_mean=("training_wall_sec_total", "mean"),
                train_wall_sec_sd=("training_wall_sec_total", "std"),
                train_sec_no_selection_mean=("train_sec_no_selection", "mean"),
                peak_gpu_memory_mb_mean=("peak_gpu_memory_mb", "mean"),
                val_within_cos_mean=("val_within_cos", "mean"),
                val_between_cos_mean=("val_between_cos", "mean"),
                val_cos_gap_mean=("val_cos_gap", "mean")).reset_index()
    out["_e"] = out["encoder"].map(ENCODER_ORDER)
    out["_m"] = out["method"].map(METHOD_ORDER)
    return out.sort_values(["_e", "shots_per_intent", "_m"]).drop(columns=["_e", "_m"]).reset_index(drop=True)


COMPARISONS = ((C.SETFIT, C.FROZEN), (C.SETFIT, C.CE), (C.CE, C.FROZEN),
               (C.SETFIT_HN, C.SETFIT), (C.SETFIT_HN, C.FROZEN))


def paired_differences(df: pd.DataFrame) -> pd.DataFrame:
    """Per encoder and seed (same training sample): A minus B on test macro-F1 and accuracy."""
    final = df[df["phase"] == "final"]
    rows = []
    for (enc, k, seed), g in final.groupby(["encoder", "shots_per_intent", "sample_and_optimizer_seed"]):
        by = g.set_index("method")
        for a, b in COMPARISONS:
            if a in by.index and b in by.index:
                rows.append({"encoder": enc, "shots_per_intent": k, "seed": seed, "comparison": f"{a} - {b}",
                             "d_test_macro_f1": by.at[a, "test_macro_f1"] - by.at[b, "test_macro_f1"],
                             "d_test_accuracy": by.at[a, "test_accuracy"] - by.at[b, "test_accuracy"],
                             "train_wall_ratio": by.at[a, "training_wall_sec_total"]
                             / max(by.at[b, "training_wall_sec_total"], 1e-9)})
    return pd.DataFrame(rows)


def timing_table(runs: list) -> pd.DataFrame:
    """Training time of each locked setting, re-run alone on the GPU on the seed-0 sample."""
    df = runs_frame([r for r in runs if r.get("phase") == "timing"])
    cols = ["encoder", "method", "shots_per_intent", "learning_rate", "max_updates", "n_checkpoints",
            "training_wall_sec_total", "train_sec_no_selection", "encoder_update_sec", "pair_build_sec",
            "checkpoint_train_embedding_sec", "checkpoint_lr_fit_sec", "checkpoint_validation_sec",
            "final_train_embedding_sec", "final_lr_fit_sec", "peak_gpu_memory_mb", "created_utc"]
    return df[cols].reset_index(drop=True)


def tuning_table(df: pd.DataFrame) -> pd.DataFrame:
    tun = df[df["phase"] == "tuning"]
    cols = ["encoder", "method", "shots_per_intent", "learning_rate", "head_lr", "max_updates",
            "best_step", "best_val_macro_f1", "val_accuracy", "training_wall_sec_total"]
    return tun[cols].reset_index(drop=True)


def _fmt(mean, sd, digits=1, scale=100.0):
    if mean is None or pd.isna(mean):
        return "--"
    if sd is None or pd.isna(sd):
        return f"{mean * scale:.{digits}f}"
    return f"{mean * scale:.{digits}f} $\\pm$ {sd * scale:.{digits}f}"


def latex_main_table(summary: pd.DataFrame) -> str:
    """Test macro-F1 (%) and training time (s) per encoder, method and size (mean +- SD)."""
    lines = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
             r"& & \multicolumn{2}{c}{Test macro-F1 (\%) $\uparrow$} & \multicolumn{2}{c}{Train time (s) $\downarrow$} \\",
             r"Encoder & Method & 8-shot & 32-shot & 8-shot & 32-shot \\", r"\midrule"]
    if len(summary) == 0:
        return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"
    for enc in sorted(summary["encoder"].unique(), key=lambda e: ENCODER_ORDER.get(e, 99)):
        for m in C.METHODS:
            sub = summary[(summary["encoder"] == enc) & (summary["method"] == m)]
            if sub.empty:
                continue
            f1, tt = [], []
            for k in C.SHOTS:
                row = sub[sub["shots_per_intent"] == k]
                if len(row):
                    r = row.iloc[0]
                    f1.append(_fmt(r["test_macro_f1_mean"], r["test_macro_f1_sd"]))
                    tt.append(_fmt(r["train_wall_sec_mean"], None, 1, 1.0))
                else:
                    f1.append("--")
                    tt.append("--")
            lines.append(f"{ENCODER_LABEL.get(enc, enc)} & {m} & " + " & ".join(f1 + tt) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- confusable pairs
def lock_confusable_pairs(root, n_pairs: int = 5):
    """Pre-select the 5 most confused intent pairs from seed-0 8-shot Frozen+LR *validation*
    predictions (ties alphabetical). Written once, before any comparison on test."""
    res = results_dir(root)
    out = res / "confusable_pairs.json"
    if out.exists():
        return read_json(out)
    src = res / "preds" / f"frozen_k{min(C.SHOTS)}_seed{C.TUNING_SEED}_tuning_val.csv"
    if not src.exists():
        return None
    df = pd.read_csv(src, keep_default_na=False)
    counts: dict = {}
    for t, p in zip(df["true_label"], df["pred_label"]):
        if t != p:
            key = tuple(sorted((t, p)))
            counts[key] = counts.get(key, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:n_pairs]
    obj = {"source": src.name,
           "rule": "largest C_ij + C_ji on seed-0 8-shot Frozen+LR validation; ties alphabetical",
           "pairs": [{"intent_a": a, "intent_b": b, "val_confusions": c} for (a, b), c in ranked]}
    write_json(out, obj)
    log("locked confusable pairs: " + "; ".join(f"{a} / {b} ({c})" for (a, b), c in ranked))
    return obj


def confusable_pair_rates(root) -> pd.DataFrame:
    """(C_ij + C_ji) / (n_i + n_j) on test for each locked pair and each final run."""
    res = results_dir(root)
    locked = res / "confusable_pairs.json"
    if not locked.exists():
        return pd.DataFrame()
    pairs = read_json(locked)["pairs"]
    rows = []
    for r in load_runs(res, phases=("final",)):
        path = res / "preds" / f"{r['run_id']}_test.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, keep_default_na=False)
        for p in pairs:
            a, b = p["intent_a"], p["intent_b"]
            n = int(df["true_label"].isin([a, b]).sum())
            c = int((((df["true_label"] == a) & (df["pred_label"] == b))
                     | ((df["true_label"] == b) & (df["pred_label"] == a))).sum())
            rows.append({"encoder": r.get("encoder", C.DEFAULT_ENCODER), "method": r["method"],
                         "shots_per_intent": r["shots_per_intent"],
                         "seed": r["sample_and_optimizer_seed"], "pair": f"{a} / {b}",
                         "confusions": c, "gold_in_pair": n, "rate": c / n if n else np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- per-class scores
def per_class_scores(root) -> pd.DataFrame:
    """Per-intent test F1, precision and recall for every final run (from its predictions)."""
    from sklearn.metrics import precision_recall_fscore_support

    res = results_dir(root)
    labels = read_json(Path(root) / "data" / "label_map.json")
    rows = []
    for r in load_runs(res, phases=("final",)):
        path = res / "preds" / f"{r['run_id']}_test.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, keep_default_na=False)
        p, rc, f, n = precision_recall_fscore_support(df["true_id"], df["pred_id"],
                                                      labels=np.arange(len(labels)), zero_division=0)
        for i, lab in enumerate(labels):
            rows.append({"encoder": r.get("encoder", C.DEFAULT_ENCODER), "method": r["method"],
                         "shots_per_intent": r["shots_per_intent"], "seed": r["sample_and_optimizer_seed"],
                         "intent": lab, "f1": f[i], "precision": p[i], "recall": rc[i], "support": int(n[i])})
    return pd.DataFrame(rows)


def per_class_differences(scores: pd.DataFrame, a=C.SETFIT, b=C.FROZEN) -> pd.DataFrame:
    """Per encoder, size and intent: mean of (A - B) per-class test F1 over seeds, and whether the
    sign agrees on every seed."""
    if scores.empty:
        return pd.DataFrame()
    piv = scores.pivot_table(index=["encoder", "shots_per_intent", "seed", "intent"], columns="method",
                             values="f1")
    if a not in piv.columns or b not in piv.columns:
        return pd.DataFrame()
    d = (piv[a] - piv[b]).rename("d_f1").reset_index()
    base = piv[b].rename("f1_b").reset_index()
    d = d.merge(base, on=["encoder", "shots_per_intent", "seed", "intent"])
    g = d.groupby(["encoder", "shots_per_intent", "intent"])
    out = g.agg(d_f1_mean=("d_f1", "mean"), d_f1_min=("d_f1", "min"), d_f1_max=("d_f1", "max"),
                f1_b_mean=("f1_b", "mean"), n_seeds=("seed", "nunique")).reset_index()
    out["consistent_gain"] = out["d_f1_min"] > 0
    out["consistent_loss"] = out["d_f1_max"] < 0
    out.insert(2, "comparison", f"{a} - {b}")
    return out.sort_values(["encoder", "shots_per_intent", "d_f1_mean"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- error analysis
CELLS = ("both_right", "both_wrong", "setfit_fixes", "setfit_breaks")


def draw_error_sample(root, encoder=C.DEFAULT_ENCODER, k=8, seed=11, n_per_cell=10,
                      draw_seed=C.VAL_SEED):
    """Up to n_per_cell test examples from each SetFit/Frozen+LR correctness cell of one final
    seed (proposal: seed 11, 8-shot, drawn with seed 2026). Rows are drawn uniformly without
    replacement from each cell, in cell order, from rows sorted by row_id."""
    res = results_dir(root)
    runs = {r["method"]: r for r in load_runs(res, phases=("final",))
            if r.get("encoder", C.DEFAULT_ENCODER) == encoder and r["shots_per_intent"] == k
            and r["sample_and_optimizer_seed"] == seed}
    if C.SETFIT not in runs or C.FROZEN not in runs:
        return None
    sf = pd.read_csv(res / "preds" / f"{runs[C.SETFIT]['run_id']}_test.csv", keep_default_na=False)
    fz = pd.read_csv(res / "preds" / f"{runs[C.FROZEN]['run_id']}_test.csv", keep_default_na=False)
    test = pd.read_csv(Path(root) / "data" / "test.csv", keep_default_na=False)[["row_id", "text"]]
    df = (fz.rename(columns={"pred_label": "frozen_pred", "true_label": "gold"})[["row_id", "gold", "frozen_pred"]]
          .merge(sf.rename(columns={"pred_label": "setfit_pred"})[["row_id", "setfit_pred"]], on="row_id")
          .merge(test, on="row_id").sort_values("row_id").reset_index(drop=True))
    ok_s, ok_f = df["setfit_pred"] == df["gold"], df["frozen_pred"] == df["gold"]
    masks = {"both_right": ok_s & ok_f, "both_wrong": ~ok_s & ~ok_f,
             "setfit_fixes": ok_s & ~ok_f, "setfit_breaks": ~ok_s & ok_f}
    rng = np.random.default_rng(draw_seed)
    parts, counts = [], {}
    for cell in CELLS:
        idx = np.flatnonzero(masks[cell].to_numpy())
        counts[cell] = int(len(idx))
        take = rng.choice(idx, size=min(n_per_cell, len(idx)), replace=False)
        part = df.iloc[take].copy()
        part.insert(0, "draw", np.arange(1, len(part) + 1))
        part.insert(0, "cell", cell)
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)[
        ["cell", "draw", "row_id", "text", "gold", "frozen_pred", "setfit_pred"]]
    out["category"] = ""
    stem = f"{encoder}_seed{seed}_k{k}"
    out_dir = res / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / f"{stem}_correctness_sample.csv", index=False)
    write_json(out_dir / f"{stem}_cell_counts.json",
               {"setfit_run": runs[C.SETFIT]["run_id"], "frozen_run": runs[C.FROZEN]["run_id"],
                "draw_seed": draw_seed, "n_test": int(len(df)), "cells": counts})
    return out


# ----------------------------------------------------------------------------- figures
def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY)


def plot_budget_curves(runs: list, out_dir: Path, selected: dict | None = None) -> list:
    """Seed-0 tuning runs: validation macro-F1 at every checkpoint (log x-axis), one panel per
    encoder and size. For each tuned method, the curves of every budget at the learning rate the
    selection rule picks; the locked budget is drawn solid. Frozen+LR (= update 0) is dotted."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tuning = [r for r in runs if r.get("phase") == "tuning"]
    panels = sorted({(r.get("encoder", C.DEFAULT_ENCODER), r["shots_per_intent"]) for r in tuning
                     if r["method"] != C.FROZEN},
                    key=lambda p: (ENCODER_ORDER.get(p[0], 99), p[1]))
    if not panels:
        return []
    encs = sorted({p[0] for p in panels}, key=lambda e: ENCODER_ORDER.get(e, 99))
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, axes = plt.subplots(len(encs), len(C.SHOTS), figsize=(7.0, 2.3 * len(encs)), squeeze=False,
                             constrained_layout=True)
    styles = {0: "--", 1: ":", 2: "-."}
    for (enc, k) in panels:
        ax = axes[encs.index(enc)][list(C.SHOTS).index(k)]
        sub = [r for r in tuning if r.get("encoder", C.DEFAULT_ENCODER) == enc and r["shots_per_intent"] == k]
        for r in sub:
            if r["method"] == C.FROZEN:
                ax.axhline(r["val_macro_f1"], color=BASELINE, lw=1.0, ls=(0, (1, 2)))
                ax.annotate("Frozen+LR (update 0)", xy=(1.0, r["val_macro_f1"]),
                            xycoords=("axes fraction", "data"), xytext=(-2, 3), textcoords="offset points",
                            ha="right", color=TEXT_SECONDARY, fontsize=6.5)
        for m in C.TUNED_METHODS:
            mr = [r for r in sub if r["method"] == m]
            if not mr:
                continue
            lock = ((selected or {}).get(enc, {}).get(m, {}) or {}).get(str(k))
            if lock:
                lr_sel, b_sel = lock["lr"], lock["max_updates"]
            else:
                best = max(mr, key=lambda r: (r["best_val_macro_f1"], -r["max_updates"], -r["learning_rate"]))
                lr_sel, b_sel = best["learning_rate"], best["max_updates"]
            for j, r in enumerate(sorted((r for r in mr if r["learning_rate"] == lr_sel),
                                         key=lambda r: r["max_updates"])):
                h = r.get("history") or []
                chosen = r["max_updates"] == b_sel
                ax.plot([e["step"] for e in h], [e["val_macro_f1"] for e in h],
                        color=SERIES[m], lw=1.6 if chosen else 0.9, ls="-" if chosen else styles[j % 3],
                        alpha=1.0 if chosen else 0.75, marker="o" if chosen else None, ms=2.2,
                        label=f"{m}, {r['max_updates']} updates" + (" (locked)" if chosen else ""))
        ax.set_xscale("log")
        ticks = [t for t in (10, 30, 100, 300, 1000, 3000) if t <= max(C.BUDGETS[C.CE][k])]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:,}" for t in ticks])
        ax.minorticks_off()
        ax.set_title(f"{ENCODER_LABEL.get(enc, enc)}, {k}-shot", color=TEXT_PRIMARY, loc="left")
        ax.set_xlabel("encoder updates (log scale)", color=TEXT_SECONDARY)
        ax.set_ylabel("validation macro-F1", color=TEXT_SECONDARY)
        _style(ax)
        ax.legend(frameon=False, loc="best", fontsize=6, labelcolor=TEXT_SECONDARY)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "budget_curves.pdf", out_dir / "budget_curves.png"]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=200)
    plt.close(fig)
    return paths


# ----------------------------------------------------------------------------- entry points
def print_tuning_table(root) -> pd.DataFrame:
    df = runs_frame(load_runs(results_dir(root), phases=("tuning",)))
    tab = tuning_table(df)
    if len(tab):
        with pd.option_context("display.width", 160, "display.max_columns", 20, "display.max_rows", 200):
            print(tab.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    return tab


def collect(root) -> dict:
    res = results_dir(root)
    runs = load_runs(res)
    if not runs:
        log("no finished runs yet")
        return {}
    df = runs_frame(runs)
    df.to_csv(res / "results_log.csv", index=False)
    summary = summarize_final(df)
    paired = paired_differences(df)
    tuning = tuning_table(df)
    pairs = confusable_pair_rates(root)
    summary.to_csv(res / "summary.csv", index=False)
    paired.to_csv(res / "paired_differences.csv", index=False)
    tuning.to_csv(res / "tuning_summary.csv", index=False)
    timing = timing_table(load_runs(res, phases=("timing",)))
    if len(timing):
        timing.to_csv(res / "timing_summary.csv", index=False)
    if len(pairs):
        pairs.to_csv(res / "confusable_pairs_test.csv", index=False)
    scores = per_class_scores(root)
    diffs = pd.DataFrame()
    if len(scores):
        scores.to_csv(res / "per_class_test_scores.csv", index=False)
        diffs = pd.concat([per_class_differences(scores, a, b)
                           for a, b in ((C.SETFIT, C.FROZEN), (C.SETFIT_HN, C.SETFIT), (C.CE, C.FROZEN))],
                          ignore_index=True)
        diffs.to_csv(res / "per_class_differences.csv", index=False)
    for enc in sorted({r.get("encoder", C.DEFAULT_ENCODER) for r in runs}):
        draw_error_sample(root, encoder=enc)
    (res / "table_main.tex").write_text(latex_main_table(summary))
    sel_path = res / "selected_hparams.json"
    figs = plot_budget_curves(runs, res / "figures", read_json(sel_path) if sel_path.exists() else None)

    fmt = {"float_format": lambda x: f"{x:.4f}"}
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_rows", 300):
        if len(tuning):
            print("\nTuning (seed 0, validation only):\n" + tuning.to_string(index=False, **fmt))
        if len(summary):
            cols = ["encoder", "method", "shots_per_intent", "n_seeds", "learning_rate", "max_updates",
                    "test_macro_f1_mean", "test_macro_f1_sd", "test_accuracy_mean", "train_wall_sec_mean",
                    "train_sec_no_selection_mean", "val_cos_gap_mean"]
            print("\nFinal runs (test; mean and sample SD over seeds):\n" + summary[cols].to_string(index=False, **fmt))
        if len(paired):
            agg = paired.groupby(["encoder", "shots_per_intent", "comparison"])["d_test_macro_f1"].agg(
                ["mean", "min", "max", "count"])
            print("\nPaired test macro-F1 differences:\n" + agg.to_string(**fmt))
    log(f"wrote {res/'results_log.csv'}, summary.csv, paired_differences.csv, table_main.tex, "
        "per-class and error-analysis files" + (f", {figs[0].name}" if figs else ""))
    return {"runs": df, "summary": summary, "paired": paired, "tuning": tuning, "pairs": pairs,
            "per_class": scores, "per_class_diff": diffs}
