"""Figures, tables and numbers for the final report, built only from results_final/.

    python make_report_assets.py --results ../results_final --out ../final_report

Writes figures/budget_curves.pdf, figures/analysis.pdf, tables/*.tex and numbers.json under
--out. Reads run records and prediction files; trains nothing. Kept outside setfit_study/ so
the package that produced the runs (and its code fingerprint) stays unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from setfit_study import config as C  # noqa: E402
from setfit_study import report as R  # noqa: E402

ENC_NAME = {"st": "ST encoder (all-MiniLM-L6-v2)", "base": "Base encoder (MiniLM-L6)"}
ENC_SHORT = {"st": "ST", "base": "Base"}
COLOR = {C.SETFIT: "#2a78d6", C.CE: "#eb6834", C.SETFIT_HN: "#1a9e77", C.FROZEN: "#52514e"}
TEXT, TEXT2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2)


def load(res: Path):
    runs = R.load_runs(res)
    df = R.runs_frame(runs)
    sel = json.loads((res / "selected_hparams.json").read_text())
    return runs, df, sel


# ----------------------------------------------------------------------------- figure 1
def budget_curves(runs, sel, out: Path):
    """Validation macro-F1 at every checkpoint of the seed-0 tuning runs, at each method's locked
    learning rate: the locked budget solid, the other budgets dashed. The y-axis is zoomed to the
    region around Frozen+LR, so CE's climb from a random head (macro-F1 near 0) is cut off."""
    tuning = [r for r in runs if r["phase"] == "tuning"]
    encs = [e for e in C.ENCODERS if any(r.get("encoder") == e for r in tuning)]
    umax = max([r["max_updates"] for r in tuning] + [100])
    fig, axes = plt.subplots(len(encs), 2, figsize=(7.0, 2.05 * len(encs) + 0.3), squeeze=False)
    for i, enc in enumerate(encs):
        for j, k in enumerate(C.SHOTS):
            ax = axes[i][j]
            sub = [r for r in tuning if r.get("encoder") == enc and r["shots_per_intent"] == k]
            frozen = [r for r in sub if r["method"] == C.FROZEN]
            ys = []
            for m in C.TUNED_METHODS:
                lock = sel.get(enc, {}).get(m, {}).get(str(k))
                if not lock:
                    continue
                for r in sorted((r for r in sub if r["method"] == m and r["learning_rate"] == lock["lr"]),
                                key=lambda r: r["max_updates"]):
                    x = np.array([e["step"] for e in r["history"]])
                    y = 100 * np.array([e["val_macro_f1"] for e in r["history"]])
                    chosen = r["max_updates"] == lock["max_updates"]
                    z = (5 if chosen else 4) if m == C.SETFIT else (3 if chosen else 2)   # SetFit drawn over CE
                    ax.plot(x, y, color=COLOR[m], lw=1.6 if chosen else 0.75,
                            ls="-" if chosen else (0, (3, 1.5)), alpha=1 if chosen else 0.8,
                            marker="o" if chosen else None, ms=1.8, zorder=z)
                    ys.append(y.max())
                    if chosen:
                        b = int(np.argmax(y))
                        ax.scatter([x[b]], [y[b]], s=28, facecolor="white", edgecolor=COLOR[m], lw=1.2, zorder=6)
                        first = b == 0                   # a label at the left edge must not hang off the axes
                        ax.annotate(f"$U$={r['max_updates']:,}", xy=(x[b], y[b]), xytext=(-2 if first else 0, 5),
                                    textcoords="offset points", fontsize=6.3, color=COLOR[m],
                                    ha="left" if first else "center", va="bottom", zorder=7)
            if frozen:
                f = 100 * frozen[0]["val_macro_f1"]
                ax.axhline(f, color=COLOR[C.FROZEN], lw=1.0, ls=(0, (1, 1.5)))
                ys.append(f)
                lo = f - (14 if enc == "base" else 6)
                ax.set_ylim(lo, max(ys) + max(1.5, 0.14 * (max(ys) - lo)))   # room for the labels
            ax.set_xscale("log")
            ticks = [t for t in (10, 30, 100, 300, 1000, 3000, 10000, 30000) if t <= umax * 1.05]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t:,}" if t < 10000 else f"{t // 1000}k" for t in ticks])
            ax.minorticks_off()
            ax.set_xlim(8, umax * 2.4)
            ax.set_title(f"{ENC_NAME[enc]}, {k}-shot", loc="left", color=TEXT)
            if i == len(encs) - 1:
                ax.set_xlabel("encoder updates (log scale)", color=TEXT2)
            if j == 0:
                ax.set_ylabel("val. macro-F1 (%)", color=TEXT2)
            style(ax)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLOR[C.SETFIT], lw=1.6, marker="o", ms=2.5, label="SetFit, locked $U$"),
               Line2D([], [], color=COLOR[C.SETFIT], lw=0.75, ls=(0, (3, 1.5)), label="SetFit, other $U$"),
               Line2D([], [], color=COLOR[C.CE], lw=1.6, marker="o", ms=2.5, label="CE, locked $U$"),
               Line2D([], [], color=COLOR[C.CE], lw=0.75, ls=(0, (3, 1.5)), label="CE, other $U$"),
               Line2D([], [], color=COLOR[C.FROZEN], lw=1.0, ls=(0, (1, 1.5)), label="Frozen+LR (= update 0)"),
               Line2D([], [], ls="", marker="o", ms=4.5, markerfacecolor="white", markeredgecolor=TEXT2,
                      label="selected checkpoint")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, labelcolor=TEXT2, fontsize=6.6,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=0.9, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.045, 1, 1), h_pad=0.5, w_pad=0.8)
    fig.savefig(out / "budget_curves.pdf")
    fig.savefig(out / "budget_curves.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- figure 2
def analysis_figure(df, per_class_diff, out: Path):
    """(a) Validation geometry of each locked encoder at 8 shots: mean cosine between texts of
       different intents (x) and of the same intent (y), arrows from Frozen+LR.
       (b) Per-intent change in test F1 relative to Frozen+LR on the ST encoder (mean of 3 seeds)."""
    from matplotlib.lines import Line2D
    final = df[df["phase"] == "final"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw={"width_ratios": [1, 1.45]})
    markers = {"st": "o", "base": "s"}
    for enc in C.ENCODERS:
        g = final[(final["encoder"] == enc) & (final["shots_per_intent"] == 8)]
        pts = {m: (g[g["method"] == m]["val_between_cos"].mean(), g[g["method"] == m]["val_within_cos"].mean())
               for m in C.METHODS if (g["method"] == m).any()}
        if C.FROZEN not in pts:
            continue
        for m in (C.CE, C.SETFIT, C.SETFIT_HN):
            if m in pts:
                a.annotate("", xy=pts[m], xytext=pts[C.FROZEN],
                           arrowprops=dict(arrowstyle="->", color=COLOR[m], lw=1.0, alpha=0.85,
                                           shrinkA=3, shrinkB=3))
        for m, (x, y) in pts.items():
            a.scatter([x], [y], s=26, marker=markers[enc], color=COLOR[m], edgecolor="white", linewidth=0.5, zorder=3)
        fx, fy = pts[C.FROZEN]
        a.annotate(f"{ENC_SHORT[enc]} encoder", xy=(fx, fy), xytext=(-5, 5) if enc == "base" else (4, -10),
                   textcoords="offset points", fontsize=6.5, color=TEXT2, ha="right" if enc == "base" else "left")
    a.plot([0, 1], [0, 1], color=GRID, lw=0.8, zorder=0)
    a.set_xlim(-0.02, 1.0)
    a.set_ylim(0.3, 1.0)
    a.set_xlabel("mean cosine, different intents", color=TEXT2)
    a.set_ylabel("mean cosine, same intent", color=TEXT2)
    a.set_title("(a) Validation geometry, 8-shot", loc="left", color=TEXT)
    style(a)
    a.legend(handles=[Line2D([], [], marker="o", ls="", color=COLOR[m], label=m, ms=4) for m in C.METHODS],
             frameon=False, loc="lower right", fontsize=6.2, labelcolor=TEXT2, handletextpad=0.1)

    groups = [(k, m) for k in C.SHOTS for m in (C.SETFIT, C.SETFIT_HN, C.CE)]
    rng = np.random.default_rng(0)
    for i, (k, m) in enumerate(groups):
        g = per_class_diff[(per_class_diff["comparison"] == f"{m} - {C.FROZEN}") & (per_class_diff["encoder"] == "st")
                           & (per_class_diff["shots_per_intent"] == k)]
        if g.empty:
            continue
        x = i + rng.uniform(-0.22, 0.22, len(g))
        col = np.where(g["consistent_gain"], COLOR[C.SETFIT], np.where(g["consistent_loss"], COLOR[C.CE], "#bdbcb7"))
        b.scatter(x, 100 * g["d_f1_mean"], s=5, c=col, linewidth=0, zorder=3)
        b.plot([i - 0.3, i + 0.3], [100 * g["d_f1_mean"].mean()] * 2, color=TEXT, lw=1.3, zorder=4)
    b.axhline(0, color=TEXT2, lw=0.8)
    b.axvline(2.5, color=GRID, lw=0.8)
    b.set_xticks(range(len(groups)))
    b.set_xticklabels([{C.SETFIT: "SetFit", C.SETFIT_HN: "SetFit-HN", C.CE: "CE"}[m] for _, m in groups], fontsize=6.6)
    for j, k in enumerate(C.SHOTS):
        b.text(1 + 3 * j, 1.02, f"{k}-shot", transform=b.get_xaxis_transform(), ha="center", fontsize=7, color=TEXT2)
    b.set_ylabel("$\\Delta$ test F1 vs. Frozen+LR (points)", color=TEXT2)
    b.set_title("(b) Per-intent change, ST encoder", loc="left", color=TEXT, pad=11)
    style(b)
    b.legend(handles=[Line2D([], [], marker="o", ls="", color=COLOR[C.SETFIT], ms=3.5, label="better on all 3 seeds"),
                      Line2D([], [], marker="o", ls="", color=COLOR[C.CE], ms=3.5, label="worse on all 3 seeds"),
                      Line2D([], [], marker="o", ls="", color="#bdbcb7", ms=3.5, label="mixed"),
                      Line2D([], [], color=TEXT, lw=1.3, label="mean (= $\\Delta$ macro-F1)")],
             frameon=False, loc="upper right", fontsize=6.0, labelcolor=TEXT2, handletextpad=0.1, ncol=1,
             borderaxespad=0.2)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out / "analysis.pdf")
    fig.savefig(out / "analysis.png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- tables and numbers
def pm(mean, sd, scale=100, d=1):
    return f"{scale * mean:.{d}f} $\\pm$ {scale * sd:.{d}f}"


def _delta(paired, enc, k, m):
    g = paired[(paired["encoder"] == enc) & (paired["shots_per_intent"] == k)
               & (paired["comparison"] == f"{m} - {C.FROZEN}")]
    if g.empty:
        return "--"
    v = 100 * g["d_test_macro_f1"]
    z = lambda x: "0.0" if round(x, 1) == 0 else f"{x:+.1f}"
    return (f"{z(v.mean())} {{\\scriptsize[{z(v.min())}, {z(v.max())}]}}").replace("-", "$-$")


def main_table(summary, paired, sel, out: Path) -> str:
    """Test macro-F1 (mean +- SD over 3 seeds), paired difference from Frozen+LR [min, max],
    and the locked (learning rate, budget) per encoder, method and size."""
    lines = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
             r"& & \multicolumn{3}{c}{8-shot} & \multicolumn{3}{c}{32-shot} \\",
             r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
             r"Enc. & Method & $(\eta,U)$ & Macro-F1 & $\Delta$ [min, max] & $(\eta,U)$ & Macro-F1 & $\Delta$ [min, max] \\",
             r"\midrule"]
    for enc in C.ENCODERS:
        s_enc = summary[summary["encoder"] == enc]
        if s_enc.empty:
            continue
        first = True
        for m in C.METHODS:
            s = s_enc[s_enc["method"] == m]
            if s.empty:
                continue
            cells = []
            for k in C.SHOTS:
                r = s[s["shots_per_intent"] == k]
                src = C.SETFIT if m == C.SETFIT_HN else m
                lock = sel.get(enc, {}).get(src, {}).get(str(k)) if m != C.FROZEN else None
                cells.append(f"{lock['lr'] * 1e5:g}e-5, {lock['max_updates']:,}" if lock else "--")
                cells.append(pm(r["test_macro_f1_mean"].iloc[0], r["test_macro_f1_sd"].iloc[0]) if len(r) else "--")
                cells.append("--" if m == C.FROZEN else _delta(paired, enc, k, m))
            enc_cell = (r"\multirow{4}{*}{" + ENC_SHORT[enc] + "}") if first else ""
            first = False
            lines.append(f"{enc_cell} & {m} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    tex = "\n".join(lines) + "\n"
    (out / "main_results.tex").write_text(tex)
    return tex


def cost_table(res: Path, out: Path):
    """Training time of each locked setting from the timing stage (alone on the GPU)."""
    runs = R.load_runs(res, phases=("timing",))
    if not runs:
        return None
    t = R.timing_table(runs)
    lines = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r"& \multicolumn{3}{c}{8-shot} & \multicolumn{3}{c}{32-shot} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             r"Method & Updates & Time (s) & No sel. (s) & Updates & Time (s) & No sel. (s) \\", r"\midrule"]
    for m in C.METHODS:
        cells = []
        for k in C.SHOTS:
            g = t[(t["encoder"] == C.DEFAULT_ENCODER) & (t["method"] == m) & (t["shots_per_intent"] == k)]
            if g.empty:
                cells += ["--"] * 3
                continue
            r = g.iloc[0]
            cells.append("0" if m == C.FROZEN else f"{int(r['max_updates']):,}")
            cells.append(f"{r['training_wall_sec_total']:.1f}")
            cells.append(f"{r['train_sec_no_selection']:.1f}")
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "cost.tex").write_text("\n".join(lines) + "\n")
    t.to_csv(out / "timing_summary.csv", index=False)
    return t


def numbers(df, summary, paired, sel, pairs, per_class_diff, res: Path) -> dict:
    final = df[df["phase"] == "final"]
    out = {"selected": sel, "summary": {}, "paired": {}, "geometry": {}, "timing": {}, "confusable": {},
           "per_class": {}, "best_steps": {}}
    for _, r in summary.iterrows():
        key = f"{r['encoder']}|{r['method']}|{int(r['shots_per_intent'])}"
        out["summary"][key] = {c: (None if pd.isna(r[c]) else float(r[c])) for c in summary.columns
                               if c not in ("encoder", "method", "shots_per_intent")}
    for (enc, k, comp), g in (paired.groupby(["encoder", "shots_per_intent", "comparison"]) if len(paired) else []):
        out["paired"][f"{enc}|{comp}|{k}"] = {
            "mean": float(g["d_test_macro_f1"].mean()), "min": float(g["d_test_macro_f1"].min()),
            "max": float(g["d_test_macro_f1"].max()), "acc_mean": float(g["d_test_accuracy"].mean()),
            "per_seed": {int(s): float(v) for s, v in zip(g["seed"], g["d_test_macro_f1"])},
            "time_ratio_mean": float(g["train_wall_ratio"].mean())}
    for (enc, m, k), g in final.groupby(["encoder", "method", "shots_per_intent"]):
        key = f"{enc}|{m}|{k}"
        out["best_steps"][key] = [None if pd.isna(v) else int(v) for v in g["best_step"]]
        out["timing"][key] = {c: float(g[c].mean()) for c in
                              ("training_wall_sec_total", "pair_build_sec", "encoder_update_sec",
                               "checkpoint_train_embedding_sec", "checkpoint_lr_fit_sec",
                               "checkpoint_validation_sec", "final_train_embedding_sec", "final_lr_fit_sec",
                               "train_sec_no_selection", "peak_gpu_memory_mb", "test_inference_sec_separate")
                              if g[c].notna().any()}
        out["geometry"][key] = {c: float(g[c].mean()) for c in ("val_within_cos", "val_between_cos", "val_cos_gap")}
    if len(pairs):
        pooled = pairs.groupby(["encoder", "method", "shots_per_intent"]).agg(
            confusions=("confusions", "sum"), gold=("gold_in_pair", "sum")).reset_index()
        for _, r in pooled.iterrows():
            out["confusable"][f"{r['encoder']}|{r['method']}|{int(r['shots_per_intent'])}"] = {
                "pooled_rate": float(r["confusions"] / r["gold"]), "confusions": int(r["confusions"]),
                "gold": int(r["gold"])}
    if len(per_class_diff):
        for (enc, k, comp), g in per_class_diff.groupby(["encoder", "shots_per_intent", "comparison"]):
            top = g.sort_values("d_f1_mean")
            out["per_class"][f"{enc}|{comp}|{k}"] = {
                "n_consistent_gain": int(g["consistent_gain"].sum()),
                "n_consistent_loss": int(g["consistent_loss"].sum()),
                "mean": float(g["d_f1_mean"].mean()),
                "corr_with_baseline_f1": float(np.corrcoef(g["f1_b_mean"], g["d_f1_mean"])[0, 1]),
                "worst": top.head(5)[["intent", "d_f1_mean"]].to_dict("records"),
                "best": top.tail(5)[["intent", "d_f1_mean"]].to_dict("records")}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="../results_final")
    p.add_argument("--out", default="../final_report")
    a = p.parse_args()
    res, out = Path(a.results).resolve(), Path(a.out).resolve()
    C.RESULTS_DIRNAME = res.name
    root = res.parent
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    runs, df, sel = load(res)
    summary, paired = R.summarize_final(df), R.paired_differences(df)
    pairs = R.confusable_pair_rates(root)
    scores = R.per_class_scores(root)
    per_class_diff = pd.concat([R.per_class_differences(scores, x, y)
                                for x, y in ((C.SETFIT, C.FROZEN), (C.SETFIT_HN, C.SETFIT), (C.CE, C.FROZEN),
                                             (C.SETFIT_HN, C.FROZEN))], ignore_index=True)
    budget_curves(runs, sel, out / "figures")
    if len(per_class_diff) and len(paired):
        analysis_figure(df, per_class_diff, out / "figures")
        main_table(summary, paired, sel, out / "tables")
    else:
        print("no paired final runs yet: skipped the analysis figure and the main table")
    cost_table(res, out / "tables")
    nums = numbers(df, summary, paired, sel, pairs, per_class_diff, res)
    (out / "numbers.json").write_text(json.dumps(nums, indent=1, default=float))
    vals = latex_numbers(res, df, summary, sel, pairs, scores, out / "tables")
    missing = lint_tex(out / "COMS4705_Final_Report.tex", vals)
    print(f"wrote figures, tables, numbers.json and {len(vals)} number macros to {out}")
    if missing:
        print("WARNING: \\res keys used in the report but not defined:", ", ".join(missing))



# ----------------------------------------------------------------------------- LaTeX number macros
SHORT = {C.FROZEN: "fz", C.CE: "ce", C.SETFIT: "sf", C.SETFIT_HN: "hn"}


def _f(x, d=1, scale=100.0, signed=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    v = scale * x
    if round(v, d) == 0:                      # no sign on a value that rounds to zero
        return f"{0:.{d}f}"
    s = f"{v:+.{d}f}" if signed else f"{v:.{d}f}"
    return s.replace("-", "$-$") if signed or v < 0 else s


def latex_numbers(res: Path, df, summary, sel, pairs, scores, out: Path) -> dict:
    """Every number the report's prose cites, as \\resdef{key}{value} lines for tables/numbers.tex."""
    vals = {}
    final = df[df["phase"] == "final"]
    for _, r in summary.iterrows():
        key = f"{r['encoder']}-{SHORT[r['method']]}-{int(r['shots_per_intent'])}"
        vals[f"{key}-f1"] = _f(r["test_macro_f1_mean"])
        vals[f"{key}-sd"] = _f(r["test_macro_f1_sd"])
        vals[f"{key}-acc"] = _f(r["test_accuracy_mean"])
        for c, n in (("val_within_cos_mean", "within"), ("val_between_cos_mean", "between"), ("val_cos_gap_mean", "gap")):
            vals[f"{key}-{n}"] = _f(r[c], 2, 1.0)
        steps = final[(final["encoder"] == r["encoder"]) & (final["method"] == r["method"])
                      & (final["shots_per_intent"] == r["shots_per_intent"])]["best_step"].dropna()
        if len(steps):
            vals[f"{key}-steps"] = ", ".join(f"{int(s):,}" for s in sorted(steps))
    # paired differences, including any pair of methods (same encoder, size and seed)
    piv = final.pivot_table(index=["encoder", "shots_per_intent", "sample_and_optimizer_seed"], columns="method",
                            values="test_macro_f1")
    for a in C.METHODS:
        for b in C.METHODS:
            if a == b or a not in piv.columns or b not in piv.columns:
                continue
            d = (piv[a] - piv[b]).dropna().reset_index()
            for (enc, k), g in d.groupby(["encoder", "shots_per_intent"]):
                key = f"{enc}-{SHORT[a]}{SHORT[b]}-{k}"
                v = g[0]
                vals[f"{key}-d"] = _f(v.mean(), signed=True)
                vals[f"{key}-dmin"] = _f(v.min(), signed=True)
                vals[f"{key}-dmax"] = _f(v.max(), signed=True)
                vals[f"{key}-npos"] = str(int((v > 0).sum()))
    vpiv = final.pivot_table(index=["encoder", "shots_per_intent", "sample_and_optimizer_seed"], columns="method",
                             values="val_macro_f1")
    for a in C.METHODS:
        for b in C.METHODS:
            if a == b or a not in vpiv.columns or b not in vpiv.columns:
                continue
            d = (vpiv[a] - vpiv[b]).dropna().reset_index()
            for (enc, k), g in d.groupby(["encoder", "shots_per_intent"]):
                key = f"{enc}-{SHORT[a]}{SHORT[b]}-{k}"
                vals[f"{key}-vdmin"] = _f(g[0].min(), signed=True)
                vals[f"{key}-vdmax"] = _f(g[0].max(), signed=True)
    # summaries over sizes: smallest mean gain of any adaptation on the base encoder, and the
    # largest per-seed |SetFit - Frozen+LR| on the ST encoder
    gains = []
    for m in (C.CE, C.SETFIT, C.SETFIT_HN):
        if m in piv.columns and C.FROZEN in piv.columns:
            d = (piv[m] - piv[C.FROZEN]).dropna().reset_index()
            for (enc, k), g in d.groupby(["encoder", "shots_per_intent"]):
                if enc == "base":
                    gains.append(g[0].mean())
                if enc == "st" and m == C.SETFIT:
                    vals.setdefault("_sfabs", []).append(g[0].abs().max())
    if gains:
        vals["base-mingain"] = _f(min(gains))
        vals["base-maxgain"] = _f(max(gains))
    if "_sfabs" in vals:                      # an upper bound, so round up at 2 decimals (0.1375 -> 0.14, not 0.1)
        vals["st-sffz-maxabs"] = _f(np.ceil(max(vals.pop("_sfabs")) * 1e4) / 1e4, 2)
    # same method, ST minus base encoder (difference of means over seeds)
    for m in C.METHODS:
        for k in C.SHOTS:
            a = summary[(summary["encoder"] == "st") & (summary["method"] == m) & (summary["shots_per_intent"] == k)]
            b = summary[(summary["encoder"] == "base") & (summary["method"] == m) & (summary["shots_per_intent"] == k)]
            if len(a) and len(b):
                vals[f"{SHORT[m]}-stbase-{k}-gap"] = _f(a["test_macro_f1_mean"].iloc[0] - b["test_macro_f1_mean"].iloc[0])
    for enc, ms in sel.items():
        if not isinstance(ms, dict):
            continue
        for m, ks in ms.items():
            if m not in SHORT:
                continue
            for k, e in ks.items():
                key = f"{enc}-{SHORT[m]}-{k}"
                vals[f"{key}-U"] = f"{e['max_updates']:,}".replace(",", "{,}")   # same in text and math
                vals[f"{key}-lr"] = f"{e['lr'] * 1e5:g}\\cdot10^{{-5}}" if e["lr"] != 1e-5 else "10^{-5}"
                vals[f"{key}-val"] = _f(e["val_macro_f1"])
                vals[f"{key}-edge"] = "yes" if e.get("budget_on_grid_edge") else "no"
                vals[f"{key}-budgets"] = ", ".join(f"{b:,}" for b in e.get("budgets", []))
                ext = e.get("extension_budgets") or []
                vals[f"{key}-ext"] = " and ".join(f"{b:,}" for b in ext) if ext else "none"
                fz0 = df[(df["phase"] == "tuning") & (df["encoder"] == enc) & (df["method"] == C.FROZEN)
                         & (df["shots_per_intent"] == int(k))]["val_macro_f1"]
                if len(fz0):
                    vals[f"{key}-val0gain"] = _f(e["val_macro_f1"] - fz0.iloc[0], signed=True)
    if len(pairs):
        pooled = pairs.groupby(["encoder", "method", "shots_per_intent"]).agg(
            c=("confusions", "sum"), n=("gold_in_pair", "sum")).reset_index()
        for _, r in pooled.iterrows():
            vals[f"{r['encoder']}-{SHORT[r['method']]}-{int(r['shots_per_intent'])}-conf"] = _f(r["c"] / r["n"])
        order = list(dict.fromkeys(pairs["pair"]))          # locked order (largest validation confusion first)
        by_pair = pairs.groupby(["encoder", "method", "shots_per_intent", "pair"])["confusions"].sum()
        for (enc, m, k, pair), c in by_pair.items():
            vals[f"{enc}-{SHORT[m]}-{k}-pair{order.index(pair) + 1}"] = str(int(c))
        vals["pairs-gold"] = str(int(pairs.groupby(["encoder", "method", "shots_per_intent", "seed"])["gold_in_pair"]
                                     .sum().iloc[0]))
    # fixes and new errors relative to Frozen+LR, summed over seeds
    preds = res / "preds"
    for enc in C.ENCODERS:
        for k in C.SHOTS:
            for m in (C.CE, C.SETFIT, C.SETFIT_HN):
                fx = br = 0
                ok = True
                for seed in C.FINAL_SEEDS:
                    rf = final[(final["encoder"] == enc) & (final["shots_per_intent"] == k)
                               & (final["sample_and_optimizer_seed"] == seed)]
                    a = rf[rf["method"] == C.FROZEN]
                    b = rf[rf["method"] == m]
                    if a.empty or b.empty:
                        ok = False
                        break
                    pa = pd.read_csv(preds / f"{a['run_id'].iloc[0]}_test.csv", keep_default_na=False)
                    pb = pd.read_csv(preds / f"{b['run_id'].iloc[0]}_test.csv", keep_default_na=False)
                    ca, cb = pa["pred_id"] == pa["true_id"], pb["pred_id"] == pb["true_id"]
                    fx += int((~ca & cb).sum())
                    br += int((ca & ~cb).sum())
                if ok:
                    vals[f"{enc}-{SHORT[m]}-{k}-fixes"] = str(fx)
                    vals[f"{enc}-{SHORT[m]}-{k}-breaks"] = str(br)
    if len(scores):
        for a, b in ((C.SETFIT, C.FROZEN), (C.SETFIT_HN, C.FROZEN), (C.CE, C.FROZEN)):
            d = R.per_class_differences(scores, a, b)
            if d.empty:
                continue
            for (enc, k), g in d.groupby(["encoder", "shots_per_intent"]):
                key = f"{enc}-{SHORT[a]}{SHORT[b]}-{k}"
                vals[f"{key}-ngain"] = str(int(g["consistent_gain"].sum()))
                vals[f"{key}-nloss"] = str(int(g["consistent_loss"].sum()))
    timing = R.load_runs(res, phases=("timing",))
    if timing:
        t = R.timing_table(timing)
        for _, r in t.iterrows():
            key = f"{r['encoder']}-{SHORT[r['method']]}-{int(r['shots_per_intent'])}"
            vals[f"{key}-time"] = f"{r['training_wall_sec_total']:.1f}"
            vals[f"{key}-timens"] = f"{r['train_sec_no_selection']:.1f}"
            vals[f"{key}-mem"] = f"{r['peak_gpu_memory_mb']:,.0f}"
        for k in C.SHOTS:
            g = t[(t["encoder"] == C.DEFAULT_ENCODER) & (t["shots_per_intent"] == k)].set_index("method")
            for m in (C.CE, C.SETFIT, C.SETFIT_HN):
                if m in g.index and C.FROZEN in g.index:
                    vals[f"st-{SHORT[m]}-{k}-xfz"] = f"{g.at[m, 'training_wall_sec_total'] / g.at[C.FROZEN, 'training_wall_sec_total']:.0f}"
            if C.CE in g.index and C.SETFIT_HN in g.index:
                vals[f"st-cehn-{k}-xtime"] = f"{g.at[C.CE, 'training_wall_sec_total'] / g.at[C.SETFIT_HN, 'training_wall_sec_total']:.1f}"
    acc_gap = (summary["test_accuracy_mean"] - summary["test_macro_f1_mean"]).abs().max()
    vals["acc-maxgap"] = _f(acc_gap)
    same = all(list(g.sort_values("test_macro_f1_mean")["method"]) == list(g.sort_values("test_accuracy_mean")["method"])
               for _, g in summary.groupby(["encoder", "shots_per_intent"]))
    vals["acc-same-rank"] = "yes" if same else "no"
    if not same:
        print("WARNING: accuracy ranks the methods differently from macro-F1 somewhere; revise the text")
    data = res.parent / "data"
    for k in C.SHOTS:
        ids = {sd: set(pd.read_csv(data / f"train_k{k}_seed{sd}.csv")["row_id"]) for sd in C.FINAL_SEEDS}
        pairs_ = [(a, b) for i, a in enumerate(C.FINAL_SEEDS) for b in C.FINAL_SEEDS[i + 1:]]
        vals[f"overlap-{k}"] = f"{100 * np.mean([len(ids[a] & ids[b]) / len(ids[a]) for a, b in pairs_]):.0f}"
    manifest = json.loads((data / "split_manifest.json").read_text())
    vals["min-pool"] = str(manifest["audit"]["min_pool_per_class"])
    vals = {k: v for k, v in vals.items() if v is not None}
    lines = ["% generated by experiments/make_report_assets.py from results_final/; do not edit"]
    lines += [f"\\resdef{{{k}}}{{{v}}}" for k, v in sorted(vals.items())]
    (out / "numbers.tex").write_text("\n".join(lines) + "\n")
    return vals


def lint_tex(tex_path: Path, vals: dict) -> list:
    """Keys used as \\res{...} in the report that numbers.tex does not define."""
    import re
    if not tex_path.exists():
        return []
    used = set(re.findall(r"\\res\{([^}]+)\}", tex_path.read_text()))
    return sorted(used - set(vals))


if __name__ == "__main__":
    main()
