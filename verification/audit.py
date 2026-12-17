"""Offline BANKING77 checks. Run from the repository root. No training."""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from setfit_study import config as C
from setfit_study import pairs

D = ROOT / "data"
R = ROOT / "results"
F = R / "final_followup"
SEEDS = (0, 11, 22, 33)
SHOTS = (8, 32)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return pd.read_csv(path, keep_default_na=False)


def save(out, name, rows):
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw(frame, seed, k=None):
    rng = np.random.default_rng(seed)
    blocks = []
    for label in sorted(set(frame.label)):
        idx = frame.index[frame.label == label].to_numpy()
        blocks.extend(rng.permutation(idx)[: len(idx) // 10 if k is None else k])
    return frame.loc[blocks]


def audit_data(out):
    manifest = json.loads((D / "split_manifest.json").read_text())
    files = ["test.csv", "val.csv", "label_map.json"] + [
        f"train_k{k}_seed{s}.csv" for k in SHOTS for s in SEEDS
    ]
    for name in files:
        check(sha(D / name) == manifest["files"][name], name + " checksum")
    raw = []
    for split in ("train", "test"):
        p = D / "raw" / (split + ".csv")
        # Git stores LF here. Reconstruct CSV record endings without changing embedded newlines.
        buf = io.StringIO(newline="")
        with p.open(encoding="utf8", newline="") as f:
            csv.writer(buf).writerows(csv.reader(f))
        canonical = hashlib.sha256(buf.getvalue().encode()).hexdigest()
        expected = C.RAW_SHA256[split]
        check(expected == manifest["raw"][split]["sha256"], "manifest reference")
        check(
            sha(p) == expected
            or (
                canonical == expected
                and buf.getvalue().replace("\r\n", "\n").encode() == p.read_bytes()
            ),
            split,
        )
        print(split, "raw SHA-256", sha(p), "CSV record CRLF SHA-256", canonical)
        df = read(p).rename(columns={"category": "label"})
        df.text = df.text.str.strip()
        df.insert(0, "row_id", df.index)
        raw.append(df)
    train, test = raw
    overlap = set(train.text) & set(test.text)
    check(sorted(overlap) == manifest["overlap_texts_removed_from_train"], "removed texts")
    clean = train.loc[~train.text.duplicated() & ~train.text.isin(test.text)].copy()
    labels = sorted(set(clean.label))
    check(labels == json.loads((D / "label_map.json").read_text()), "label map")
    for df in (clean, test):
        df["label_id"] = df.label.map(dict(zip(labels, range(len(labels)))))
    val = draw(clean, 2026)
    pool = clean.drop(val.index)
    counts = dict(
        original_train=len(train),
        original_test=len(test),
        redundant_train_rows=int(train.text.duplicated().sum()),
        test_duplicate_rows=int(test.text.duplicated().sum()),
        label_conflicts=int((train.groupby("text").label.nunique() > 1).sum()),
        cross_split_train_texts=len(overlap),
        clean_train=len(clean),
        n_classes=len(labels),
        validation=len(val),
        pool=len(pool),
        min_pool_per_class=int(pool.label.value_counts().min()),
    )
    check(
        counts == manifest["audit"] and all(counts[k] == v for k, v in C.EXPECTED_COUNTS.items()),
        "audit counts",
    )
    check(test.label.value_counts().eq(40).all(), "test support")
    for name, df in [("val", val), ("test", test)]:
        pd.testing.assert_frame_equal(df.reset_index(drop=True), read(D / f"{name}.csv"))
    save(out, "data_counts", [counts])
    samples = {}
    for seed in SEEDS:
        for k in SHOTS:
            df = read(D / f"train_k{k}_seed{seed}.csv")
            pd.testing.assert_frame_equal(df, draw(pool, seed, k).reset_index(drop=True))
            check(len(df) == 77 * k and df.label.value_counts().eq(k).all(), "class counts")
            check(not set(df.text).intersection(set(val.text) | set(test.text)), "leakage")
            samples[k, seed] = set(df.row_id)
        check(samples[8, seed] < samples[32, seed], "nesting")
    rows = []
    for k in SHOTS:
        for a, b in combinations(SEEDS[1:], 2):
            ids = samples[k, a] & samples[k, b]
            per_class = pool.loc[sorted(ids)].label.value_counts().reindex(labels, fill_value=0)
            rows.append(
                dict(
                    k=k,
                    seed_a=a,
                    seed_b=b,
                    shared=len(ids),
                    fraction=len(ids) / (77 * k),
                    min_shared=per_class.min(),
                    max_shared=per_class.max(),
                )
            )
    save(out, "seed_overlap", rows)
    near = []
    normalized = []

    def norm(s):
        return re.sub(r"[\W_]+", "", s.casefold())

    for k, seed in samples:
        selected = pool.loc[sorted(samples[k, seed])]
        for name, other in (("test", test), ("val", val)):
            shared = set(selected.text.map(norm)) & set(other.text.map(norm))
            normalized.append(dict(left=f"k{k}_seed{seed}", right=name, strings=len(shared)))
    for left, right, x, y in [
        ("pool", "test", pool, test),
        ("pool", "val", pool, val),
        ("val", "test", val, test),
    ]:
        check(set(x.text).isdisjoint(y.text), "exact cross-split match")

        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), dtype=np.float32)
        mat = vec.fit_transform(list(x.text) + list(y.text))
        for start in range(0, len(x), 256):
            scores = (mat[start : min(start + 256, len(x))] @ mat[len(x) :].T).toarray()
            for i, j in zip(*np.where(scores >= 0.95)):
                a, b = x.iloc[start + i], y.iloc[j]
                near.append(
                    dict(
                        left=left,
                        right=right,
                        left_id=a.row_id,
                        right_id=b.row_id,
                        cosine=scores[i, j],
                        normalized_equal=norm(a.text) == norm(b.text),
                        same_label=a.label == b.label,
                    )
                )
        normalized.append(
            dict(
                left=left, right=right, strings=len(set(map(norm, x.text)) & set(map(norm, y.text)))
            )
        )
    save(out, "normalized_overlap", normalized)
    save(out, "lexical_candidates", near)


def top_two(x, labels):
    h = pairs.nearest_other_label(x, labels, 2)
    # Independent reference in float64. Accept equivalent choices at a numerical tie.
    v = x.astype(np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    sim = v @ v.T
    sim[labels[:, None] == labels] = -np.inf
    best = np.sort(sim, axis=1)[:, -2:][:, ::-1]
    chosen = np.take_along_axis(sim, h, axis=1)
    check((h[:, 0] != h[:, 1]).all(), "duplicate neighbor")
    np.testing.assert_allclose(chosen, best, atol=2e-6, rtol=0)
    return h, float(np.max(np.abs(chosen - best)))


def audit_pairs(out, models=None, cache=None):
    rows = []
    for mode in ["random"] + (["st", "base"] if models else []):
        if mode != "random" and not cache:
            from setfit_study.models import SentenceEncoder

            encoder = SentenceEncoder(str(models / mode), device="cpu")
        for k in SHOTS:
            for seed in SEEDS:
                name = f"train_k{k}_seed{seed}"
                df = read(D / (name + ".csv"))
                y = df.label_id.to_numpy()
                n = len(y)
                h, err = None, None
                if mode != "random":
                    x = (
                        np.load(cache / mode / (name + ".npy"))
                        if cache
                        else encoder.encode(df.text)
                    )
                    check(x.shape == (n, 384), "embedding shape")
                    h, err = top_two(x, y)
                a, b, z = pairs.build_setfit_pairs(
                    y,
                    np.random.default_rng(seed),
                    hard_neighbors=h,
                    n_hard=2 if h is not None else 0,
                )
                check(len(a) == 8 * n and (a != b).all() and np.isin(z, [0, 1]).all(), name)
                check(((y[a] == y[b]) == (z == 1)).all(), "wrong pair target")
                for t in (0, 1):
                    check(
                        np.array_equal(np.bincount(a[z == t], minlength=n), np.full(n, 4)),
                        "balance",
                    )
                keys = a * n + b
                check(len(np.unique(keys)) == 8 * n, "duplicate partner")
                if h is not None:
                    check(np.isin(np.arange(n)[:, None] * n + h, keys[z == 0]).all(), "HN missing")
                digest = hashlib.sha256()
                for array in (a, b, z):
                    digest.update(array.tobytes())
                rows.append(
                    dict(
                        mode=mode,
                        k=k,
                        seed=seed,
                        anchors=n,
                        pairs=len(z),
                        hard_slots=2 * n if h is not None else 0,
                        max_cosine_gap=err,
                        pair_sha256=digest.hexdigest(),
                    )
                )
    save(out, "pairs", rows)


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=0, equal_nan=False)


def score(pred, gold, names):
    p = pred.set_index("row_id", verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(p.index, gold.index)
    np.testing.assert_array_equal(p.true_id, gold.label_id)
    for side in ("true", "pred"):
        ids = p[side + "_id"].to_numpy()
        check(ids.dtype.kind in "iu" and np.all((ids >= 0) & (ids < len(names))), "bad ID")
        np.testing.assert_array_equal(names[ids], p[side + "_label"])
    cm = np.zeros((len(names), len(names)), dtype=int)
    np.add.at(cm, (p.true_id.to_numpy(), p.pred_id.to_numpy()), 1)
    tp = cm.diagonal()
    support, guessed = cm.sum(1), cm.sum(0)
    check((support > 0).all(), "missing class")
    return dict(
        f1=np.mean(2 * tp / (support + guessed)),
        acc=tp.sum() / cm.sum(),
        precision=np.mean(tp / np.maximum(1, guessed)),
        recall=np.mean(tp / support),
    )


def audit_scores(out):
    names = np.array(json.loads((D / "label_map.json").read_text()))
    gold = read(D / "test.csv").set_index("row_id", verify_integrity=True).sort_index()
    check(len(gold) == 3080 and len(names) == 77, "test dimensions")
    records, summaries, differences = [], [], []
    for follow in (False, True):
        folder = F if follow else R
        logs = read(F / "analysis/runs.csv" if follow else R / "results_log.csv")
        logs = logs[logs.test_macro_f1 != ""]
        check(logs.run_id.is_unique and len(logs) == (36 if follow else 18), "test coverage")
        check(
            set(logs.run_id) == {p.name[:-9] for p in (folder / "preds").glob("*_test.csv")},
            "file coverage",
        )
        for r in logs.itertuples():
            values = score(read(folder / "preds" / (r.run_id + "_test.csv")), gold, names)
            close([values["f1"], values["acc"]], [float(r.test_macro_f1), float(r.test_accuracy)])
            records.append(
                dict(
                    run_id=r.run_id,
                    group=r.group if follow else "milestone",
                    k=r.k if follow else r.shots_per_intent,
                    seed=r.seed if follow else r.sample_and_optimizer_seed,
                    method=r.method,
                    updates=r.updates if follow else "",
                    **values,
                )
            )
    save(out, "test_scores", records)
    df = pd.DataFrame(records)
    for (group, k, m, u), g in df.groupby(["group", "k", "method", "updates"]):
        check(sorted(g.seed) == [11, 22, 33], "seeds")
        f, sd = g.f1.mean(), g.f1.std(ddof=1)
        if group == "milestone":
            ref = read(R / "summary.csv")
            row = ref[(ref.method == m) & (ref.shots_per_intent == k)].iloc[0]
            close(
                [f, sd, g.acc.mean(), g.acc.std()],
                [
                    row.test_macro_f1_mean,
                    row.test_macro_f1_sd,
                    row.test_accuracy_mean,
                    row.test_accuracy_sd,
                ],
            )
        else:
            ref = read(F / "analysis/summary.csv")
            row = ref[
                (ref.group == group) & (ref.k == k) & (ref.method == m) & (ref.updates == u)
            ].iloc[0]
            close([f, sd], [float(row.test_f1_mean), float(row.test_f1_sd)])
        summaries.append(
            dict(
                group=group,
                k=k,
                method=m,
                updates=u if group != "milestone" else "",
                f1=f,
                sd=sd,
                acc=g.acc.mean(),
                acc_sd=g.acc.std(),
            )
        )
    save(out, "summaries", summaries)
    for follow in (False, True):
        table = read(
            F / "analysis/paired_setfit_minus_frozen.csv"
            if follow
            else R / "paired_differences.csv"
        )
        check(len(table) == (12 if follow else 18), "paired comparisons")
        for r in table.itertuples():
            group, k = (r.group, r.k) if follow else ("milestone", r.shots_per_intent)
            a, b = ("setfit", "frozen") if follow else r.comparison.split(" - ")
            g = df[(df.group == group) & (df.k == k) & (df.seed == r.seed)].set_index(
                "method", verify_integrity=True
            )
            delta = g.loc[a, ["f1", "acc"]].astype(float) - g.loc[b, ["f1", "acc"]].astype(float)
            if follow:
                close(delta.f1 * 100, r.test_delta_f1_pp)
            else:
                close(delta.to_numpy(), [r.d_test_macro_f1, r.d_test_accuracy])
            differences.append(
                dict(
                    group=group,
                    k=k,
                    seed=r.seed,
                    contrast=a + " - " + b,
                    f1_pp=100 * delta.f1,
                    accuracy_pp=100 * delta.acc,
                )
            )
    save(out, "paired", differences)
    return df


def report_checks(out, df):
    # Reconcile rounded report macros with independent frozen controls and net corrections.
    tables = ROOT / "final_report/tables"
    nums = dict(re.findall(r"\\resdef\{([^}]+)\}\{([^}]+)\}", (tables / "numbers.tex").read_text()))
    lines = [
        line.split("&")
        for line in (tables / "main_results.tex").read_text().splitlines()
        if line.count("&") == 7 and "Macro-F1" not in line
    ]
    check(len(lines) == 8, "Table 1 format")
    rows = []
    for i, (enc, group) in enumerate([("st", "early"), ("base", "base_final")]):
        for k in SHOTS:
            g = df[(df.group == group) & (df.k == k) & (df.method == "frozen")]
            for j, m in enumerate(["fz", "ce", "sf", "hn"]):
                key = f"{enc}-{m}-{k}-"
                cell = lines[i * 4 + j][3 if k == 8 else 6]
                f, sd = map(float, re.findall(r"\d+\.\d+", cell))
                close([f, sd], [float(nums[key + "f1"]), float(nums[key + "sd"])])
                if m == "fz":
                    close([f, sd], [round(g.f1.mean() * 100, 1), round(g.f1.std() * 100, 1)])
                net = int(nums[key + "fixes"]) - int(nums[key + "breaks"]) if j else 0
                acc = (round(g.acc.sum() * 3080) + net) / 9240 * 100
                target = float(nums[key + "acc"])
                rows.append(
                    dict(
                        encoder=enc,
                        k=k,
                        method=m,
                        report_f1=f,
                        report_sd=sd,
                        net_correct=net,
                        implied_acc_pct=acc,
                        reported_acc_pct=target,
                        rounding_agrees=round(acc, 1) == target,
                    )
                )
    save(out, "report_crosscheck", rows)
    check(all(r["rounding_agrees"] for r in rows), "accuracy reconciliation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for audit outputs")
    parser.add_argument("--models", type=Path, help="Local st/ and base/ model directories")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    audit_data(args.out)
    report_checks(args.out, audit_scores(args.out))
    audit_pairs(args.out, args.models)
    print("PASS: splits, archived scores, report consistency and random sampling")
    print("HN:", "PASS" if args.models else "SKIPPED (no --models)")
    print("Dedicated results_final predictions are outside this archived-run audit.")
