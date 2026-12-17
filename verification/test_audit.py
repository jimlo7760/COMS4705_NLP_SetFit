"""Read-only checks using real archived predictions and invalid in-memory copies."""

import json

import numpy as np
import pytest

from .audit import D, R, read, score


@pytest.fixture
def inputs():
    gold = read(D / "test.csv").set_index("row_id").sort_index()
    names = np.array(json.loads((D / "label_map.json").read_text()))
    pred = read(R / "preds/frozen_k8_seed11_final_test.csv")
    return pred, gold, names


def test_permutation_invariance(inputs):
    pred, gold, names = inputs
    assert score(pred.iloc[::-1], gold, names) == score(pred, gold, names)


@pytest.mark.parametrize("problem", ["duplicate", "missing", "negative", "text", "wrong_gold"])
def test_alignment_errors(inputs, problem):
    pred, gold, names = inputs
    if problem == "duplicate":
        pred.loc[0, "row_id"] = pred.loc[1, "row_id"]
    elif problem == "missing":
        pred = pred.iloc[1:]
    elif problem == "negative":
        pred.loc[0, "pred_id"] = -1
    elif problem == "text":
        pred.loc[0, "pred_label"] = ""
    else:
        pred.loc[0, "true_id"] = (pred.loc[0, "true_id"] + 1) % len(names)
        pred.loc[0, "true_label"] = names[pred.loc[0, "true_id"]]
    with pytest.raises((ValueError, AssertionError)):
        score(pred, gold, names)
