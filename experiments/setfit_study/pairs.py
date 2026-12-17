"""SetFit pair sampler (proposal protocol).

For every anchor in the selected training subset:
  * 4 distinct same-label partners, never the anchor itself      -> z = 1
  * 4 distinct different-label partners: draw another class uniformly, then a
    sentence uniformly within it; resample if the partner was already drawn -> z = 0
The 8 * n pairs are shuffled once here; the trainer reshuffles every epoch.
Reversed pairs (A->B and B->A) may both occur. Only the selected subset is used.

SetFit-HN (the proposal's optional variant): the first n_hard negatives of each anchor are
its nearest different-label texts in the selected subset under the initial encoder
(hard_neighbors); the remaining negatives are drawn as above. Same pair count.
"""
from __future__ import annotations

import numpy as np

from . import config as C


def _count(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def _classes(labels, negatives):
    if labels.ndim != 1 or labels.size == 0 or labels.dtype.kind not in "biufUS":
        raise ValueError("expected a nonempty vector of numeric or string labels")
    if labels.dtype.kind == "f" and not np.isfinite(labels).all():
        raise ValueError("labels must be finite")
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2:
        raise ValueError("need at least two classes")
    if negatives > len(labels) - int(counts.max()):
        raise ValueError("too few distinct other-label partners")
    return classes, int(counts.min())


def nearest_other_label(X, labels, n: int) -> np.ndarray:
    """For each row, the indices of its n most cosine-similar texts with a different label."""
    X = np.asarray(X, dtype=np.float32)
    labels = np.asarray(labels)
    n = _count("n", n)
    _classes(labels, n)
    if X.ndim != 2 or len(X) != len(labels) or X.shape[1] == 0:
        raise ValueError("expected one embedding per label")
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms < 1e-12).any():
        raise ValueError("cosine similarity requires finite nonzero embeddings")
    if n == 0:
        return np.empty((len(labels), 0), dtype=np.intp)
    X = X / norms
    S = X @ X.T
    S[labels[:, None] == labels[None, :]] = -np.inf          # also removes the anchor itself
    part = np.argpartition(-S, n, axis=1)[:, :n]
    order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def build_setfit_pairs(labels, rng: np.random.Generator, n_pos: int = C.N_POS, n_neg: int = C.N_NEG,
                       hard_neighbors=None, n_hard: int = 0):
    """Return (anchor_idx, partner_idx, z) as numpy arrays of length n * (n_pos + n_neg)."""
    labels = np.asarray(labels)
    n_pos = _count("n_pos", n_pos)
    n_neg = _count("n_neg", n_neg)
    n_hard = _count("n_hard", n_hard)
    classes, smallest = _classes(labels, n_neg)
    if n_pos >= smallest or n_pos + n_neg == 0:
        raise ValueError("insufficient same-label partners or empty pair request")
    if n_hard:
        h = np.asarray(hard_neighbors)
        if (n_hard > n_neg or h.ndim != 2 or h.shape[0] != len(labels)
                or h.shape[1] < n_hard or h.dtype.kind not in "iu"):
            raise ValueError("expected n_hard <= n_neg integer neighbors per anchor")
        hard_neighbors = h[:, :n_hard]
        if (hard_neighbors < 0).any() or (hard_neighbors >= len(labels)).any():
            raise ValueError("neighbor index out of range")
        if (labels[hard_neighbors] == labels[:, None]).any():
            raise ValueError("hard negatives must have other labels")
        if (np.diff(np.sort(hard_neighbors, axis=1), axis=1) == 0).any():
            raise ValueError("duplicate hard neighbors")
    members = {c: np.flatnonzero(labels == c) for c in classes}
    others = {c: classes[classes != c] for c in classes}

    anchors, partners, z = [], [], []
    for i, c in enumerate(labels):
        same = members[c][members[c] != i]
        pos = rng.choice(same, size=n_pos, replace=False)

        neg: list = [int(j) for j in hard_neighbors[i][:n_hard]] if n_hard else []
        while len(neg) < n_neg:
            c2 = others[c][rng.integers(len(others[c]))]
            j = int(members[c2][rng.integers(len(members[c2]))])
            if j not in neg:
                neg.append(j)

        anchors.extend([i] * (n_pos + n_neg))
        partners.extend(pos.tolist() + neg)
        z.extend([1.0] * n_pos + [0.0] * n_neg)

    order = rng.permutation(len(z))
    return (np.asarray(anchors)[order], np.asarray(partners)[order],
            np.asarray(z, dtype=np.float32)[order])
