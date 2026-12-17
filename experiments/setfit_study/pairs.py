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


def nearest_other_label(X, labels, n: int) -> np.ndarray:
    """For each row, the indices of its n most cosine-similar texts with a different label."""
    X = np.asarray(X, dtype=np.float32)
    X = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
    labels = np.asarray(labels)
    S = X @ X.T
    S[labels[:, None] == labels[None, :]] = -np.inf          # also removes the anchor itself
    part = np.argpartition(-S, n, axis=1)[:, :n]
    order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1, kind="stable")
    return np.take_along_axis(part, order, axis=1)


def build_setfit_pairs(labels, rng: np.random.Generator, n_pos: int = C.N_POS, n_neg: int = C.N_NEG,
                       hard_neighbors=None, n_hard: int = 0):
    """Return (anchor_idx, partner_idx, z) as numpy arrays of length n * (n_pos + n_neg)."""
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if len(classes) < 2:
        raise ValueError("need at least two classes")
    if n_hard and (hard_neighbors is None or n_hard > n_neg):
        raise ValueError("n_hard needs hard_neighbors and n_hard <= n_neg")
    members = {c: np.flatnonzero(labels == c) for c in classes}
    others = {c: classes[classes != c] for c in classes}

    anchors, partners, z = [], [], []
    for i, c in enumerate(labels):
        same = members[c][members[c] != i]
        if len(same) < n_pos:
            raise ValueError(f"class {c} has {len(same)} other examples < n_pos={n_pos}")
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
