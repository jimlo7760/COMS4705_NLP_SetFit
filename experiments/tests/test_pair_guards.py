"""Small fixtures exercise invalid inputs without changing the study protocol."""

import numpy as np
import pytest
from setfit_study.pairs import build_setfit_pairs, nearest_other_label

Y = np.repeat([0, 1], 3)
H = np.array([[3, 4]] * 3 + [[0, 1]] * 3)


@pytest.mark.parametrize(
    "changes",
    [
        dict(n_pos=-1),
        dict(n_neg=-1),
        dict(n_pos=1.5),
        dict(n_neg=True),
        dict(n_hard=-1),
        dict(n_hard=3),
        dict(n_hard=1, hard_neighbors=None),
        dict(n_pos=3),
        dict(n_pos=0, n_neg=0),
        dict(n_neg=4),
        dict(labels=Y[:, None]),
        dict(labels=np.ones(6)),
        dict(labels=np.array([np.nan, 0, 0, 1, 1, 1])),
    ],
)
def test_impossible_request_does_not_consume_rng(changes):
    rng = np.random.default_rng(19)
    state = rng.bit_generator.state
    kwargs = dict(labels=Y, rng=rng, n_pos=1, n_neg=2)
    kwargs.update(changes)
    with pytest.raises(ValueError):
        build_setfit_pairs(**kwargs)
    assert rng.bit_generator.state == state


@pytest.mark.parametrize(
    "bad",
    [
        H[:5],
        H[:, :1],
        H.astype(float),
        H.ravel(),
        [*H[:-1], [-1, 0]],
        [*H[:-1], [6, 0]],
        [*H[:-1], [1, 1]],
        [*H[:-1], [4, 0]],
    ],
)
def test_invalid_neighbors(bad):
    with pytest.raises(ValueError):
        build_setfit_pairs(Y, np.random.default_rng(1), 1, 2, bad, 2)


@pytest.mark.parametrize(
    "x,n",
    [
        (np.eye(6), 4),
        (np.eye(6), -1),
        (np.eye(6), 0.5),
        (np.eye(5), 1),
        (np.zeros((6, 2)), 1),
        (np.full((6, 2), np.nan), 1),
        (np.full((6, 1), np.inf), 1),
    ],
)
def test_invalid_cosine_inputs(x, n):
    with pytest.raises(ValueError):
        nearest_other_label(x, Y, n)


def test_maximum_feasible_neighbors_and_ties():
    assert nearest_other_label(np.eye(6), Y, 0).shape == (6, 0)
    h = nearest_other_label(np.eye(6), Y, 3)
    a, b, z = build_setfit_pairs(Y, np.random.default_rng(9), 2, 3, h, 3)
    for i in range(6):
        assert set(b[a == i]) == set(range(6)) - {i}
    np.testing.assert_array_equal(z, Y[a] == Y[b])
