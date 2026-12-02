"""Tests for the Crofton weights (docs/METHOD.md, section 2)."""

import itertools

import numpy as np
import pytest

from openmincut import weights as wt


def fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    polar = np.arccos(1 - 2 * i / n)
    azimuth = np.pi * (1 + 5**0.5) * i
    return np.stack(
        [np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)], axis=1
    )


def test_offsets_form_the_26_neighbourhood():
    full = {v for v in itertools.product((-1, 0, 1), repeat=3) if any(v)}
    assert len(wt.OFFSETS) == 13
    assert {tuple(int(x) for x in v) for v in wt.all_offsets()} == full


def test_offset_classes():
    counts = {c: int(np.sum(wt.OFFSET_CLASS == c)) for c in (wt.FACE, wt.EDGE, wt.CORNER)}
    assert counts == {wt.FACE: 3, wt.EDGE: 6, wt.CORNER: 4}


def test_solid_angles_partition_the_sphere():
    dphi = wt.voronoi_solid_angles(wt.all_offsets())
    assert dphi.sum() == pytest.approx(4 * np.pi, rel=1e-12)
    classes = np.concatenate([wt.OFFSET_CLASS, wt.OFFSET_CLASS])
    expected = {wt.FACE: 0.575262, wt.EDGE: 0.464712, wt.CORNER: 0.442281}  # METHOD.md table
    for c, value in expected.items():
        np.testing.assert_allclose(dphi[classes == c], value, atol=1e-6)


def test_crofton_weights_match_method_table():
    w = wt.crofton_weights()
    expected = {wt.FACE: 0.183112, wt.EDGE: 0.104597, wt.CORNER: 0.081281}
    for c, value in expected.items():
        np.testing.assert_allclose(w[wt.OFFSET_CLASS == c], value, atol=1e-6)


def test_integer_weights_are_the_best_int8_triple():
    assert wt.best_integer_weights(127) == (63, 36, 28)
    assert tuple(wt.WEIGHT_BY_CLASS[c] for c in (wt.FACE, wt.EDGE, wt.CORNER)) == (63, 36, 28)
    np.testing.assert_array_equal(wt.WEIGHTS, [wt.WEIGHT_BY_CLASS[int(c)] for c in wt.OFFSET_CLASS])


def test_integer_weight_ratios_are_close_to_crofton():
    ratios = wt.WEIGHTS / wt.crofton_weights()
    assert ratios.max() / ratios.min() - 1 < 0.0013


def test_kappa():
    expected = 2 / (3 * 63 + 6 * 36 * np.sqrt(2) + 4 * 28 * np.sqrt(3))
    assert wt.KAPPA == pytest.approx(expected, rel=1e-15)
    assert wt.KAPPA == pytest.approx(2.905035e-3, rel=1e-6)
    # with the real-valued Crofton weights the same normalisation gives exactly 1
    assert wt.kappa(wt.crofton_weights()) == pytest.approx(1.0, rel=1e-12)


def test_metrication_factor_is_unbiased_on_average():
    n = wt.metrication_factor(fibonacci_sphere(200_000))
    assert n.mean() == pytest.approx(1.0, abs=1e-5)


def test_metrication_range():
    n_min, n_max = wt.metrication_range()
    assert n_min == pytest.approx(319 * wt.KAPPA, rel=1e-12)  # 63 + 4*36 + 4*28 = 319
    assert n_min == pytest.approx(0.92671, abs=1e-5)
    assert n_max == pytest.approx(1.022783, abs=1e-6)
    samples = wt.metrication_factor(fibonacci_sphere(200_000))
    assert samples.min() >= n_min - 1e-12  # axis-aligned planes are the worst case
    assert samples.max() <= n_max + 1e-12
    assert samples.max() > n_max - 1e-3


def test_metrication_is_symmetric_under_axis_permutations_and_flips():
    rng = np.random.default_rng(1)
    n = rng.normal(size=(100, 3))
    reference = wt.metrication_factor(n)
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            np.testing.assert_allclose(wt.metrication_factor(n[:, perm] * signs), reference)
