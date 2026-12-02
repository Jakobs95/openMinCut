"""The result objects users work with: units, fractions, statistics, summary and export.

Expected values are worked out by hand from the closed forms of docs/VERIFICATION.md, not taken
from the result objects.
"""

import json
import math

import numpy as np
import pytest

from openmincut import min_cut
from openmincut import synthetic as syn
from openmincut.api import AxisResult, as_solid
from openmincut.weights import KAPPA

# METHOD.md section 2, written out: px² per integer weight unit
KAPPA_BY_HAND = 2 / (3 * 63 + 6 * 36 * math.sqrt(2) + 4 * 28 * math.sqrt(3))

# Columns of 1 x 1, 3 x 3 and 2 x 3 voxels in a 6 x 5 x 11 volume, along axis 0
COSTS = [1879, 1106, 63]  # P(3, 3), P(2, 3), P(1, 1), largest first
CROSS_SECTION = 5 * 11


@pytest.fixture(scope="module")
def columns():
    case = syn.columns(6, [(1, 1), (3, 3), (2, 3)])
    assert case.solid.shape == (6, 5, 11) and list(case.bond_costs) == COSTS
    return case, min_cut(case.solid, keep_labels=True)


def test_kappa_is_the_documented_constant():
    assert pytest.approx(KAPPA_BY_HAND, rel=1e-15) == KAPPA
    assert round(KAPPA, 9) == 2.905035e-3


def test_px_and_percent_without_physical_inputs(columns):
    _, result = columns
    r = result[0]
    assert r.cost == sum(COSTS) == 3048
    assert r.cross_section == (5, 11) and r.cross_section_px2 == CROSS_SECTION
    assert r.area_px2 == pytest.approx(KAPPA_BY_HAND * 3048, rel=1e-12)
    assert r.cut_fraction == pytest.approx(KAPPA_BY_HAND * 3048 / CROSS_SECTION, rel=1e-12)
    np.testing.assert_allclose(r.bond_areas_px2, KAPPA_BY_HAND * np.array(COSTS), rtol=1e-12)
    np.testing.assert_allclose(
        r.bond_fractions, KAPPA_BY_HAND * np.array(COSTS) / CROSS_SECTION, rtol=1e-12
    )
    for name in ("area_mm2", "bond_areas_mm2", "cross_section_mm2", "bond_density_per_mm2"):
        with pytest.raises(ValueError, match="voxel size"):
            getattr(r, name)
    with pytest.raises(ValueError, match="density"):
        _ = r.min_cut_density


def test_optional_physical_units(columns):
    case, _ = columns
    r = min_cut(case.solid, voxel_size=10e-6, solid_density=917, axes=(0,))[0]
    mm2_per_px2 = 0.01**2  # 10 um = 0.01 mm
    assert r.area_mm2 == pytest.approx(KAPPA_BY_HAND * 3048 * mm2_per_px2, rel=1e-12)
    assert r.cross_section_mm2 == pytest.approx(CROSS_SECTION * mm2_per_px2, rel=1e-12)
    np.testing.assert_allclose(
        r.bond_areas_mm2, KAPPA_BY_HAND * np.array(COSTS) * mm2_per_px2, rtol=1e-12
    )
    assert r.bond_density_per_mm2 == pytest.approx(3 / (CROSS_SECTION * mm2_per_px2), rel=1e-12)
    # Hagenmuller et al. (2014): rho_mc = rho_ice * S / cross-section
    assert r.min_cut_density == pytest.approx(917 * KAPPA_BY_HAND * 3048 / CROSS_SECTION, rel=1e-12)


def test_the_cross_section_is_orthogonal_to_the_cut_axis():
    """A full 2 x 3 x 5 block: every flat cut is minimal, cost P(other two sizes) (T2)."""
    result = min_cut(syn.full_block(2, 3, 5).solid, voxel_size=20e-6)
    # axis: (cross-section, P(a, b) = 63 ab + 72 (a(b-1) + (a-1)b) + 112 (a-1)(b-1))
    expected = {0: ((3, 5), 3425), 1: ((2, 5), 2014), 2: ((2, 3), 1106)}
    for axis, (cross_section, cost) in expected.items():
        r = result[axis]
        assert r.cross_section == cross_section and r.cost == cost
        a, b = cross_section
        assert cost == 63 * a * b + 72 * (a * (b - 1) + (a - 1) * b) + 112 * (a - 1) * (b - 1)
        assert r.cut_fraction == pytest.approx(KAPPA_BY_HAND * cost / (a * b), rel=1e-12)
        assert r.cross_section_mm2 == pytest.approx(a * b * 0.02**2, rel=1e-12)


def test_voxel_um_matches_metres_and_preserves_output_units(columns):
    case, _ = columns
    result = min_cut(case.solid, voxel_um=10, solid_density=917, axes=(0,))
    legacy = min_cut(case.solid, voxel_size=10e-6, solid_density=917, axes=(0,))
    r = result[0]
    assert r.area_mm2 == pytest.approx(KAPPA_BY_HAND * sum(COSTS) * 0.01**2)
    np.testing.assert_allclose(r.bond_areas_mm2, legacy[0].bond_areas_mm2)
    assert r.cross_section_mm2 == pytest.approx(legacy[0].cross_section_mm2)
    assert r.bond_density_per_mm2 == pytest.approx(legacy[0].bond_density_per_mm2)
    assert r.cut_fraction == legacy[0].cut_fraction
    assert r.min_cut_density == legacy[0].min_cut_density
    assert result.to_dict()["voxel_size_m"] == pytest.approx(10e-6)
    assert "voxel size 10 um" in result.summary()


@pytest.mark.parametrize("bad", [0, -10, math.nan, math.inf])
def test_voxel_um_must_be_positive_and_finite(bad):
    with pytest.raises(ValueError, match="voxel_um must be a positive number"):
        min_cut(np.ones((2, 2, 2), dtype=bool), voxel_um=bad)


def test_voxel_size_units_cannot_be_combined():
    with pytest.raises(ValueError, match="not both"):
        min_cut(np.ones((2, 2, 2), dtype=bool), voxel_um=10, voxel_size=10e-6)


def test_physical_inputs_must_be_positive_and_in_si_units(columns):
    case, _ = columns
    for bad in (0, -10e-6, math.nan, math.inf):
        with pytest.raises(ValueError, match="voxel_size"):
            min_cut(case.solid, voxel_size=bad, axes=(0,))
    with pytest.raises(ValueError, match="solid_density"):
        min_cut(case.solid, solid_density=-917, axes=(0,))
    with pytest.warns(UserWarning, match="metres"):
        min_cut(case.solid, voxel_size=10, axes=(0,))  # 10 um meant
    with pytest.warns(UserWarning, match="g/cm"):
        min_cut(case.solid, solid_density=0.917, axes=(0,))  # g/cm³ meant


def test_every_nonzero_value_is_solid():
    block = np.zeros((4, 4, 4), dtype=np.int8)
    block[:, 1:3, 1:3] = -1  # 0 / -1, as some tools write masks
    solid = block != 0
    np.testing.assert_array_equal(as_solid(block), solid)
    np.testing.assert_array_equal(as_solid(block.astype(float) * 0.5), solid)  # 0 / -0.5
    np.testing.assert_array_equal(as_solid(np.where(solid, 7, 0)), solid)
    assert min_cut(block, axes=0)[0].cost == syn.prism_cost(2, 2)
    assert as_solid(np.full((2, 2, 2), -1)).all()  # a single value
    # label volumes: the two sides of one cut (1, 2), two solids (-1, 1), a label file (121 ...)
    rng = np.random.default_rng(0)
    for values in ((1, 2), (-1, 1), (111, 121, 212, 222)):
        labels = np.where(solid, rng.choice(values, size=solid.shape), 0).astype(np.int16)
        np.testing.assert_array_equal(as_solid(labels), solid)
        assert min_cut(labels, axes=0)[0].cost == syn.prism_cost(2, 2)


@pytest.mark.parametrize(
    "volume",
    [np.array([[[None, 1]]], dtype=object), np.full((2, 2, 2), "a"), np.zeros((2, 2, 2), complex)],
    ids=["object", "string", "complex"],
)
def test_volumes_of_other_things_than_numbers_are_rejected(volume):
    with pytest.raises(ValueError, match="volume of numbers or booleans, got dtype"):
        as_solid(volume)
    with pytest.raises(ValueError, match="volume of numbers or booleans"):
        min_cut(volume)


def test_only_zero_is_void_and_nan_is_rejected():
    block = np.zeros((4, 4, 4), dtype=np.uint8)
    block[:, 1:3, 1:3] = 255
    np.testing.assert_array_equal(as_solid(block), block == 255)
    assert min_cut(block, axes=(0,))[0].cost == syn.prism_cost(2, 2)
    assert as_solid(np.ones((2, 2, 2))).all() and not as_solid(np.zeros((2, 2, 2))).any()
    grey = block.astype(float) / 255 + 0.5 * (block == 0)  # values 0.5 and 1: no 0, so no void
    assert as_solid(grey).all()  # not rejected: grey-value images have to be segmented first
    shifted = block // 255 + 1  # 1 and 2, no 0: all solid
    assert as_solid(shifted).all()
    infinite = np.array([[[0.0, np.inf, -np.inf]]])
    np.testing.assert_array_equal(as_solid(infinite), [[[False, True, True]]])
    assert as_solid(np.zeros((0, 2, 2))).shape == (0, 2, 2)
    for nan in (np.where(block > 0, 1.0, np.nan), np.full((2, 2, 2), np.nan, dtype=np.float32)):
        with pytest.raises(ValueError, match="NaN"):
            as_solid(nan)
    with pytest.raises(ValueError, match="NaN"):
        min_cut(np.where(block > 0, 1.0, np.nan), axes=(0,))


def test_axes_are_checked_and_deduplicated(columns):
    case, _ = columns
    assert list(min_cut(case.solid, axes=(0, 0, 2)).axes) == [0, 2]
    with pytest.raises(ValueError, match="axis"):
        min_cut(case.solid, axes=(3,))


def test_axes_may_be_one_integer_and_never_a_truncated_number(columns):
    case, _ = columns
    assert list(min_cut(case.solid, axes=2).axes) == [2]
    assert list(min_cut(case.solid, axes=np.int64(1)).axes) == [1]
    assert list(min_cut(case.solid, axes=[np.int64(1), 0]).axes) == [1, 0]
    for bad in (0.5, "1", (0, 1.5), (None,)):
        with pytest.raises(ValueError, match="axes must be the integers 0, 1 or 2"):
            min_cut(case.solid, axes=bad)
    with pytest.raises(ValueError, match="axis must be 0, 1 or 2, got -1"):
        min_cut(case.solid, axes=(0, -1))  # checked before anything is computed


def test_the_default_skips_axes_only_one_voxel_thick():
    wall = np.zeros((6, 1, 8), dtype=bool)
    wall[:, 0, 2:6] = True
    result = min_cut(wall)
    assert list(result.axes) == [0, 2] and result[0].cost == syn.prism_cost(1, 4)
    for explicit in ((1,), (0, 1, 2)):  # but whoever asks for such an axis gets the error
        with pytest.raises(ValueError, match="axis 1 needs at least 2 slices"):
            min_cut(wall, axes=explicit)
    with pytest.raises(ValueError, match=r"every axis .* only one voxel thick"):
        min_cut(np.ones((1, 1, 1), dtype=bool))


def test_a_solid_block_reads_below_one_and_less_when_small():
    """The estimator sees a flat plane as 319 KAPPA = 0.927 of its area (docstring of cut_fraction),
    a little less in a small sample because voxels at the lateral faces have fewer neighbours."""
    assert 319 * KAPPA_BY_HAND == pytest.approx(0.927, abs=5e-4)
    fractions = [
        min_cut(np.ones((n, n, n), dtype=bool), axes=0)[0].cut_fraction for n in (4, 8, 16)
    ]
    assert fractions == sorted(fractions) and fractions[-1] < 319 * KAPPA_BY_HAND < 0.93
    assert fractions[0] < 0.8
    assert "0.93" in AxisResult.cut_fraction.__doc__


def test_a_volume_without_a_connection_between_the_faces_says_so():
    void = min_cut(np.zeros((4, 4, 4), dtype=bool), axes=(0,))
    assert not void[0].connected and void[0].cut_fraction == 0
    assert "Axis 0: no solid connects the two faces, so the cut area is 0" in void.summary()
    gap = np.ones((6, 3, 3), dtype=bool)
    gap[3] = False  # a slice of void cuts the sample in two
    result = min_cut(gap, axes=(0, 1))
    assert not result[0].connected and result[1].connected
    assert result.summary().count("no solid connects") == 1
    assert min_cut(syn.full_block(3, 3, 3).solid, axes=0)[0].connected


def test_labels_are_ordered_like_the_bonds(columns):
    case, result = columns
    r = result[0]
    assert r.bond_labels.shape == case.solid.shape and r.source_side.shape == case.solid.shape
    assert set(np.unique(r.bond_labels)) == {0, 1, 2, 3}
    assert not np.any(r.bond_labels[~case.solid]) and not np.any(r.source_side[~case.solid])
    sizes = [np.count_nonzero(r.bond_labels == k) for k in (1, 2, 3)]
    assert sizes == sorted(sizes, reverse=True)  # label 1 = largest bond (the 3 x 3 column)
    assert np.all(r.source_side[0][case.solid[0]])  # the source face is on the source side


def test_labels_follow_the_axis_for_every_axis(columns):
    """The cross-section 5 x 11 is not square, so a wrong transposition would show."""
    case, result = columns
    r0 = result[0]
    for axis in (1, 2):
        rotated = np.moveaxis(case.solid, 0, axis).copy()
        r = min_cut(rotated, axes=(axis,), keep_labels=True)[axis]
        assert r.cost == 3048 and sorted(r.cross_section) == [5, 11]
        np.testing.assert_array_equal(r.bond_labels, np.moveaxis(r0.bond_labels, 0, axis))
        np.testing.assert_array_equal(r.source_side, np.moveaxis(r0.source_side, 0, axis))


def test_bond_statistics_by_hand(columns):
    _, result = columns
    stats = result[0].bond_statistics()  # px² without a voxel size
    # numpy's default quantiles interpolate linearly at position q (n - 1) of the sorted values
    # 63, 1106, 1879: p05 at 0.1, p25 at 0.5, p75 at 1.5, p95 at 1.9
    by_hand = {
        "count": 3,
        "total": 3048,
        "mean": 1016,
        "min": 63,
        "max": 1879,
        "median": 1106,
        "p05": 63 + 0.1 * (1106 - 63),
        "p25": 63 + 0.5 * (1106 - 63),
        "p75": 1106 + 0.5 * (1879 - 1106),
        "p95": 1106 + 0.9 * (1879 - 1106),
    }
    assert set(stats) == set(by_hand)
    for key, cost in by_hand.items():
        expected = cost if key == "count" else KAPPA_BY_HAND * cost
        assert stats[key] == pytest.approx(expected, rel=1e-12), key
    fractions = result[0].bond_statistics("fraction")
    assert fractions["max"] == pytest.approx(KAPPA_BY_HAND * 1879 / CROSS_SECTION, rel=1e-12)
    assert min_cut(syn.empty().solid, axes=(0,))[0].bond_statistics() == {"count": 0}


def test_summary_without_physical_inputs(columns):
    _, result = columns
    lines = result.summary().splitlines()
    assert lines[0] == "Volume 6 x 5 x 11 voxels, solid fraction 29.09 %"  # 96 / 330 voxels
    assert lines[3].split() == ["[px]", "[%]", "[px2]", "[<1", "px2]", "[px2]", "[px2]"]
    # axis, cross-section "5 x 11", %, px², bonds, small bonds, mean, max, certified, time
    row = lines[4].split()
    assert row[:4] == ["0", "5", "x", "11"] and row[6:8] == ["3", "1"] and row[10] == "yes"
    assert float(row[4]) == pytest.approx(100 * KAPPA_BY_HAND * 3048 / CROSS_SECTION, rel=1e-3)
    assert float(row[5]) == pytest.approx(KAPPA_BY_HAND * 3048, rel=1e-4)
    assert float(row[8]) == pytest.approx(KAPPA_BY_HAND * 1016, rel=1e-3)
    assert float(row[9]) == pytest.approx(KAPPA_BY_HAND * 1879, rel=1e-3)
    assert lines[5].split()[:5] == ["1", "6", "x", "11", "0"]  # no bonds along axis 1
    assert "mm2" not in lines[3] and "kg/m3" not in result.summary()


def test_summary_with_physical_inputs(columns):
    case, _ = columns
    result = min_cut(case.solid, voxel_size=10e-6, solid_density=917, axes=(0,))
    lines = result.summary().splitlines()
    assert lines[0].endswith("voxel size 10 um, solid fraction 29.09 %, solid density 917 kg/m3")
    assert lines[3].split() == ["[px]", "[%]", "[mm2]", "[kg/m3]", "[<1", "px2]", "[mm2]", "[mm2]"]
    row = lines[4].split()  # ..., mm², density, bonds, small bonds, mean, ...
    assert float(row[5]) == pytest.approx(KAPPA_BY_HAND * 3048 * 1e-4, rel=1e-4)
    assert float(row[6]) == pytest.approx(917 * KAPPA_BY_HAND * 3048 / CROSS_SECTION, rel=1e-3)
    assert row[7:9] == ["3", "1"]  # the small-bond limit stays 1 px² with a voxel size
    assert float(row[9]) == pytest.approx(KAPPA_BY_HAND * 1016 * 1e-4, rel=1e-3)


def test_export_has_physical_values_only_when_given(columns):
    case, result = columns
    plain = json.loads(json.dumps(result.to_dict()))
    assert set(plain) == {
        "shape",
        "solid_fraction",
        "downsample_factor",
        "downsample_method",
        "axes",
    }
    assert plain["downsample_factor"] == 1 and plain["downsample_method"] == "none"
    a0 = plain["axes"]["0"]
    assert a0["cross_section_shape"] == [5, 11] and a0["cross_section_px2"] == CROSS_SECTION
    assert a0["cost_units"] == 3048 and a0["n_bonds"] == 3
    assert a0["area_px2"] == pytest.approx(KAPPA_BY_HAND * 3048, rel=1e-12)
    assert not any("mm2" in key or "density" in key for key in a0)
    assert plain["axes"]["1"]["n_bonds"] == 0 and plain["axes"]["1"]["cut_fraction"] == 0

    full = min_cut(case.solid, voxel_size=10e-6, solid_density=917, axes=(0,)).to_dict()
    full = json.loads(json.dumps(full))
    assert full["voxel_size_m"] == 10e-6 and full["solid_density_kg_m3"] == 917
    a0 = full["axes"]["0"]
    assert a0["area_mm2"] == pytest.approx(KAPPA_BY_HAND * 3048 * 1e-4, rel=1e-12)
    assert a0["cross_section_mm2"] == pytest.approx(CROSS_SECTION * 1e-4, rel=1e-12)
    assert a0["bonds_per_mm2"] == pytest.approx(3 / (CROSS_SECTION * 1e-4), rel=1e-12)
    assert a0["bond_statistics_mm2"]["max"] == pytest.approx(KAPPA_BY_HAND * 1879e-4, rel=1e-12)
    assert a0["min_cut_density_kg_m3"] == pytest.approx(
        917 * KAPPA_BY_HAND * 3048 / CROSS_SECTION, rel=1e-12
    )


def test_small_bonds_are_smaller_than_one_voxel_face():
    """Columns of 1 x 1, 1 x 2, 1 x 3, 1 x 4 and 2 x 2 voxels: the first three are small.

    P(1, 1) = 63, P(1, 2) = 198, P(1, 3) = 333 and P(1, 4) = 468, P(2, 2) = 652 weight units,
    i.e. 0.18, 0.58, 0.97, 1.36 and 1.89 px² (1 px² = 344.2 units).
    """
    case = syn.columns(4, [(1, 1), (1, 2), (1, 3), (1, 4), (2, 2)])
    r = min_cut(case.solid, voxel_size=10e-6, axes=(0,))[0]
    assert list(r.bond_costs) == [652, 468, 333, 198, 63]
    assert r.small_bonds.tolist() == [False, False, True, True, True]
    assert r.n_bonds == 5 and r.n_small_bonds == 3
    assert r.small_bonds_area_px2 == pytest.approx(KAPPA_BY_HAND * (333 + 198 + 63), rel=1e-12)
    assert 333 * KAPPA_BY_HAND < 1 < 468 * KAPPA_BY_HAND  # the limit lies between the two
    data = json.loads(json.dumps(r.to_dict()))
    assert data["small_bond_limit_px2"] == 1 and data["n_small_bonds"] == 3
    assert data["small_bonds_area_mm2"] == pytest.approx(KAPPA_BY_HAND * 594 * 1e-4, rel=1e-12)
    # single contacts of two voxels: a corner (28) and an edge (36) are small bonds
    for contact, cost in ((syn.corner_contact(2, 1), 28), (syn.edge_contact(1), 36)):
        r = min_cut(contact.solid, axes=(0,))[0]
        assert list(r.bond_costs) == [cost] and r.n_small_bonds == 1


def test_ambiguity_note():
    result = min_cut(syn.necks_versus_corners().solid, axes=(0,))
    assert "the one closest to slice 0 has 4 bonds, the one closest to the last slice 9" in (
        result.summary()
    )
