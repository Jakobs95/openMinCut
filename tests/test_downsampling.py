"""Downsampling: both methods on small hand-made blocks, and the min_cut options built on it.

The expected values are worked out by hand: blocks with a known number of solid voxels, and a
volume made by repeating every voxel of a small one, which a reduction by 2 gives back exactly.
"""

import json

import numpy as np
import pytest

from openmincut import Downsampling, downsample, downsampling, min_cut
from openmincut import synthetic as syn
from openmincut.weights import KAPPA

# Columns of 2 x 2 and 1 x 3 voxels along axis 0 in an 8 x 4 x 8 volume (tests/test_cli.py)
COSTS = [652, 333]
CROSS_SECTION = 4 * 8


def _blocks(counts, factor=2):
    """Blocks stacked along axis 0; block i has counts[i] solid voxels (the first in C order)."""
    volume = np.zeros((factor * len(counts), factor, factor), dtype=bool)
    for i, count in enumerate(counts):
        block = volume[factor * i : factor * (i + 1)].reshape(-1)  # a view of the block
        block[:count] = True
    return volume


@pytest.fixture(scope="module")
def coarse():
    solid = syn.columns(8, [(2, 2), (1, 3)]).solid
    assert solid.shape == (8, 4, 8)
    return solid


@pytest.fixture(scope="module")
def fine(coarse):
    """Every voxel of ``coarse`` repeated 2 x 2 x 2 times: both methods give ``coarse`` back."""
    return coarse.repeat(2, axis=0).repeat(2, axis=1).repeat(2, axis=2)


def test_majority_is_solid_from_half_of_the_block_and_ties_are_solid():
    volume = _blocks([0, 3, 4, 5, 8])  # of 8 voxels: 4 is a tie
    assert downsample(volume, 2, "majority").ravel().tolist() == [False, False, True, True, True]
    odd = _blocks([0, 13, 14, 27], factor=3)  # of 27 voxels: no ties, 14 is the smallest majority
    assert downsample(odd, 3, "majority").ravel().tolist() == [False, False, True, True]


def test_decimate_keeps_the_first_voxel_of_each_block():
    volume = _blocks([0, 1, 4, 7, 8])  # the first voxel of a block is solid unless it is empty
    assert downsample(volume, 2, "decimate").ravel().tolist() == [False, True, True, True, True]
    random = np.random.default_rng(0).random((9, 6, 12)) < 0.4
    np.testing.assert_array_equal(downsample(random, 3, "decimate"), random[::3, ::3, ::3])


@pytest.mark.parametrize("factor", [2, 3, 4])
def test_majority_matches_counting_every_block(factor):
    volume = np.random.default_rng(factor).random((11, 8, 14)) < 0.5
    shape = tuple(n // factor for n in volume.shape)
    expected = np.zeros(shape, dtype=bool)
    for index in np.ndindex(shape):
        block = volume[tuple(slice(i * factor, (i + 1) * factor) for i in index)]
        expected[index] = 2 * block.sum() >= block.size
    result = downsample(volume, factor, "majority")
    assert result.dtype == bool and result.shape == shape
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("method", downsampling.METHODS)
def test_a_side_that_is_not_a_multiple_of_the_factor_loses_its_last_voxels(method):
    volume = np.random.default_rng(1).random((5, 7, 4)) < 0.5
    result = downsample(volume, 2, method)
    assert result.shape == (2, 3, 2)  # the same for both methods
    changed = volume.copy()
    changed[4:], changed[:, 6:] = ~changed[4:], ~changed[:, 6:]  # only trailing voxels differ
    np.testing.assert_array_equal(downsample(changed, 2, method), result)
    assert downsampling.cropped_voxels(volume.shape, 2) == 5 * 7 * 4 - 4 * 6 * 4
    assert downsampling.cropped_voxels((8, 8, 8), 2) == 0
    note = downsampling.crop_note(volume.shape, 2)
    assert "1 layer of axis 0" in note and "1 layer of axis 1" in note and "axis 2" not in note
    assert downsampling.crop_note((8, 8, 8), 2) == ""


def test_chunks_do_not_change_the_result(monkeypatch):
    volume = np.random.default_rng(2).random((13, 10, 9)) < 0.45
    whole = downsample(volume, 2, "majority")
    monkeypatch.setattr(downsampling, "CHUNK_VOXELS", 1)  # one slice of the result at a time
    np.testing.assert_array_equal(downsample(volume, 2, "majority"), whole)


def test_the_volume_is_a_3d_array_and_factor_one_changes_nothing():
    volume = np.random.default_rng(3).random((4, 4, 4)) < 0.5
    assert downsample(volume, 1, "majority") is volume
    np.testing.assert_array_equal(downsample(volume.astype(np.uint8) * 255, 2, "majority"),
                                  downsample(volume, 2, "majority"))  # fmt: skip
    labels = np.where(volume, np.arange(64).reshape(4, 4, 4) % 2 + 1, 0)  # 0 / 1 / 2
    np.testing.assert_array_equal(downsample(labels, 2, "majority"),
                                  downsample(volume, 2, "majority"))  # fmt: skip
    with pytest.raises(ValueError, match="NaN"):
        downsample(np.full((4, 4, 4), np.nan), 2, "majority")
    with pytest.raises(ValueError, match="3D"):
        downsample(volume[0], 2, "majority")
    with pytest.raises(ValueError, match=r"larger than axis 1 [(]3 voxels[)]"):
        downsample(np.ones((4, 3, 4), dtype=bool), 4, "decimate")


def test_the_method_is_required_and_the_factor_a_whole_number():
    volume = np.ones((4, 4, 4), dtype=bool)
    for method in (None, "mean", ""):
        with pytest.raises(ValueError, match=r"majority.*decimate|method is required"):
            downsample(volume, 2, method)
    with pytest.raises(ValueError, match="method is required"):
        downsample(volume, 1, None)
    with pytest.raises(TypeError):
        downsample(volume, 2)  # type: ignore[call-arg]
    for factor in (0, -2, 1.5, "2", True, None):
        with pytest.raises(ValueError, match="factor"):
            downsample(volume, factor, "majority")  # type: ignore[arg-type]
    assert downsample(volume, np.int64(2), "majority").shape == (2, 2, 2)


def test_factor_and_method_belong_together():
    check = downsampling.check_downsampling
    assert check(None, None) == (1, "none")
    assert check(1, None) == (1, "none") and check(1, "decimate") == (1, "none")  # a no-op
    assert check(3, "majority") == (3, "majority")
    with pytest.raises(ValueError, match=r"needs a downsample method.*majority.*decimate"):
        check(2, None)
    with pytest.raises(ValueError, match="needs a downsample factor"):
        check(None, "majority")
    with pytest.raises(ValueError, match=r"unknown downsample method 'mean'.*majority.*decimate"):
        check(2, "mean")
    with pytest.raises(ValueError, match="unknown downsample method"):
        check(1, "mean")
    assert downsampling.folder_tag(2, "majority") == "_ds2_majority"
    assert downsampling.folder_tag(1, "none") == ""


def test_min_cut_needs_both_options_or_none(coarse):
    for options in ({"downsample_factor": 2}, {"downsample_factor": 4, "downsample_method": None}):
        with pytest.raises(ValueError, match=r"needs a downsample method.*majority.*decimate"):
            min_cut(coarse, **options)
    with pytest.raises(ValueError, match="needs a downsample factor"):
        min_cut(coarse, downsample_method="majority")
    with pytest.raises(ValueError, match="unknown downsample method"):
        min_cut(coarse, downsample_factor=2, downsample_method="mean")
    with pytest.raises(ValueError, match="whole number"):
        min_cut(coarse, downsample_factor=0, downsample_method="majority")


def test_factor_one_changes_nothing_and_says_so(coarse):
    plain = min_cut(coarse, voxel_um=10)
    for options in (
        {"downsample_factor": 1},
        {"downsample_factor": 1, "downsample_method": "majority"},
    ):
        result = min_cut(coarse, voxel_um=10, **options)
        assert result.downsampling == Downsampling() and not result.downsampling.used
        assert result.to_dict()["downsample_factor"] == 1
        assert result.to_dict()["downsample_method"] == "none"
        assert "original_shape" not in result.to_dict()
        assert result.shape == plain.shape and result.voxel_size == plain.voxel_size
        assert [r.cost for r in result.axes.values()] == [r.cost for r in plain.axes.values()]
        assert result.summary().splitlines()[:2] == plain.summary().splitlines()[:2]  # no note


@pytest.mark.parametrize("method", downsampling.METHODS)
def test_the_cut_is_that_of_the_reduced_volume(fine, coarse, method):
    result = min_cut(fine, voxel_um=5, axes=(0,), downsample_factor=2, downsample_method=method)
    assert result.shape == coarse.shape
    r = result[0]
    assert r.cost == sum(COSTS) and list(r.bond_costs) == COSTS
    assert r.cross_section_px2 == CROSS_SECTION
    # the voxels are 2 x 5 um = 10 um: mm² per px² = 1e-4, not the 2.5e-5 of the 5 um voxels
    assert result.voxel_size == pytest.approx(10e-6) and r.voxel_size == pytest.approx(10e-6)
    assert r.area_mm2 == pytest.approx(KAPPA * sum(COSTS) * 1e-4, rel=1e-12)
    assert result.solid_fraction == pytest.approx(coarse.mean())
    plain = min_cut(coarse, voxel_um=10, axes=(0,))
    assert r.area_mm2 == pytest.approx(plain[0].area_mm2, rel=1e-12)


def test_the_setup_is_recorded(fine, coarse):
    cropped = np.pad(fine, ((0, 1), (0, 0), (0, 3)))  # 17 x 8 x 19: trailing voxels to crop
    with pytest.warns(
        UserWarning, match="downsampling by 2: .*1 layer of axis 0, 1 layer of axis 2"
    ):
        result = min_cut(cropped, voxel_um=5, axes=(0,), downsample_factor=2,
                         downsample_method="majority")  # fmt: skip
    d = result.downsampling
    assert d.used and (d.factor, d.method) == (2, "majority")
    assert d.original_shape == (17, 8, 19) and d.cropped_voxels == 17 * 8 * 19 - 16 * 8 * 18
    assert d.original_voxel_size == pytest.approx(5e-6)
    assert d.original_solid_fraction == pytest.approx(fine.sum() / cropped.size)
    assert result.shape == (8, 4, 9) and result.voxel_size == pytest.approx(10e-6)

    plain = json.loads(json.dumps(result.to_dict()))
    assert plain["downsample_factor"] == 2 and plain["downsample_method"] == "majority"
    assert plain["original_shape"] == [17, 8, 19] and plain["cropped_voxels"] == d.cropped_voxels
    assert plain["original_voxel_size_m"] == pytest.approx(5e-6)
    assert plain["voxel_size_m"] == pytest.approx(10e-6)  # that of the analysed volume
    assert plain["shape"] == [8, 4, 9]
    assert plain["original_solid_fraction"] == pytest.approx(d.original_solid_fraction)
    assert plain["solid_fraction"] == pytest.approx(result.solid_fraction)

    header = result.summary().splitlines()[:2]
    assert header[0].startswith("Volume 8 x 4 x 9 voxels, voxel size 10 um")
    assert header[1].startswith("Downsampled by 2 (majority) from 17 x 8 x 19 voxels of 5 um")
    assert f"{d.cropped_voxels} voxels at the ends of the axes cropped" in header[1]


def test_nothing_is_cropped_or_warned_about_when_the_sides_are_multiples(fine, recwarn):
    result = min_cut(fine, axes=(0,), downsample_factor=2, downsample_method="decimate")
    assert not [w for w in recwarn if "downsampling" in str(w.message)]
    assert result.downsampling.cropped_voxels == 0 and result.voxel_size is None
    assert "original_voxel_size_m" not in result.to_dict()  # no voxel size given
    assert "cropped" not in result.summary()


def test_axes_are_those_of_the_reduced_volume():
    solid = np.ones((6, 6, 3), dtype=bool)  # 2 x 2 x 1 voxels after a reduction by 3
    result = min_cut(solid, downsample_factor=3, downsample_method="majority")
    assert list(result.axes) == [0, 1]  # axis 2 is only one voxel thick now
    with pytest.raises(ValueError, match="only one voxel thick"):
        min_cut(np.ones((3, 3, 3), dtype=bool), downsample_factor=3, downsample_method="majority")
    with pytest.raises(ValueError, match="larger than axis 2"):
        min_cut(solid, downsample_factor=4, downsample_method="majority")
