"""The label file of ``--labels``: per solid voxel one digit per axis, the side of its cut."""

import sys

import numpy as np
import pytest

from openmincut import batch, downsample, min_cut
from openmincut import synthetic as syn
from openmincut.api import as_solid
from openmincut.batch import Input, analyse_files, cut_memory, finish_memory
from openmincut.cli import main
from openmincut.labels import cut_side, side_labels, write_labels
from openmincut.volumes import inspect_volume, read_volume

GRAINS = syn.sintered_grains((24, 20, 16), seed=1)
ALL_AXES = {0, 111, 112, 121, 122, 211, 212, 221, 222}


def _quiet(_):
    pass


def _cuts(lines):
    return next(line for line in lines if "cut(s)" in line)


def _read(path):
    sitk = pytest.importorskip("SimpleITK")
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def test_a_full_block_has_the_flat_cuts_next_to_slice_0():
    """Every flat cut of a full block is minimal; the one closest to slice 0 is reported, so only
    slice 0 of each axis is on its slice-0 side (worked out by hand, not from the result)."""
    solid = syn.full_block(4, 5, 6).solid
    labels = side_labels(solid, min_cut(solid, keep_labels=True))
    i, j, k = np.indices(solid.shape)
    expected = (1 + (i > 0)) + 10 * (1 + (j > 0)) + 100 * (1 + (k > 0))
    np.testing.assert_array_equal(labels, expected)
    assert labels.dtype == np.uint8


def test_each_digit_is_the_side_of_the_cut_of_its_axis():
    result = min_cut(GRAINS, keep_labels=True)
    labels = side_labels(GRAINS, result)
    assert set(np.unique(labels).tolist()) <= ALL_AXES
    np.testing.assert_array_equal(labels == 0, ~GRAINS)
    for axis in range(3):
        side = cut_side(labels, axis)
        np.testing.assert_array_equal(side == 1, GRAINS & result[axis].source_side)
        np.testing.assert_array_equal(side == 2, GRAINS & ~result[axis].source_side)
    np.testing.assert_array_equal(as_solid(labels), GRAINS)  # read back as the same solid


def test_an_axis_that_was_not_cut_has_the_digit_0():
    one = side_labels(GRAINS, min_cut(GRAINS, axes=1, keep_labels=True))
    assert set(np.unique(one).tolist()) == {0, 10, 20}
    two = side_labels(GRAINS, min_cut(GRAINS, axes=(0, 2), keep_labels=True))
    assert set(np.unique(two).tolist()) <= {0, 101, 102, 201, 202}
    assert not cut_side(two, 1).any()
    with pytest.raises(ValueError, match="axis must be 0, 1 or 2"):
        cut_side(two, 3)


def test_the_labels_need_the_cut_sides_and_the_volume_that_was_cut():
    with pytest.raises(ValueError, match="keep_labels=True"):
        side_labels(GRAINS, min_cut(GRAINS, axes=0))
    options = {"downsample_factor": 2, "downsample_method": "majority"}
    reduced = min_cut(GRAINS, keep_labels=True, **options)
    with pytest.raises(ValueError, match="after downsampling"):
        side_labels(GRAINS, reduced)
    labels = side_labels(downsample(GRAINS, 2, "majority"), reduced)
    assert labels.shape == (12, 10, 8)


def test_the_label_file_has_the_voxel_size_and_explains_its_values(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    result = min_cut(GRAINS, keep_labels=True, voxel_um=10)
    path = write_labels(tmp_path / "labels.mhd", GRAINS, result)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["labels.mhd", "labels.zraw"]
    image = sitk.ReadImage(str(path))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), side_labels(GRAINS, result))
    assert image.GetSpacing() == pytest.approx((0.01, 0.01, 0.01))  # mm
    assert image.GetMetaData("openMinCut_axes").startswith("0 1 2 ")
    assert "hundreds axis 2" in image.GetMetaData("openMinCut_values")
    header = path.read_text(encoding="utf-8")
    assert "ElementSpacing = 0.01 0.01 0.01" in header and "CompressedData = True" in header
    np.testing.assert_array_equal(read_volume(path), GRAINS)  # openMinCut reads it as the solid
    assert inspect_volume(path).voxel_size == pytest.approx(10e-6)

    # without a voxel size, the header gives none, not the 1 mm of SimpleITK
    bare = write_labels(tmp_path / "bare.mhd", GRAINS, min_cut(GRAINS, axes=0, keep_labels=True))
    assert "ElementSpacing" not in bare.read_text(encoding="utf-8")
    assert inspect_volume(bare).voxel_size is None
    with pytest.raises(ValueError, match=r"ending in \.mhd"):
        write_labels(tmp_path / "labels.npy", GRAINS, result)


def test_analyse_writes_the_label_file_from_the_saved_cut_sides(tmp_path):
    pytest.importorskip("SimpleITK")
    np.save(tmp_path / "grains.npy", GRAINS)
    analyse_files([tmp_path / "grains.npy"], tmp_path / "out", jobs=1, figure=False, labels=True,
                  log=_quiet)  # fmt: skip
    folder = tmp_path / "out" / "grains"
    direct = side_labels(GRAINS, min_cut(GRAINS, keep_labels=True))
    np.testing.assert_array_equal(_read(folder / "grains_labels.mhd"), direct)
    assert not list((folder / "parts").glob("labels*"))  # the cut sides are removed once used
    # named after the input, so that the label files of many samples can be put together
    assert sorted(p.name for p in folder.iterdir() if p.is_file()) == [
        "bonds.csv", "grains_labels.mhd", "grains_labels.zraw", "results.json", "summary.txt"
    ]  # fmt: skip


def test_the_label_file_follows_the_options_of_the_current_run(tmp_path):
    pytest.importorskip("SimpleITK")
    path = tmp_path / "grains.npy"
    np.save(path, GRAINS)
    folder, lines = tmp_path / "out" / "grains", []
    header, data = folder / "grains_labels.mhd", folder / "grains_labels.zraw"

    def run(inputs=None, **options):
        lines.clear()
        analyse_files(inputs or [path], tmp_path / "out", jobs=1, resume=True, log=lines.append,
                      **options)  # fmt: skip

    run(figure=False)  # neither figure nor label file: no cut sides are kept
    assert not header.exists()
    run(figure=False, labels=True)  # the cut sides are needed: every axis is cut again
    assert "3 cut(s)" in _cuts(lines) and header.exists()
    written = data.stat().st_mtime_ns
    run(figure=False, labels=True)  # nothing changed: the label file is kept
    assert "0 cut(s)" in _cuts(lines) and data.stat().st_mtime_ns == written
    run(labels=True)  # the figure needs the cut sides again; the label file stays as it is
    assert "3 cut(s)" in _cuts(lines) and (folder / "figure.png").exists()
    assert data.stat().st_mtime_ns == written

    run([Input(path, axes=(1,))], figure=False, labels=True)  # other axes: written again
    assert "1 cut(s)" in _cuts(lines)
    assert set(np.unique(_read(header)).tolist()) == {0, 10, 20}
    run([Input(path, axes=(1,))], figure=False)  # not wanted: removed, as a stale figure would be
    assert not header.exists() and not data.exists()


def test_the_input_can_be_rewritten_right_after_the_run(tmp_path):
    """A .npy input is memory-mapped while it is read. Nothing may keep it mapped after the run,
    or Windows refuses to rewrite the file (the figure once kept it so until a garbage collection).
    """
    pytest.importorskip("SimpleITK")
    path = tmp_path / "grains.npy"
    np.save(path, GRAINS)
    analyse_files([path], tmp_path / "out", jobs=1, labels=True, log=_quiet)  # in this process
    np.save(path, ~GRAINS)
    np.testing.assert_array_equal(np.load(path), ~GRAINS)


def test_the_label_file_of_a_metaio_scan_lies_where_the_scan_lies(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    image = sitk.GetImageFromArray(GRAINS.astype(np.uint8))
    image.SetSpacing((0.01, 0.01, 0.01))
    image.SetOrigin((1.0, 2.0, 3.0))
    image.SetDirection((-1, 0, 0, 0, 1, 0, 0, 0, 1))  # x points the other way
    path = tmp_path / "scan.mhd"
    sitk.WriteImage(image, str(path), True)
    cases = [  # options, name of folder and label file, origin: a reduced voxel stands for a block
        ({}, "scan", (1.0, 2.0, 3.0)),
        ({"downsample_factor": 2, "downsample_method": "decimate"}, "scan_ds2_decimate",
         (1.0, 2.0, 3.0)),
        ({"downsample_factor": 2, "downsample_method": "majority"}, "scan_ds2_majority",
         (0.995, 2.005, 3.005)),
    ]  # fmt: skip
    for options, name, origin in cases:
        analyse_files([path], tmp_path / "out", jobs=1, figure=False, labels=True, log=_quiet,
                      **options)  # fmt: skip
        labels = sitk.ReadImage(str(tmp_path / "out" / name / f"{name}_labels.mhd"))
        factor = options.get("downsample_factor", 1)
        assert labels.GetOrigin() == pytest.approx(origin)
        assert labels.GetDirection() == image.GetDirection()
        assert labels.GetSpacing() == pytest.approx((0.01 * factor,) * 3)
        solid = downsample(GRAINS, factor, options.get("downsample_method", "majority"))
        np.testing.assert_array_equal(as_solid(sitk.GetArrayFromImage(labels)), solid)


def test_the_command_writes_the_label_file(tmp_path, capsys):
    pytest.importorskip("SimpleITK")
    np.save(tmp_path / "grains.npy", GRAINS)
    out = tmp_path / "out"
    args = ["analyse", str(tmp_path / "grains.npy"), "--labels", "--no-figure", "--out", str(out)]
    assert main([*args, "--jobs", "2"]) == 0  # the cuts run in worker processes
    # named after the input, not after the folder given with --out
    assert "grains_labels.mhd, grains_labels.zraw" in capsys.readouterr().out
    np.testing.assert_array_equal(read_volume(out / "grains_labels.mhd"), GRAINS)
    with pytest.raises(SystemExit):
        main(["analyse", "--help"])
    assert "--labels" in capsys.readouterr().out


def test_without_simpleitk_the_label_file_fails_before_any_cut(tmp_path, monkeypatch):
    np.save(tmp_path / "grains.npy", GRAINS)
    monkeypatch.setitem(sys.modules, "SimpleITK", None)  # import SimpleITK now fails
    with pytest.raises(ValueError, match=r"label file.*uv sync --extra metaio"):
        analyse_files([tmp_path / "grains.npy"], tmp_path / "out", jobs=1, labels=True, log=_quiet)
    assert not (tmp_path / "out").exists()


def test_the_memory_estimates_include_the_label_file(tmp_path):
    n = 10**9
    # the volume (3 B), the cut sides of 3 axes (15 B) and the label file (3 B) per voxel
    assert finish_memory(n, 3, False, label_file=True) == 21 * n + 300 * 10**6
    assert finish_memory(n, 3, True, label_file=True) == 28 * n + 640 * 10**6
    np.save(tmp_path / "grains.npy", GRAINS)
    (sample,) = batch._plan([tmp_path / "grains.npy"], tmp_path, None, None, False, 1, "none",
                            False, _quiet, labels=True)  # fmt: skip
    size = sample.info.n_voxels
    assert batch._cut_task(sample, 0).memory == cut_memory(size, True)  # the sides are kept
    assert batch._finish_task(sample).memory == finish_memory(size, 3, False, label_file=True)
