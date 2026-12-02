"""Analysing files: the same results whatever the number of jobs, resuming, failures, MetaIO."""

import csv
import json
import shutil

import numpy as np
import pytest

from openmincut import batch, min_cut, parallel
from openmincut import synthetic as syn
from openmincut.batch import (
    Input,
    _same_stamp,
    analyse_files,
    cut_memory,
    finish_memory,
    write_table,
)
from openmincut.volumes import inspect_volume, read_volume


@pytest.fixture
def files(tmp_path):
    """Three volumes of different sizes and shapes."""
    volumes = {
        "columns": syn.columns(8, [(2, 2), (1, 3)]).solid,
        "block": syn.full_block(6, 4, 9).solid,
        "grains": syn.sintered_grains((24, 20, 16), seed=1),
    }
    for name, solid in volumes.items():
        np.save(tmp_path / f"{name}.npy", solid)
    return [tmp_path / f"{name}.npy" for name in volumes]


def _numbers(out):
    """results.json without the run times."""
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    for axis in data["axes"].values():
        del axis["seconds"]
    return data


def test_the_number_of_jobs_does_not_change_any_result(files, tmp_path):
    for jobs in (1, 3):
        results = analyse_files(files, tmp_path / f"jobs{jobs}", jobs=jobs, log=lambda _: None)
        assert all(not isinstance(r, str) for r in results.values())
    for path in files:
        one, three = tmp_path / "jobs1" / path.stem, tmp_path / "jobs3" / path.stem
        assert _numbers(one) == _numbers(three)
        assert (one / "bonds.csv").read_text() == (three / "bonds.csv").read_text()
        assert (three / "figure.png").exists()
        assert not list((three / "parts").glob("labels*"))  # removed after the figure


def test_results_agree_with_min_cut(files, tmp_path):
    results = analyse_files(files, tmp_path, jobs=2, figure=False, log=lambda _: None)
    for path, result in results.items():
        direct = min_cut(np.load(path))
        for axis, r in result.axes.items():
            assert r.cost == direct[axis].cost
            assert list(r.bond_costs) == list(direct[axis].bond_costs)
            assert result.solid_fraction == direct.solid_fraction


def test_resume_reuses_saved_axes_and_redoes_changed_files(files, tmp_path):
    lines = []
    analyse_files(files, tmp_path, jobs=1, figure=False, log=lines.append)
    lines.clear()
    analyse_files(files, tmp_path, jobs=1, figure=False, resume=True, log=lines.append)
    assert sum("every axis was saved before" in line for line in lines) == 3
    assert any("3 file(s), 0 cut(s)" in line for line in lines)

    np.save(files[0], ~np.load(files[0]))  # changed input: computed again
    lines.clear()
    results = analyse_files(files, tmp_path, jobs=1, figure=False, resume=True, log=lines.append)
    assert any("3 file(s), 3 cut(s)" in line for line in lines)
    assert results[files[0]].solid_fraction > 0.5


def test_a_bad_file_does_not_stop_the_others(files, tmp_path):
    bad = tmp_path / "bad.npy"
    np.save(bad, np.full((4, 4, 4), np.nan))
    lines = []
    results = analyse_files([bad, *files], tmp_path / "out", jobs=2, log=lines.append)
    assert "contains NaN" in results[bad]
    assert not (tmp_path / "out" / "bad").exists()
    # the content is checked once, before any cut: one line, not one per axis
    assert [line for line in lines if "bad.npy" in line] == [f"bad.npy: FAILED: {results[bad]}"]
    assert all(not isinstance(results[p], str) for p in files)
    write_table(results, tmp_path / "summary.csv")
    with (tmp_path / "summary.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 + 3 * len(files) and "NaN" in rows[0]["error"]


def test_inputs_with_their_own_axes_and_folders(files, tmp_path):
    inputs = [Input(files[0], axes=(0,), out=tmp_path / "mine"), Input(files[1], axes=(2, 1))]
    results = analyse_files(inputs, tmp_path, jobs=2, figure=False, log=lambda _: None)
    assert list(results[files[0]].axes) == [0] and (tmp_path / "mine" / "results.json").exists()
    assert list(results[files[1]].axes) == [2, 1]
    np.save(tmp_path / "wall.npy", np.ones((6, 1, 8), dtype=bool))
    with pytest.raises(ValueError, match="at least 2"):
        analyse_files([Input(tmp_path / "wall.npy", axes=(1,))], tmp_path, jobs=1)
    with pytest.raises(ValueError, match="does not exist"):
        analyse_files([tmp_path / "missing.npy"], tmp_path, jobs=1)


def test_metaio_volumes_with_their_voxel_size(tmp_path):
    sitk = pytest.importorskip("SimpleITK")  # only the MetaIO tests need it
    case = syn.columns(8, [(2, 2), (1, 3)])
    image = sitk.GetImageFromArray(case.solid.astype(np.uint8))
    image.SetSpacing((0.01, 0.01, 0.01))  # mm
    path = tmp_path / "columns.mhd"
    sitk.WriteImage(image, str(path), True)  # compressed, .mhd + .zraw
    info = inspect_volume(path)
    assert info.shape == case.solid.shape  # (z, y, x), as numpy arrays from SimpleITK
    assert info.voxel_size == pytest.approx(10e-6)
    assert [p.suffix for p in info.data_files] == [".mhd", ".zraw"]
    assert np.array_equal(read_volume(path), case.solid)

    (result,) = analyse_files([path], tmp_path, jobs=1, figure=False, log=lambda _: None).values()
    assert result[0].cost == case.cost
    assert result[0].area_mm2 == pytest.approx(result[0].area_px2 * 1e-4, rel=1e-12)

    (override,) = analyse_files(
        [path], tmp_path / "override", voxel_um=20, jobs=1, figure=False, log=lambda _: None
    ).values()
    assert override.voxel_size == pytest.approx(20e-6)
    assert override[0].area_mm2 == pytest.approx(result[0].area_mm2 * 4, rel=1e-12)
    data = json.loads((tmp_path / "override" / "columns" / "results.json").read_text())
    assert data["voxel_size_m"] == pytest.approx(20e-6)

    with pytest.raises(ValueError, match="not both"):
        analyse_files([path], voxel_um=20, voxel_size=20e-6)

    image.SetSpacing((0.01, 0.01, 0.02))
    sitk.WriteImage(image, str(tmp_path / "flat.mhd"))
    with pytest.raises(ValueError, match="voxels must be cubic"):
        inspect_volume(tmp_path / "flat.mhd")
    with pytest.raises(ValueError, match="pass --voxel-um"):
        analyse_files([tmp_path / "flat.mhd"], tmp_path / "flat", jobs=1)
    # the voxel size given instead makes a wrongly written header usable, with a warning
    lines = []
    (flat,) = analyse_files(
        [tmp_path / "flat.mhd"], tmp_path / "flat", voxel_um=10, jobs=1, figure=False,
        log=lines.append,
    ).values()  # fmt: skip
    assert flat[0].area_mm2 == pytest.approx(result[0].area_mm2, rel=1e-12)
    assert any("warning" in line and "0.01 x 0.01 x 0.02 mm" in line for line in lines)

    lines.clear()  # a header that disagrees with the given voxel size is reported
    analyse_files([path], tmp_path / "again", voxel_um=20, jobs=1, figure=False, log=lines.append)
    assert any("warning" in line and "10 um" in line and "20 um" in line for line in lines)
    lines.clear()
    analyse_files([path], tmp_path / "agree", voxel_um=10, jobs=1, figure=False, log=lines.append)
    assert not any("warning" in line for line in lines)


def test_inputs_with_the_same_file_name_get_their_own_folders(tmp_path):
    case = syn.columns(8, [(2, 2)])
    paths = []
    for folder in "abc":
        (tmp_path / folder).mkdir()
        paths.append(tmp_path / folder / "scan.npy")
        np.save(paths[-1], case.solid)
    np.savez(tmp_path / "a" / "scan.npz", volume=case.solid)
    paths.append(tmp_path / "a" / "scan.npz")
    lines = []
    results = analyse_files(paths, tmp_path / "out", jobs=2, figure=False, log=lines.append)
    assert all(not isinstance(r, str) for r in results.values())
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "scan", "scan_2", "scan_npy", "scan_npz"
    ]  # fmt: skip
    assert sum("is also called scan" in line for line in lines) == 3
    with pytest.raises(ValueError, match="listed twice"):
        analyse_files([paths[0], paths[0]], tmp_path / "twice", jobs=1)
    with pytest.raises(ValueError, match="would share"):  # an explicit folder is never changed
        analyse_files([Input(paths[0], out=tmp_path / "x"), Input(paths[1], out=tmp_path / "x")])


def _cuts(lines):
    return next(line for line in lines if "cut(s)" in line)


def test_resume_follows_the_axes_and_the_figure_of_the_current_run(files, tmp_path):
    path = files[0]
    out = tmp_path / "out" / path.stem
    lines = []

    def run(inputs=None, **options):
        lines.clear()
        analyse_files(inputs or [path], tmp_path / "out", jobs=1, resume=True, log=lines.append,
                      **options)  # fmt: skip

    run([Input(path, axes=(0,))])  # one axis, with its figure
    figure = out / "figure.png"
    assert figure.exists()

    # all axes: axis 0 is saved, but the figure that exists shows axis 0 only, so it is drawn again
    run()
    assert "3 cut(s)" in _cuts(lines)
    assert set(json.loads((out / "results.json").read_text())["axes"]) == {"0", "1", "2"}
    drawn = figure.stat().st_mtime_ns

    run()  # nothing changed: parts and figure are reused
    assert "0 cut(s)" in _cuts(lines) and figure.stat().st_mtime_ns == drawn

    run(figure=False)  # no figure wanted: the axes are reused, the old figure is removed
    assert "0 cut(s)" in _cuts(lines) and not figure.exists()

    # a different set of axes reuses what is saved
    run([Input(path, axes=(1,))], figure=False)
    assert "0 cut(s)" in _cuts(lines)
    assert list(json.loads((out / "results.json").read_text())["axes"]) == ["1"]
    (out / "parts" / "axis2.npz").unlink()
    run([Input(path, axes=(1, 2, 0))], figure=False)
    assert "1 cut(s)" in _cuts(lines)


def test_results_of_an_earlier_version_are_not_reused(files, tmp_path):
    """Their stamp recorded the code as code_sha256 and lacks fields that came later; a run must
    not mix results of two versions."""
    out = tmp_path / "out" / files[0].stem
    analyse_files(files[:1], tmp_path / "out", jobs=1, figure=False, log=lambda _: None)

    def as_old_version(stamp):
        stamp["code_sha256"] = stamp.pop("source_sha256")[::-1]
        return stamp

    for part in (out / "parts").glob("axis*.npz"):
        with np.load(part) as data:
            arrays = {key: data[key] for key in data.files}
        meta = json.loads(str(arrays["meta"]))
        meta["stamp"] = as_old_version(meta["stamp"])
        arrays["meta"] = np.array(json.dumps(meta))
        np.savez(part, **arrays)
    lines = []
    analyse_files(files[:1], tmp_path / "out", jobs=1, figure=False, resume=True, log=lines.append)
    assert "3 cut(s)" in _cuts(lines)


def test_stamps_must_match_in_every_field():
    stamp = {"file": "a.npy", "bytes": [10], "source_sha256": "new"}
    assert _same_stamp({"file": "a.npy", "bytes": [10], "source_sha256": "new"}, stamp)
    assert not _same_stamp({"file": "a.npy", "bytes": [10], "code_sha256": "new"}, stamp)
    assert not _same_stamp({"file": "a.npy", "source_sha256": "new"}, stamp)  # a field it lacks
    assert not _same_stamp({"file": "a.npy", "bytes": [11], "source_sha256": "new"}, stamp)
    assert not _same_stamp({"file": "a.npy", "bytes": [10], "source_sha256": "other"}, stamp)


def test_a_failed_axis_keeps_the_finished_ones_in_the_table(files, tmp_path, monkeypatch):
    original = batch._cut

    def cut(sample, axis):
        if axis == 1 and sample.name == "columns.npy":
            raise RuntimeError("out of luck")
        return original(sample, axis)

    monkeypatch.setattr(batch, "_cut", cut)  # jobs=1 runs the tasks in this process
    seen = []
    results = analyse_files(files[:2], tmp_path / "out", jobs=1, figure=False, log=lambda _: None,
                            on_result=lambda path, result: seen.append(path))  # fmt: skip
    columns, block = (results[p] for p in files[:2])
    assert isinstance(columns, str) and columns == "axis 1: RuntimeError: out of luck"
    assert list(columns.finished.axes) == [0, 2]
    assert list(block.axes) == [0, 1, 2] and files[0] in seen
    assert not (tmp_path / "out" / "columns" / "results.json").exists()
    write_table(results, tmp_path / "summary.csv")
    with (tmp_path / "summary.csv").open(encoding="utf-8") as stream:
        rows = [(r["file"], r["axis"], r["error"]) for r in csv.DictReader(stream)]
    assert rows == [
        ("columns.npy", "0", ""), ("columns.npy", "2", ""),
        ("columns.npy", "", "axis 1: RuntimeError: out of luck"),
        ("block.npy", "0", ""), ("block.npy", "1", ""), ("block.npy", "2", ""),
    ]  # fmt: skip


def test_a_stale_figure_is_removed_when_results_are_written_without_one(files, tmp_path):
    out = tmp_path / "out" / files[0].stem
    analyse_files(files[:1], tmp_path / "out", jobs=1, log=lambda _: None)
    assert (out / "figure.png").exists()
    np.save(files[0], ~np.load(files[0]))  # another input: everything is computed again
    analyse_files(files[:1], tmp_path / "out", jobs=1, figure=False, log=lambda _: None)
    assert not (out / "figure.png").exists()


def test_a_long_cut_is_reported_while_it_runs(files, tmp_path, monkeypatch):
    def quickly(tasks, jobs, memory, on_done, **options):
        return parallel.run_tasks(tasks, jobs, memory, on_done, heartbeat_every=0.1, **options)

    lines = []
    analyse_files(files[:1], tmp_path / "quiet", jobs=2, figure=False, log=lines.append)
    assert not any("still running" in line for line in lines)  # a short run stays quiet
    monkeypatch.setattr(batch, "run_tasks", quickly)
    analyse_files(files[:1], tmp_path / "beat", jobs=2, figure=False, log=lines.append)
    beats = [line for line in lines if "still running" in line]
    assert beats and "columns.npy checking (0 min)" in beats[0]


# --- downsampling ------------------------------------------------------------------------------


def _quiet(_):
    pass


def _snapshot(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_downsampled_results_state_the_setup_and_keep_their_own_folders(files, tmp_path):
    out, lines = tmp_path / "out", []
    results = analyse_files(files[:2], out, jobs=1, figure=False, voxel_um=5, downsample_factor=2,
                            downsample_method="majority", log=lines.append)  # fmt: skip
    assert all(not isinstance(r, str) for r in results.values())
    assert sorted(p.name for p in out.iterdir()) == ["block_ds2_majority", "columns_ds2_majority"]
    block = out / "block_ds2_majority"
    data = json.loads((block / "results.json").read_text(encoding="utf-8"))
    assert data["shape"] == [3, 2, 4] and data["original_shape"] == [6, 4, 9]
    assert data["cropped_voxels"] == 6 * 4 * 9 - 6 * 4 * 8  # the last layer of axis 2
    assert data["downsample_factor"] == 2 and data["downsample_method"] == "majority"
    assert data["voxel_size_m"] == pytest.approx(10e-6)
    assert data["original_voxel_size_m"] == pytest.approx(5e-6)
    assert data["solid_fraction"] == data["original_solid_fraction"] == 1.0
    assert data["input"]["downsample_factor"] == 2
    assert data["input"]["downsample_method"] == "majority"
    assert data["axes"]["0"]["cross_section_mm2"] == pytest.approx(2 * 4 * 1e-4)  # 10 um voxels
    summary = (block / "summary.txt").read_text(encoding="utf-8")
    assert "Downsampled by 2 (majority) from 6 x 4 x 9 voxels of 5 um" in summary
    assert "Volume 3 x 2 x 4 voxels, voxel size 10 um" in summary
    note = next(line for line in lines if line.startswith("block.npy: downsampling"))
    assert note == (
        "block.npy: downsampling by 2 (majority): 6 x 4 x 9 -> 3 x 2 x 4 voxels, voxel size 5 -> "
        "10 um; the trailing voxels are cropped (1 layer of axis 2)"
    )
    assert "cropped" not in next(line for line in lines if line.startswith("columns.npy: down"))

    # full resolution next to it: other folders, and the downsampled results stay as they were
    names = ("block_ds2_majority", "columns_ds2_majority")
    before = {name: _snapshot(out / name) for name in names}
    analyse_files(files[:2], out, jobs=1, figure=False, log=_quiet)
    assert sorted(p.name for p in out.iterdir()) == [
        "block", "block_ds2_majority", "columns", "columns_ds2_majority"
    ]  # fmt: skip
    assert before == {name: _snapshot(out / name) for name in names}
    full = json.loads((out / "block" / "results.json").read_text(encoding="utf-8"))
    assert full["downsample_factor"] == 1 and full["downsample_method"] == "none"
    assert full["shape"] == [6, 4, 9] and "original_shape" not in full


def test_downsampled_results_agree_with_min_cut_after_the_inversion(files, tmp_path):
    options = {"downsample_factor": 2, "downsample_method": "decimate"}
    path = files[2]
    np.save(path, ~np.load(path))  # the file marks void
    (result,) = analyse_files([path], tmp_path, jobs=1, figure=False, invert=True, log=_quiet,
                              **options).values()  # fmt: skip
    direct = min_cut(~np.load(path), **options)
    assert result.shape == direct.shape == (12, 10, 8)
    assert result.solid_fraction == direct.solid_fraction
    assert result.downsampling == direct.downsampling
    for axis, r in result.axes.items():
        assert r.cost == direct[axis].cost and list(r.bond_costs) == list(direct[axis].bond_costs)


def test_downsampled_results_with_a_figure(files, tmp_path):
    analyse_files(files[:1], tmp_path, jobs=1, downsample_factor=2, downsample_method="majority",
                  log=_quiet)  # fmt: skip
    folder = tmp_path / "columns_ds2_majority"
    assert (folder / "figure.png").exists()
    assert not list((folder / "parts").glob("labels*"))


def test_a_folder_with_results_of_another_setup_is_refused(files, tmp_path):
    folder = tmp_path / "mine"
    lines = []

    def run(**options):
        lines.clear()
        analyse_files([Input(files[0], out=folder)], tmp_path / "out", jobs=1, figure=False,
                      log=lines.append, **options)  # fmt: skip

    ds2 = {"downsample_factor": 2, "downsample_method": "majority"}
    run()
    saved = _snapshot(folder)
    with pytest.raises(ValueError, match=r"holds results of full resolution, but this run uses "
                       r"downsampling by 2 \(majority\); they would be overwritten"):  # fmt: skip
        run(**ds2)
    with pytest.raises(ValueError, match="holds results of full resolution"):
        run(resume=True, **ds2)  # --resume is no reason to mix them
    assert _snapshot(folder) == saved and not lines
    run()  # the same setup is fine

    shutil.rmtree(folder)
    run(**ds2)
    saved = _snapshot(folder)
    other = ({}, {**ds2, "downsample_factor": 4}, {**ds2, "downsample_method": "decimate"})
    for options in other:
        with pytest.raises(ValueError, match=r"holds results of downsampling by 2 \(majority\)"):
            run(**options)
    assert _snapshot(folder) == saved
    run(resume=True, **ds2)
    assert "0 cut(s)" in _cuts(lines)  # the same setup reuses its parts

    (folder / "results.json").unlink()  # a stopped run: parts only
    with pytest.raises(ValueError, match="holds results of downsampling by 2"):
        run()


def _as_old_version(folder):
    """Results as earlier versions wrote them: a stamp without the downsampling setup."""
    keys = ("downsample_factor", "downsample_method")
    for part in (folder / "parts").glob("axis*.npz"):
        with np.load(part) as data:
            arrays = {key: data[key] for key in data.files}
        meta = json.loads(str(arrays["meta"]))
        for key in keys:
            del meta["stamp"][key]
        arrays["meta"] = np.array(json.dumps(meta))
        np.savez(part, **arrays)
    data = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    for key in keys:
        del data["input"][key]
    (folder / "results.json").write_text(json.dumps(data), encoding="utf-8")


def test_results_of_an_earlier_version_count_as_full_resolution(files, tmp_path):
    folder, lines = tmp_path / "old", []
    inputs = [Input(files[0], out=folder)]
    analyse_files(inputs, tmp_path, jobs=1, figure=False, log=_quiet)
    _as_old_version(folder)
    with pytest.raises(ValueError, match="holds results of full resolution"):
        analyse_files(inputs, tmp_path, jobs=1, figure=False, resume=True, log=_quiet,
                      downsample_factor=2, downsample_method="majority")  # fmt: skip
    analyse_files(inputs, tmp_path, jobs=1, figure=False, resume=True, log=lines.append)
    assert "3 cut(s)" in _cuts(lines)  # a full-resolution run computes them again


def test_saved_parts_are_reused_only_for_the_same_setup(files, tmp_path):
    analyse_files([Input(files[0], out=tmp_path / "full")], tmp_path, jobs=1, figure=False,
                  log=_quiet)  # fmt: skip

    def planned_with_the_parts_of_the_full_run(name, factor, method):
        (sample,) = batch._plan([Input(files[0], out=tmp_path / name)], tmp_path, None, None, False,
                                factor, method, False, _quiet)  # fmt: skip
        shutil.copytree(tmp_path / "full" / "parts", tmp_path / name / "parts")
        return sample

    full = planned_with_the_parts_of_the_full_run("again", 1, "none")
    assert all(batch._part_ok(full, axis) for axis in full.axes)
    reduced = planned_with_the_parts_of_the_full_run("reduced", 2, "majority")
    assert not any(batch._part_ok(reduced, axis) for axis in reduced.axes)


def test_stamps_of_downsampled_runs_need_the_same_setup():
    old = {"file": "a.npy", "code_sha256": "x"}  # an earlier version: no setup, no downsampling
    full = {"file": "a.npy", "downsample_factor": 1, "downsample_method": "none"}
    ds2 = {"file": "a.npy", "downsample_factor": 2, "downsample_method": "majority"}
    assert _same_stamp(ds2, ds2) and _same_stamp(full, full)
    assert not _same_stamp(old, full) and not _same_stamp(old, ds2)
    assert not _same_stamp(full, ds2) and not _same_stamp(ds2, full)
    assert not _same_stamp({**ds2, "downsample_factor": 4}, ds2)
    assert not _same_stamp({**ds2, "downsample_method": "decimate"}, ds2)


def test_the_table_states_the_downsampling(files, tmp_path):
    def table(name, **options):
        results = analyse_files(files[:2], tmp_path / name, jobs=1, figure=False, log=_quiet,
                                **options)  # fmt: skip
        write_table(results, tmp_path / f"{name}.csv")
        with (tmp_path / f"{name}.csv").open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    rows = table("ds", downsample_factor=2, downsample_method="decimate")
    assert {(r["downsample_factor"], r["downsample_method"]) for r in rows} == {("2", "decimate")}
    assert {r["file"]: r["cropped_voxels"] for r in rows} == {"columns.npy": "0", "block.npy": "24"}
    assert all(float(r["solid_fraction_original"]) > 0 for r in rows)
    assert list(rows[0])[:5] == ["file", "axis", "downsample_factor", "downsample_method",
                                 "solid_fraction"]  # fmt: skip

    rows = table("full")
    assert {(r["downsample_factor"], r["downsample_method"]) for r in rows} == {("1", "none")}
    assert "cropped_voxels" not in rows[0] and "solid_fraction_original" not in rows[0]


def test_downsampling_that_leaves_an_axis_too_thin(files, tmp_path):
    options = {"jobs": 1, "figure": False, "log": _quiet, "downsample_method": "majority"}
    with pytest.raises(
        ValueError,
        match=r"columns.npy: the downsample factor 5 is larger than axis 1 [(]4 voxels[)]",
    ):
        analyse_files(files[:2], tmp_path, downsample_factor=5, **options)
    with pytest.raises(ValueError, match="axis 1 has 1 slice after downsampling by 4"):
        analyse_files([Input(files[1], axes=(1,))], tmp_path, downsample_factor=4, **options)
    lines = []
    options["log"] = lines.append
    analyse_files([files[1]], tmp_path, downsample_factor=3, **options)  # 6 x 4 x 9 -> 2 x 1 x 3
    skipped = "axis 1 is skipped: it is only one voxel thick after downsampling by 3"
    assert any(skipped in line for line in lines)


def test_downsampling_options_are_checked_before_anything_is_computed(files, tmp_path):
    for options in ({"downsample_factor": 2}, {"downsample_method": "majority"},
                    {"downsample_factor": 2, "downsample_method": "mean"}):  # fmt: skip
        with pytest.raises(ValueError, match="downsample"):
            analyse_files(files, tmp_path / "out", **options)
    assert not (tmp_path / "out").exists()


def test_the_memory_estimates_cover_the_fixed_overheads_and_the_measured_figure_task():
    n = 10**9
    # a review measured the figure task at 25 B per voxel for 3 axes + 0.64 GB fixed, and the cut
    # tasks 0.15-0.4 GB above the per-voxel estimate
    assert finish_memory(n, 3, True) == 25 * n + 640 * 10**6
    assert finish_memory(n, 1, True) == 15 * n + 640 * 10**6
    assert finish_memory(n, 3, False) == batch.SMALL_TASK + 300 * 10**6
    assert cut_memory(0, False) == 300 * 10**6
    assert cut_memory(n, False) == 32 * n + 300 * 10**6
    assert cut_memory(n, True) == 37 * n + 300 * 10**6


def test_the_memory_estimates_cover_reading_the_full_volume_and_cutting_the_reduced_one():
    n = 10**9
    # factor 2: the cut of the eighth dominates; factor 4: reading the whole file does
    assert cut_memory(n, False, 2) == 32 * (n // 8) + 300 * 10**6
    assert cut_memory(n, False, 4) == 3 * n + 3 * (n // 64) + 300 * 10**6
    assert finish_memory(n, 3, True, 2) == 3 * n + (3 + 15) * (n // 8) + 300 * 10**6
    assert finish_memory(n, 3, True, 8) == 3 * n + (3 + 15) * (n // 512) + 300 * 10**6
    assert finish_memory(n, 3, False, 4) == finish_memory(n, 3, False)
    assert cut_memory(n, False, 2) < cut_memory(n, False) and cut_memory(n, False, 4) > 3 * n


def test_tasks_are_planned_with_the_memory_of_the_downsampled_run(files, tmp_path):
    (sample,) = batch._plan([files[2]], tmp_path, None, None, False, 4, "decimate", True, _quiet)
    n = sample.info.n_voxels
    assert batch._cut_task(sample, 0).memory == cut_memory(n, True, 4)
    assert batch._finish_task(sample).memory == finish_memory(n, 3, True, 4)
    assert batch._check_task(sample).memory == 3 * n + batch.SMALL_TASK  # reads the whole file
    assert sample.shape == (6, 5, 4)


def test_files_run_in_order_of_their_size_on_disk(files, tmp_path):
    samples = batch._plan(files, tmp_path, None, None, False, 1, batch.NONE, False, _quiet)
    for sample in samples:
        size = sum(p.stat().st_size for p in sample.info.data_files)
        tasks = [batch._check_task(sample), batch._cut_task(sample, 0), batch._finish_task(sample)]
        assert [t.size for t in tasks] == [size] * 3


def test_the_log_says_where_the_default_memory_budget_comes_from(files, tmp_path, monkeypatch):
    lines = []

    def run(**options):
        lines.clear()
        analyse_files(
            files[:1], tmp_path / "out", jobs=1, figure=False, log=lines.append, **options
        )

    monkeypatch.setattr(batch, "default_memory", lambda: (50 * 10**9, "90 % of 55.6 GB available"))
    run()
    assert "within 50.0 GB of memory (90 % of 55.6 GB available)" in _cuts(lines)
    run(memory=2 * 10**9)  # given: nothing to explain
    assert _cuts(lines).endswith("within 2.0 GB of memory")
    monkeypatch.setattr(batch, "default_memory", lambda: (None, ""))
    run()
    assert _cuts(lines).endswith("no memory limit")
