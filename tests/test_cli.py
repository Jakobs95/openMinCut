"""The `openmincut` command: demo, analyse and validate, end to end in temporary folders."""

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from openmincut import synthetic as syn
from openmincut.cli import _volumes_current, main
from openmincut.weights import KAPPA

# Columns of 2 x 2 and 1 x 3 voxels along axis 0, cross-section 4 x 8
COSTS = [652, 333]  # P(2, 2), P(1, 3)
CROSS_SECTION = 4 * 8


@pytest.fixture
def sample(tmp_path):
    case = syn.columns(8, [(2, 2), (1, 3)])
    assert case.solid.shape == (8, 4, 8) and list(case.bond_costs) == COSTS
    path = tmp_path / "sample.npy"
    np.save(path, case.solid.astype(np.uint8) * 255)  # 0 / 255, as image readers often give
    return path


def test_help_lists_the_commands(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    for command in ("demo", "analyse", "validate"):
        assert f"openmincut {command}" in text


def test_analyse_without_physical_inputs(sample, tmp_path):
    out = tmp_path / "out"
    assert main(["analyse", str(sample), "--out", str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {
        "summary.txt", "results.json", "bonds.csv", "figure.png", "parts"
    }  # fmt: skip
    assert {p.name for p in (out / "parts").iterdir()} == {"axis0.npz", "axis1.npz", "axis2.npz"}
    units = (out / "summary.txt").read_text(encoding="utf-8").splitlines()[3]
    assert units.split() == ["[px]", "[%]", "[px2]", "[<1", "px2]", "[px2]", "[px2]"]
    a0 = json.loads((out / "results.json").read_text(encoding="utf-8"))["axes"]["0"]
    assert a0["cost_units"] == sum(COSTS) and a0["cross_section_px2"] == CROSS_SECTION
    assert a0["cut_fraction"] == pytest.approx(KAPPA * sum(COSTS) / CROSS_SECTION, rel=1e-12)
    assert "area_mm2" not in a0 and "min_cut_density_kg_m3" not in a0
    with (out / "bonds.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["axis", "bond", "percent_of_cross_section", "area_px2", "small"]
    # P(2, 2) = 652 units = 1.89 px²; P(1, 3) = 333 units = 0.97 px², smaller than a voxel face
    assert [(r["axis"], r["bond"], r["small"]) for r in rows] == [("0", "1", "0"), ("0", "2", "1")]
    assert a0["n_small_bonds"] == 1
    for row, cost in zip(rows, COSTS, strict=True):
        percent = 100 * KAPPA * cost / CROSS_SECTION
        assert float(row["percent_of_cross_section"]) == pytest.approx(percent, rel=1e-5)
        assert float(row["area_px2"]) == pytest.approx(KAPPA * cost, rel=1e-5)


def test_analyse_with_voxel_size_and_density(sample, tmp_path):
    out = tmp_path / "out"
    args = ["analyse", str(sample), "--voxel-um", "10", "--solid-density", "917"]
    assert main([*args, "--no-figure", "--out", str(out)]) == 0
    assert not (out / "figure.png").exists()
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert results["voxel_size_m"] == pytest.approx(10e-6) and results["solid_density_kg_m3"] == 917
    a0 = results["axes"]["0"]
    mm2_per_px2 = 1e-4  # (10 um)² in mm²
    assert a0["area_mm2"] == pytest.approx(KAPPA * sum(COSTS) * mm2_per_px2, rel=1e-12)
    assert a0["cross_section_mm2"] == pytest.approx(CROSS_SECTION * mm2_per_px2, rel=1e-12)
    assert a0["bonds_per_mm2"] == pytest.approx(2 / (CROSS_SECTION * mm2_per_px2), rel=1e-12)
    density = 917 * KAPPA * sum(COSTS) / CROSS_SECTION
    assert a0["min_cut_density_kg_m3"] == pytest.approx(density, rel=1e-12)
    with (out / "bonds.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row, cost in zip(rows, COSTS, strict=True):
        assert float(row["area_mm2"]) == pytest.approx(KAPPA * cost * mm2_per_px2, rel=1e-5)
    summary = (out / "summary.txt").read_text(encoding="utf-8")
    assert "[mm2]" in summary and "[kg/m3]" in summary


def test_analyse_a_box_with_three_different_sides(tmp_path):
    """A full 6 x 4 x 9 block: along each axis, the cut is the cross-section of the other two."""
    np.save(tmp_path / "block.npy", syn.full_block(6, 4, 9).solid)
    out = tmp_path / "out"
    assert main(["analyse", str(tmp_path / "block.npy"), "--out", str(out)]) == 0
    assert (out / "figure.png").exists()
    axes = json.loads((out / "results.json").read_text(encoding="utf-8"))["axes"]
    for axis, (a, b) in {"0": (4, 9), "1": (6, 9), "2": (6, 4)}.items():
        assert axes[axis]["cross_section_shape"] == [a, b]
        assert axes[axis]["cost_units"] == syn.prism_cost(a, b)
        fraction = KAPPA * syn.prism_cost(a, b) / (a * b)
        assert axes[axis]["cut_fraction"] == pytest.approx(fraction, rel=1e-12)


def test_analyse_skips_axes_one_voxel_thick(tmp_path, capsys):
    wall = np.zeros((6, 1, 8), dtype=bool)
    wall[:, 0, 2:6] = True
    np.save(tmp_path / "wall.npy", wall)
    out = tmp_path / "out"
    assert main(["analyse", str(tmp_path / "wall.npy"), "--out", str(out)]) == 0
    assert "axis 1 is skipped" in capsys.readouterr().out
    axes = json.loads((out / "results.json").read_text(encoding="utf-8"))["axes"]
    assert list(axes) == ["0", "2"] and axes["0"]["cost_units"] == syn.prism_cost(1, 4)
    with pytest.raises(SystemExit, match="at least 2"):
        main(["analyse", str(tmp_path / "wall.npy"), "--axes", "1", "--out", str(out)])


def test_analyse_npz_inverted_single_axis(tmp_path):
    case = syn.columns(8, [(2, 2)])
    np.savez(tmp_path / "void.npz", volume=~case.solid)  # marks void, not solid
    out = tmp_path / "out"
    args = ["analyze", str(tmp_path / "void.npz"), "--invert", "--axes", "0", "--no-figure"]
    assert main([*args, "--out", str(out)]) == 0
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert list(results["axes"]) == ["0"] and results["axes"]["0"]["cost_units"] == case.cost


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda p: np.save(p / "flat.npy", np.ones((4, 4), dtype=bool)), "3D volume"),
        (lambda p: np.save(p / "nan.npy", np.full((4, 4, 4), np.nan)), "NaN"),
        (lambda p: np.save(p / "thin.npy", np.ones((1, 4, 4), dtype=bool)), "at least 2"),
        (lambda p: (p / "stack.tif").write_bytes(b"II*\x00"), "tifffile"),
        (lambda p: (p / "stack.npy").write_bytes(b"II*\x00"), "not a numpy array file"),
    ],
)
def test_analyse_rejects_bad_input_with_a_message(tmp_path, make, message):
    make(tmp_path)
    (path,) = tmp_path.iterdir()
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match=message):
        main(["analyse", str(path), "--axes", "0", "--out", str(out)])
    assert not out.exists()  # nothing is written for bad input


def test_analyse_rejects_bad_options(sample, tmp_path):
    with pytest.raises(SystemExit, match="does not exist"):
        main(["analyse", str(tmp_path / "missing.npy")])
    for option in (["--voxel-um", "0"], ["--voxel-um", "-10"], ["--solid-density", "0"]):
        with pytest.raises(SystemExit, match="positive"):
            main(["analyse", str(sample), *option])


def test_validate_reuses_the_volumes(tmp_path, capsys, monkeypatch):
    """The figures are covered by tests/test_validation.py."""
    monkeypatch.chdir(tmp_path)
    assert main(["validate", "--size", "16", "--no-figures"]) == 0
    first = capsys.readouterr().out
    assert "38/38 checks passed" in first and "Wrote the test volumes" in first
    out = tmp_path / "results" / "validation"
    assert (out / "report.md").exists() and not (out / "figures").exists()
    assert not (tmp_path / "data").exists()
    assert main(["validate", "--dir", str(out), "--size", "16", "--no-figures"]) == 0
    assert "Wrote" not in capsys.readouterr().out


def test_validate_rewrites_an_outdated_manifest(tmp_path, capsys):
    (tmp_path / "manifest.json").write_text(json.dumps({"size": 16, "cases": []}), "utf-8")
    assert main(["validate", "--dir", str(tmp_path), "--size", "16", "--no-figures"]) == 0
    assert "Wrote the test volumes" in capsys.readouterr().out


def test_validate_needs_a_manifest_with_all_its_volumes(tmp_path):
    from openmincut.validation import MANIFEST_FORMAT, generate

    generate(tmp_path, 16)
    assert _volumes_current(tmp_path, 16) and not _volumes_current(tmp_path, 32)
    (tmp_path / "manifest.json").rename(tmp_path / "saved.json")
    assert not _volumes_current(tmp_path, 16)
    manifest = tmp_path / "manifest.json"
    cases = [{"files": {"npy": "missing.npy"}}]
    for text in ("", "{broken", "[]", "null", '{"size": 16}', '{"size": 16, "cases": 5}',
                 json.dumps({"size": 16, "format": MANIFEST_FORMAT, "cases": [{}]}),
                 json.dumps({"size": 16, "format": MANIFEST_FORMAT, "cases": cases})):  # fmt: skip
        manifest.write_text(text, encoding="utf-8")
        assert not _volumes_current(tmp_path, 16), text
    (tmp_path / "saved.json").replace(manifest)
    assert _volumes_current(tmp_path, 16)
    next(tmp_path.glob("*.npy")).unlink()  # a volume is gone
    assert not _volumes_current(tmp_path, 16)


def test_validate_writes_everything_again_instead_of_failing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("openmincut.validation.run", lambda *args, **kwargs: True)
    args = ["validate", "--dir", str(tmp_path), "--size", "16", "--no-figures"]
    for broken in ("{broken", "[]"):
        (tmp_path / "manifest.json").write_text(broken, encoding="utf-8")
        assert main(args) == 0
        assert "Wrote the test volumes" in capsys.readouterr().out
    next(tmp_path.glob("*.npy")).unlink()
    assert main(args) == 0 and "Wrote the test volumes" in capsys.readouterr().out
    assert main(args) == 0 and "Wrote" not in capsys.readouterr().out  # now it is complete


def test_validate_rejects_a_bad_size(tmp_path):
    with pytest.raises(SystemExit, match="even"):
        main(["validate", "--dir", str(tmp_path / "v"), "--size", "15"])
    assert not (tmp_path / "v").exists()


def test_validate_generate_only(tmp_path):
    assert main(["validate", "--dir", str(tmp_path), "--size", "16", "--generate-only"]) == 0
    assert (tmp_path / "manifest.json").exists() and not (tmp_path / "report.md").exists()


def test_demo(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path), "--size", "16"]) == 0
    names = {p.name for p in tmp_path.iterdir()}
    samples = ("grains", "foam", "fibres")
    assert names == {"overview.png"} | {f"{s}.{ext}" for s in samples for ext in ("png", "npy")}
    printed = capsys.readouterr().out
    assert "=== fibres" in printed and "openmincut analyse" in printed
    assert np.load(tmp_path / "grains.npy").shape == (16, 16, 16)


@pytest.mark.parametrize("memory", ["inf", "-inf", "nan", "1e999", "0", "-5", "lots"])
def test_memory_must_be_a_positive_finite_number(sample, tmp_path, capsys, memory):
    with pytest.raises(SystemExit) as stop:
        main(["analyse", str(sample), f"--memory={memory}", "--out", str(tmp_path / "out")])
    assert stop.value.code == 2  # a usage error, not an OverflowError
    assert "argument --memory: expected a positive, finite number of GB" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("size", ["0", "-1", "15", "1.5", "big"])
def test_the_demo_size_must_be_sensible(tmp_path, capsys, size):
    with pytest.raises(SystemExit) as stop:
        main(["demo", "--out", str(tmp_path / "out"), f"--size={size}"])
    assert stop.value.code == 2
    assert "argument --size: expected a whole number of at least 16" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_axes_must_come_after_the_file_names_or_be_ended_by_a_double_dash(sample, tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["analyse", "--axes", "0", str(sample), "--out", str(tmp_path / "out")])
    assert stop.value.code == 2 and "argument --axes: invalid int value" in capsys.readouterr().err
    out = tmp_path / "out"
    assert (
        main(["analyse", "--axes", "0", "--no-figure", "--out", str(out), "--", str(sample)]) == 0
    )
    assert list(json.loads((out / "results.json").read_text(encoding="utf-8"))["axes"]) == ["0"]
    for command, advice in (
        (["--help"], "--axes 0 2 only these axes (file names first"),
        (["analyse", "--help"], "Give the file names before --axes, or end the axes with --"),
    ):  # both tell how to write it
        with pytest.raises(SystemExit):
            main(command)
        assert advice in " ".join(capsys.readouterr().out.split())


def test_warnings_of_the_library_are_plain_messages(sample, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["analyse", str(sample), "--solid-density", "0.917", "--no-figure",
                 "--out", str(out)]) == 0  # fmt: skip
    streams = capsys.readouterr()
    assert streams.err.splitlines() == [
        "warning: solid_density is in kg/m³ (ice: 917); 0.917 looks like g/cm³."
    ]  # no file name and source line of the library call


# --- downsampling ------------------------------------------------------------------------------

DS2 = ["--downsample", "2", "--downsample-method", "majority"]


@pytest.fixture
def fine(tmp_path):
    """The volume of ``sample`` with every voxel repeated 2 x 2 x 2 times: a reduction by 2 gives
    that volume back, so its cuts are known (COSTS)."""
    solid = syn.columns(8, [(2, 2), (1, 3)]).solid.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    assert solid.shape == (16, 8, 16)
    path = tmp_path / "fine.npy"
    np.save(path, solid.astype(np.uint8) * 255)
    return path


def _files(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_a_downsampled_analysis_has_its_own_folder_and_states_the_setup(
    fine, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    assert main(["analyse", str(fine), *DS2, "--voxel-um", "5"]) == 0
    printed = capsys.readouterr().out
    folder = tmp_path / "results" / "fine_ds2_majority"
    assert [p.name for p in (tmp_path / "results").iterdir()] == ["fine_ds2_majority"]
    assert f"Written to {Path('results') / 'fine_ds2_majority'}:" in printed
    assert "fine.npy: downsampling by 2 (majority): 16 x 8 x 16 -> 8 x 4 x 8 voxels" in printed
    assert "voxel size 5 -> 10 um" in printed and "cropped" not in printed
    assert (folder / "figure.png").exists()

    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    assert results["shape"] == [8, 4, 8] and results["original_shape"] == [16, 8, 16]
    assert results["downsample_factor"] == 2 and results["downsample_method"] == "majority"
    assert results["cropped_voxels"] == 0
    assert results["voxel_size_m"] == pytest.approx(10e-6)
    assert results["original_voxel_size_m"] == pytest.approx(5e-6)
    a0 = results["axes"]["0"]  # the cut of the reduced volume, in 10 um voxels
    assert a0["cost_units"] == sum(COSTS) and a0["cross_section_px2"] == CROSS_SECTION
    assert a0["area_mm2"] == pytest.approx(KAPPA * sum(COSTS) * 1e-4, rel=1e-12)
    assert results["input"]["downsample_factor"] == 2  # the stamp of --resume
    summary = (folder / "summary.txt").read_text(encoding="utf-8")
    assert "Volume 8 x 4 x 8 voxels, voxel size 10 um" in summary
    assert "Downsampled by 2 (majority) from 16 x 8 x 16 voxels of 5 um" in summary
    assert "Downsampled" in printed  # the summary that is printed

    # a full-resolution run does not touch it, and the other way round
    before = _files(folder)
    assert main(["analyse", str(fine), "--voxel-um", "5", "--no-figure"]) == 0
    assert sorted(p.name for p in (tmp_path / "results").iterdir()) == ["fine", "fine_ds2_majority"]
    assert _files(folder) == before
    full = json.loads((tmp_path / "results" / "fine" / "results.json").read_text(encoding="utf-8"))
    assert full["shape"] == [16, 8, 16] and full["downsample_factor"] == 1
    assert full["downsample_method"] == "none" and "original_shape" not in full
    capsys.readouterr()
    assert main(["analyse", str(fine), *DS2, "--voxel-um", "5", "--resume", "--no-figure"]) == 0
    assert "0 cut(s)" in capsys.readouterr().out  # the parts of the same setup are reused


def test_several_downsampled_files_have_their_own_summary_table(
    fine, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    for name in ("a", "b"):
        shutil.copy(fine, data / f"{name}.npy")
    assert main(["analyse", "data", *DS2, "--no-figure"]) == 0
    assert (
        "all numbers in " + str(Path("results") / "summary_ds2_majority.csv")
        in capsys.readouterr().out
    )
    results = tmp_path / "results"
    assert sorted(p.name for p in results.iterdir()) == [
        "a_ds2_majority", "b_ds2_majority", "summary_ds2_majority.csv"
    ]  # fmt: skip
    ds_table = (results / "summary_ds2_majority.csv").read_bytes()
    with (results / "summary_ds2_majority.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {(r["downsample_factor"], r["downsample_method"]) for r in rows} == {("2", "majority")}
    assert {r["cropped_voxels"] for r in rows} == {"0"}

    assert main(["analyse", "data", "--no-figure"]) == 0
    assert sorted(p.name for p in results.iterdir()) == [
        "a", "a_ds2_majority", "b", "b_ds2_majority", "summary.csv", "summary_ds2_majority.csv"
    ]  # fmt: skip
    assert (results / "summary_ds2_majority.csv").read_bytes() == ds_table
    with (results / "summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {(r["downsample_factor"], r["downsample_method"]) for r in rows} == {("1", "none")}


def test_an_output_folder_with_results_of_another_setup_is_refused(fine, tmp_path):
    out = tmp_path / "out"
    assert main(["analyse", str(fine), "--no-figure", "--out", str(out)]) == 0
    saved = _files(out)
    with pytest.raises(SystemExit, match=r"holds results of full resolution, but this run uses "
                       r"downsampling by 2 [(]majority[)]"):  # fmt: skip
        main(["analyse", str(fine), *DS2, "--no-figure", "--out", str(out)])
    assert _files(out) == saved

    other = tmp_path / "other"  # and the other way round
    assert main(["analyse", str(fine), *DS2, "--no-figure", "--out", str(other)]) == 0
    saved = _files(other)
    with pytest.raises(SystemExit, match=r"holds results of downsampling by 2 [(]majority[)]"):
        main(["analyse", str(fine), "--no-figure", "--out", str(other), "--resume"])
    with pytest.raises(SystemExit, match=r"holds results of downsampling by 2 [(]majority[)]"):
        main(["analyse", str(fine), "--downsample", "4", "--downsample-method", "majority",
              "--no-figure", "--out", str(other)])  # fmt: skip
    assert _files(other) == saved
    assert main(["analyse", str(fine), *DS2, "--no-figure", "--out", str(other), "--resume"]) == 0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--downsample", "2"], "needs a downsample method: 'majority'"),
        (["--downsample-method", "decimate"], "needs a downsample factor"),
        (["--downsample", "0", "--downsample-method", "majority"], "expected a whole number"),
        (["--downsample", "1.5", "--downsample-method", "majority"], "expected a whole number"),
        (["--downsample", "2", "--downsample-method", "mean"], "invalid choice: 'mean'"),
    ],
)
def test_downsample_and_its_method_belong_together(sample, tmp_path, capsys, options, message):
    with pytest.raises(SystemExit) as stop:
        main(["analyse", str(sample), *options, "--out", str(tmp_path / "out")])
    assert stop.value.code == 2  # a usage error
    error = capsys.readouterr().err
    assert "openmincut analyse: error:" in error and message in error
    assert not (tmp_path / "out").exists()


def test_a_factor_of_one_is_no_downsampling(sample, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["analyse", str(sample), "--downsample", "1", "--no-figure"]) == 0
    results = json.loads((tmp_path / "results" / "sample" / "results.json").read_text("utf-8"))
    assert results["downsample_factor"] == 1 and results["downsample_method"] == "none"
    assert main(["analyse", str(sample), "--downsample", "1", "--downsample-method", "decimate",
                 "--no-figure"]) == 0  # fmt: skip
    assert [p.name for p in (tmp_path / "results").iterdir()] == ["sample"]


def test_the_help_describes_downsampling_and_the_memory_default(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "--downsample 2 --downsample-method majority" in text
    with pytest.raises(SystemExit):
        main(["analyse", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "--downsample N" in text and "--downsample-method {majority,decimate}" in text
    assert "Needs --downsample-method" in text and "_ds2_majority" in text
    assert "(default: 90% of the memory that is available when the run starts)" in text
    assert "refused if it holds results of another downsampling setup" in text
