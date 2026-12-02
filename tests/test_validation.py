"""The validation set (openmincut validate): its expected values against independent oracles, and
the generate / run round trip (docs/VERIFICATION.md, section 7)."""

import json

import numpy as np
import pytest

from openmincut import api, min_cut, plotting, validation, weights
from openmincut import synthetic as syn
from openmincut.bonds import find_bonds
from openmincut.validation import DEFAULT_SIZE, box_shape, generate, run, validation_cases

from .oracles import networkx_oracle, pymaxflow_cost

SMALL = validation_cases(16)
DEFAULT = validation_cases(DEFAULT_SIZE)


def axis_cases(cases):
    return [
        pytest.param(case, axis, expected, id=f"{case.id}-{case.name}-axis{axis}")
        for case in cases
        for axis, expected in case.expected.items()
    ]


N_CASES, N_CHECKS = 16, 38


def test_unique_cases():
    assert len(SMALL) == N_CASES
    assert len({c.id for c in SMALL}) == len({c.name for c in SMALL}) == N_CASES
    assert sum(len(c.expected) for c in SMALL) == N_CHECKS


def test_some_cuts_lie_inside_the_sample():
    """V08, V09 and V13-V16: the reported cut is away from slice 0 (and V15 near the top)."""
    lowest = {}
    for case in validation_cases(32):
        r = min_cut(case.solid, axes=(0,), keep_labels=True)[0]
        rows = np.flatnonzero(np.any(r.bond_labels > 0, axis=(1, 2)))
        lowest[case.name] = rows.min() / case.solid.shape[0] if rows.size else None
    for name in ("necks", "series", "weak-layer", "hourglass", "graded", "staircase"):
        assert lowest[name] > 0.1, name
    assert lowest["graded"] > 0.6 and lowest["series"] > 0.5


# Default-size (64) expectations: shape and (cost, bonds of S_min) per axis.
# These constants pin the results independently of the generators' weight calculations.
# By hand: V02 axis 0 = P(48, 40)
# = 63 * 1920 + 72 * (48 * 39 + 47 * 40) + 112 * 47 * 39 = 596400; V10 = 63 + 36 + 28.
BOX = (64, 48, 40)
DOCUMENTED = {
    "V01": (BOX, {0: (0, 0), 1: (0, 0), 2: (0, 0)}),
    "V02": (BOX, {0: (596400, 1), 1: (797616, 1), 2: (959472, 1)}),
    "V03": (BOX, {0: (135072, 1), 1: (180576, 1), 2: (217152, 1)}),
    "V04": (BOX, {0: (0, 0), 1: (355104, 10), 2: (427152, 10)}),
    "V05": (BOX, {0: (37285, 20), 1: (0, 0), 2: (0, 0)}),
    "V06": (BOX, {0: (19560, 30), 1: (26080, 40), 2: (31296, 48)}),
    "V07": (BOX, {0: (103135, 9), 1: (0, 0), 2: (0, 0)}),
    "V08": ((64, 8, 40), {0: (24909, 8)}),
    "V09": ((21, 6, 17), {0: (7488, 2)}),
    "V10": ((64, 64, 64), {0: (127, 3), 1: (64, 2), 2: (28, 1)}),
    "V11": ((13, 12, 12), {0: (252, 4)}),
    "V12": ((64, 10, 11), {0: (16576, 1), 1: (0, 0), 2: (0, 0)}),
    "V13": (BOX, {0: (11799, 6)}),
    "V14": (BOX, {0: (3744, 1), 1: (0, 0), 2: (0, 0)}),
    "V15": ((62, 48, 40), {0: (6527, 5)}),
    "V16": ((64, 12, 45), {0: (14976, 4), 1: (0, 0), 2: (0, 0)}),
}


# Bond costs written out by hand for V10: three one-voxel chains that cross the cube through face
# (63), edge (36) and corner (28) edges. Axis 0 cuts all three, axis 1 the two diagonal ones and
# axis 2 only the body-diagonal one.
DOCUMENTED_BONDS = {
    ("V10", 0): (63, 36, 28),
    ("V10", 1): (36, 28),
    ("V10", 2): (28,),
}


def test_expected_values_at_default_size_are_the_documented_ones():
    computed = {
        case.id: (
            case.solid.shape,
            {axis: (e.cost, len(e.bond_costs)) for axis, e in case.expected.items()},
        )
        for case in DEFAULT
    }
    assert computed == DOCUMENTED
    for (case_id, axis), bonds in DOCUMENTED_BONDS.items():
        case = next(c for c in DEFAULT if c.id == case_id)
        assert case.expected[axis].bond_costs == bonds
    v11 = next(c for c in DEFAULT if c.id == "V11")
    assert len(v11.expected[0].bond_costs_max) == 9  # the flagged tie: 4 necks vs 9 contacts


def test_volumes_are_boxes_with_different_sides():
    """Only V10 is a cube (its diagonal chains need equal sides)."""
    for size in (16, 32, DEFAULT_SIZE):
        assert box_shape(size) == (size, 3 * size // 4 // 2 * 2, 5 * size // 8 // 2 * 2)
        cubes = [c.id for c in validation_cases(size) if len(set(c.solid.shape)) == 1]
        assert cubes == ["V10"]
    n0, n1, n2 = box_shape(DEFAULT_SIZE)
    assert n0 != n1 != n2 != n0


@pytest.mark.parametrize(("case", "axis", "expected"), axis_cases(SMALL))
def test_expected_values_match_networkx(case, axis, expected):
    solid = np.moveaxis(case.solid, axis, 0)
    cost, _, s_min, s_max = networkx_oracle(solid)
    assert cost == expected.cost
    assert tuple(find_bonds(solid, s_min).costs) == expected.bond_costs
    assert tuple(find_bonds(solid, s_max).costs) == expected.bond_costs_max


# V02 along axes 1 and 2 (a solid 64 x 48 x 40 box, one second each) is left to the slow tests.
SOLVED_AT_DEFAULT_SIZE = [
    pytest.param(case, axis, expected, id=f"{case.id}-{case.name}-axis{axis}")
    for case in DEFAULT
    for axis, expected in case.expected.items()
    if (case.id, axis) not in {("V02", 1), ("V02", 2)}
]


@pytest.mark.parametrize(("case", "axis", "expected"), SOLVED_AT_DEFAULT_SIZE)
def test_solver_reproduces_the_documented_values_at_default_size(case, axis, expected):
    """The size-64 ground truths against the solver itself (about 6 s in total)."""
    result = min_cut(case.solid, axes=(axis,))[axis]
    cost, n_bonds = DOCUMENTED[case.id][1][axis]
    assert result.cost == cost == expected.cost
    assert result.n_bonds == n_bonds == len(expected.bond_costs)
    assert tuple(result.bond_costs) == expected.bond_costs
    assert tuple(result.bond_costs_max) == expected.bond_costs_max
    if (case.id, axis) in DOCUMENTED_BONDS:
        assert tuple(result.bond_costs) == DOCUMENTED_BONDS[case.id, axis]
    assert result.certificate is not None and result.certificate.ok


@pytest.mark.slow
@pytest.mark.parametrize(("case", "axis", "expected"), axis_cases(DEFAULT))
def test_expected_costs_at_default_size_match_pymaxflow(case, axis, expected):
    assert pymaxflow_cost(np.moveaxis(case.solid, axis, 0)) == expected.cost


def test_generate_and_run(tmp_path):
    manifest_path = generate(tmp_path, size=16, raw=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["cases"]) == N_CASES
    for entry in manifest["cases"]:
        solid = np.load(tmp_path / entry["files"]["npy"])
        assert list(solid.shape) == entry["shape"] and solid.dtype == bool
        raw = np.fromfile(tmp_path / entry["files"]["raw_uint8_c_order"], dtype=np.uint8)
        np.testing.assert_array_equal(raw.reshape(solid.shape), solid)
    lines = []
    assert run(tmp_path, out=lines.append)
    output = "\n".join(lines)
    assert f"{N_CHECKS}/{N_CHECKS} checks passed" in output and "reference" in output
    assert "FAIL" not in output
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert f"**{N_CHECKS}/{N_CHECKS} checks passed**" in report and "figures/overview.png" in report
    assert "reference constants of the validation: PASS" in report
    figures = {p.name for p in (tmp_path / "figures").glob("*.png")}
    assert figures == {"overview.png"} | {f"{c.id}_{c.name}.png" for c in SMALL}


def test_run_detects_a_wrong_expectation(tmp_path):
    manifest_path = generate(tmp_path, size=16)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["cases"][1]["expected"]["0"]["cost"] += 1
    manifest["cases"][4]["expected"]["0"]["bond_costs"][0] -= 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    lines = []
    assert not run(tmp_path, out=lines.append, figures=False)
    output = "\n".join(lines)
    assert f"{N_CHECKS - 2}/{N_CHECKS} checks passed - FAILED" in output
    assert output.count("FAIL:") == 2
    assert not (tmp_path / "figures").exists()


@pytest.mark.parametrize(
    ("key", "change", "message"),
    [
        ("cross_section_px2", 1, "cross-section differs"),
        ("cut_fraction", 1e-6, "cut fraction differs"),
    ],
)
def test_run_detects_a_wrong_cross_section_or_fraction(tmp_path, key, change, message):
    manifest_path = generate(tmp_path, size=16)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    offset = next(c for c in manifest["cases"] if c["name"] == "offset")  # not a cube
    offset["expected"]["1"][key] += change
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    lines = []
    assert not run(tmp_path, out=lines.append, figures=False)
    output = "\n".join(lines)
    assert f"{N_CHECKS - 1}/{N_CHECKS} checks passed - FAILED" in output and message in output


def test_size_must_be_even_and_large_enough():
    for size in (15, 14 - 2, 33):
        with pytest.raises(ValueError):
            validation_cases(size)


# --- the expected values do not come from the code they check -----------------------------------


def test_reference_constants_are_written_out_and_equal_the_package():
    assert (syn.W_FACE, syn.W_EDGE, syn.W_CORNER) == (63, 36, 28)
    assert validation.REFERENCE_WEIGHTS == {"face": 63, "edge": 36, "corner": 28}
    assert validation.REFERENCE_WEIGHTS == {
        "face": weights.WEIGHT_BY_CLASS[weights.FACE],
        "edge": weights.WEIGHT_BY_CLASS[weights.EDGE],
        "corner": weights.WEIGHT_BY_CLASS[weights.CORNER],
    }
    assert validation.KAPPA_REFERENCE == pytest.approx(2.905035e-3, rel=1e-6)
    assert validation.KAPPA_REFERENCE == pytest.approx(weights.KAPPA, rel=1e-12)
    assert validation.check_constants() == []


def edge_weight_35():
    return {**weights.WEIGHT_BY_CLASS, weights.EDGE: 35}


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("WEIGHT_BY_CLASS", edge_weight_35(), "weights"),
        ("WEIGHTS", np.where(weights.WEIGHTS == 36, 35, weights.WEIGHTS), "weight of each offset"),
        ("KAPPA", weights.KAPPA * 1.01, "kappa"),
    ],
)
def test_check_constants_flags_a_changed_weight_or_kappa(monkeypatch, name, value, message):
    monkeypatch.setattr(validation, name, value)
    found = validation.check_constants()
    assert len(found) >= 1 and message in found[0]


def test_manifest_does_not_follow_the_package_constants(tmp_path, monkeypatch):
    reference = generate(tmp_path / "reference", size=16).read_text(encoding="utf-8")
    monkeypatch.setattr(validation, "WEIGHT_BY_CLASS", edge_weight_35())
    monkeypatch.setattr(validation, "KAPPA", weights.KAPPA * 1.01)
    assert generate(tmp_path / "changed", size=16).read_text(encoding="utf-8") == reference


def test_run_fails_if_the_package_constants_differ_from_the_reference(tmp_path, monkeypatch):
    generate(tmp_path, size=16)
    monkeypatch.setattr(validation, "KAPPA", weights.KAPPA * 1.01)  # the solver itself is intact
    lines = []
    assert not run(tmp_path, out=lines.append, figures=False)
    output = "\n".join(lines)
    assert "FAIL: kappa" in output
    assert f"{N_CHECKS}/{N_CHECKS} checks passed - FAILED (weights or kappa differ" in output
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "**FAIL**: kappa" in report and f"{N_CHECKS}/{N_CHECKS} checks passed - FAILED" in report


@pytest.mark.parametrize("scale", ["kappa", "mm2"])
def test_run_detects_a_wrong_area_scale(tmp_path, monkeypatch, scale):
    """A 1 % error in kappa or in the mm2 factor of the results fails the affected checks."""
    generate(tmp_path, size=16)
    if scale == "kappa":
        monkeypatch.setattr(api, "KAPPA", weights.KAPPA * 1.01)
        messages = ["cut fraction differs", "area differs"]
    else:
        mm2_per_px2 = api.AxisResult._mm2_per_px2
        monkeypatch.setattr(api.AxisResult, "_mm2_per_px2", lambda self: 1.01 * mm2_per_px2(self))
        messages = ["area in mm2 differs"]
    lines = []
    assert not run(tmp_path, out=lines.append, figures=False)
    output = "\n".join(lines)
    assert all(message in output for message in messages)
    problems = [line.split("FAIL: ")[1] for line in lines if "FAIL: " in line]
    assert problems and not any("cost" in p or "bonds" in p for p in problems)  # only the area


def test_failed_case_keeps_its_tile_in_the_overview(tmp_path, monkeypatch):
    generate(tmp_path, size=16)
    solve = validation.min_cut

    def fail_on_the_solid_block(solid, *args, **kwargs):
        if solid.all():
            raise RuntimeError("boom")
        return solve(solid, *args, **kwargs)

    tiles = []
    overview = plotting.validation_overview
    monkeypatch.setattr(validation, "min_cut", fail_on_the_solid_block)
    monkeypatch.setattr(
        plotting, "validation_overview", lambda t: (tiles.extend(t), overview(t))[1]
    )
    lines = []
    assert not run(tmp_path, out=lines.append)
    assert "ERROR RuntimeError: boom" in "\n".join(lines)
    assert [tile[0] for tile in tiles] == [case.id for case in SMALL]
    failed = next(tile for tile in tiles if tile[0] == "V02")
    assert failed[4] is False and "ERROR" in failed[5]
    assert all(tile[4] for tile in tiles if tile[0] != "V02")
    assert (tmp_path / "figures" / "overview.png").stat().st_size > 0
