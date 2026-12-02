"""Figures: the slice in the side view, and the 3D view."""

from dataclasses import replace

import numpy as np
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from openmincut import min_cut
from openmincut import synthetic as syn
from openmincut.plotting import (
    BOND_COLOR,
    SMALL_BOND_COLOR,
    _best_slice,
    _coarsen,
    _surface,
    bond_area_chart,
    bond_map,
    result_heading,
    view_3d,
)
from openmincut.weights import KAPPA


def test_headings_show_physical_values_only_when_given():
    solid = syn.columns(4, [(1, 1)]).solid  # one 1 x 1 column: cost 63, cross-section 3 x 3
    plain = result_heading(min_cut(solid, axes=(0,))[0])
    assert plain == f"axis 0: minimum cut {100 * KAPPA * 63 / 9:.3g} % of the cross-section " + (
        f"({KAPPA * 63:.4g} px$^2$), 1 bond"
    )
    physical = result_heading(min_cut(solid, voxel_size=1e-5, solid_density=917, axes=(0,))[0])
    assert f"({KAPPA * 63e-4:.4g} mm$^2$, {917 * KAPPA * 63 / 9:.3g} kg/m$^3$)" in physical


def test_side_view_shows_every_step_of_a_staircase():
    # Three columns side by side along axis 2, with necks at three heights.
    case = syn.necked_columns([(3, 1, 2), (3, 1, 5), (3, 1, 8)], n0=12)
    labels = min_cut(case.solid, axes=(0,), keep_labels=True)[0].bond_labels
    dim, k = _best_slice(labels)
    assert dim == 1  # a slice of axis 1 cuts through all three columns
    assert np.count_nonzero(np.unique(np.take(labels, k, axis=dim))) == 3


def test_side_view_without_bonds_shows_the_middle():
    labels = np.zeros((4, 6, 8), dtype=np.int32)
    assert _best_slice(labels) == (2, 4)


def test_3d_view_coarsens_large_volumes():
    solid = syn.open_foam(24, seed=1)
    ax = Figure().add_subplot(projection="3d")
    assert view_3d(ax, solid, min_cut(solid, axes=(0,), keep_labels=True)[0], target=2000) == 2
    assert len(ax.collections) == 1


def test_3d_view_of_a_thin_box_keeps_its_slices():
    """A 2-voxel thick slab is coarsened laterally only: the view is never empty."""
    solid = np.ones((2, 150, 120), dtype=bool)
    ax = Figure().add_subplot(projection="3d")
    # factor ceil((36000 / 2000)^(1/3)) = 3 laterally, but only 2 across the slab
    assert view_3d(ax, solid, min_cut(solid, axes=(0,), keep_labels=True)[0], target=2000) == 3
    assert len(ax.collections) == 1
    assert ax.get_xlim() == (0, 150) and ax.get_ylim() == (0, 120)  # drawn to scale


def test_3d_view_draws_a_box_to_scale():
    """A full 16 x 40 x 24 block cut along axis 0, coarsened by 2: the faces still span 40 x 24,
    and the solid beyond the cut (all but slice 0) reaches 16 + 0.25 * 16 = 20 when lifted."""
    solid = syn.full_block(16, 40, 24).solid
    r = min_cut(solid, axes=(0,), keep_labels=True)[0]
    quads, colours, box, factor = _surface(solid, r, target=2000, lift=0.25)
    assert factor == 2 and box == (40, 24, 20)
    np.testing.assert_array_equal(quads.min(axis=(0, 1)), [0, 0, 0])
    np.testing.assert_array_equal(quads.max(axis=(0, 1)), [40, 24, 20])
    assert len(colours) == len(quads)


def test_3d_view_keeps_the_edge_of_a_volume_that_is_not_a_multiple_of_the_factor():
    """Solid only in the last slice of axis 2 (13 voxels, coarsened by 2) is still drawn, and the
    box is the true size of the volume."""
    solid = np.zeros((9, 11, 13), dtype=bool)
    solid[:, :, 12] = True
    r = min_cut(solid, axes=(0,), keep_labels=True)[0]
    quads, colours, box, factor = _surface(solid, r, target=200, lift=0.25)
    assert factor == 2 and box == (11, 13, 9 + 0.25 * 9)
    assert len(quads) == len(colours) > 0
    np.testing.assert_array_equal(quads.min(axis=(0, 1)), [0, 12, 0])
    np.testing.assert_array_equal(quads.max(axis=(0, 1)), [11, 13, 9 + 0.25 * 9])


def test_coarsening_counts_the_voxels_of_a_short_last_block():
    solid = np.ones((4, 1, 1), dtype=bool)  # blocks of 3 and 1 voxels along axis 0
    side = np.array([True, True, False, False]).reshape(4, 1, 1)
    bonds = np.array([False, False, False, True]).reshape(4, 1, 1)
    coarse_solid, coarse_side, coarse_bonds = _coarsen(solid, side, bonds, (3, 1, 1))
    assert coarse_solid.shape == (2, 1, 1)
    assert coarse_solid.all()  # a block is solid if most of its own voxels are, not of a full one
    assert coarse_side.ravel().tolist() == [True, False]
    assert coarse_bonds.ravel().tolist() == [False, True]


def test_3d_view_of_a_sheet_one_voxel_thick():
    solid = np.zeros((10, 1, 12), dtype=bool)
    solid[:, 0, 3:9] = True  # a wall along axis 0 in a volume only one voxel thick (axis 1)
    r = min_cut(solid, axes=(0,), keep_labels=True)[0]
    assert r.cost == syn.prism_cost(1, 6)
    ax = Figure().add_subplot(projection="3d")
    assert view_3d(ax, solid, r) == 1 and len(ax.collections) == 1


def test_small_bonds_are_grey_in_the_bond_areas():
    # columns of 2 x 2 (1.89 px²) and 1 x 1 (0.18 px², small)
    solid = syn.columns(4, [(2, 2), (1, 1)]).solid
    r = min_cut(solid, axes=(0,))[0]
    ax = Figure().add_subplot()
    bond_area_chart(ax, r)
    assert [to_hex(p.get_facecolor()) for p in ax.patches] == [BOND_COLOR, SMALL_BOND_COLOR]
    assert ax.get_title() == "bond areas (1 small, grey)"
    # the bond map: the 1 x 1 column (bond 2) grey, the 2 x 2 column (bond 1) in colour
    ax = Figure().add_subplot()
    bond_map(ax, solid, min_cut(solid, axes=(0,), keep_labels=True)[0])
    image = ax.get_images()[0].get_array()  # rows: axis 2, columns: axis 1
    labels = min_cut(solid, axes=(0,), keep_labels=True)[0].bond_labels.max(axis=0).T
    assert to_hex(image[labels == 2][0]) == SMALL_BOND_COLOR
    assert to_hex(image[labels == 1][0]) not in (SMALL_BOND_COLOR, "#7f7f7f", "#c7c7c7")
    assert ax.get_title() == "bonds seen along axis 0: 2"


def test_bond_map_draws_the_largest_bond_where_bonds_overlap():
    # a 2 x 2 column (bond 1) and a 1 x 1 column (bond 2, grey); bond 2 is moved to a different
    # height right behind bond 1, so that it cannot be seen along the cut direction
    solid = syn.columns(4, [(2, 2), (1, 1)]).solid
    r = min_cut(solid, axes=(0,), keep_labels=True)[0]
    labels = r.bond_labels.copy()
    labels[labels == 2] = 0
    height = np.argwhere(labels == 1)[0][0]
    behind = (labels == 1).any(axis=0)
    labels[(height + 1) % labels.shape[0], behind] = 2
    ax = Figure().add_subplot()
    bond_map(ax, solid, replace(r, bond_labels=labels))
    image = ax.get_images()[0].get_array()  # rows: axis 2, columns: axis 1
    shown = {to_hex(c) for c in image[behind.T]}
    assert len(shown) == 1 and shown != {SMALL_BOND_COLOR}  # bond 1 in colour, not bond 2
    assert ax.get_title() == "bonds seen along axis 0: 2 (1 visible)"


def test_bond_area_chart_shows_every_bond_and_the_cumulative_share():
    # seven 2 x 2 columns (1.89 px² each) and seven 1 x 1 columns (0.18 px², small)
    solid = syn.columns(4, [(1, 1)] * 7 + [(2, 2)] * 7).solid
    r = min_cut(solid, axes=(0,))[0]
    assert r.n_bonds == 14 and r.n_small_bonds == 7
    fig = Figure()
    ax = fig.add_subplot()
    bond_area_chart(ax, r)
    large, small = (p.get_data() for p in ax.patches)  # one run of bars per colour
    assert large.edges.tolist() == list(range(8))  # bonds 1 to 7
    assert small.edges.tolist() == list(range(7, 15))  # bonds 8 to 14
    np.testing.assert_allclose(np.concatenate([large.values, small.values]), r.bond_areas_px2)
    assert ax.get_yscale() == "log" and ax.get_xlim() == (0, 14)
    (line,) = fig.axes[1].lines  # the right-hand scale: the share of the k largest bonds
    assert line.get_xdata().tolist() == list(range(15))
    expected = 100 * np.cumsum(r.bond_areas_px2) / r.area_px2
    np.testing.assert_allclose(line.get_ydata(), [0, *expected])


def test_bond_area_chart_of_a_single_bond():
    r = min_cut(syn.columns(4, [(2, 2)]).solid, axes=(0,))[0]
    fig = Figure()
    ax = fig.add_subplot()
    bond_area_chart(ax, r)
    (bar,) = ax.patches
    assert bar.get_data().edges.tolist() == [0, 1]
    np.testing.assert_allclose(bar.get_data().values, r.bond_areas_px2)
    assert fig.axes[1].lines[0].get_ydata().tolist() == [0, 100]
    assert ax.get_title() == "bond areas"


def test_3d_view_of_a_volume_without_solid():
    solid = syn.empty().solid
    ax = Figure().add_subplot(projection="3d")
    assert view_3d(ax, solid, min_cut(solid, axes=(0,), keep_labels=True)[0]) == 1
    assert not ax.collections
