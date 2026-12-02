"""Figures that show what the minimum cut looks like (needs matplotlib; `uv sync` installs it).

Every function takes the solid volume and a result computed with ``keep_labels=True``:

    result = min_cut(solid, keep_labels=True)
    sample_figure(solid, result, title="my sample").savefig("my_sample.png")

Colours: blue = solid on the slice-0 side of the cut, orange = solid on the other side (lifted in
the 3D views to open the cut), red = bond voxels (where the cut passes through the solid),
white = void.
"""

from __future__ import annotations

import math

import numpy as np

from .api import SMALL_BOND_PX2, AxisResult, MinCutResult

SOURCE_COLOR = "#6baed6"
SINK_COLOR = "#fdae6b"
BOND_COLOR = "#d62728"
SMALL_BOND_COLOR = "#b0b0b0"
VOID_COLOR = "#ffffff"
VOXELS_3D = 1_000_000
"""3D views of larger volumes are coarsened to about this many voxels."""
LIFT = 0.25
"""3D views lift the solid beyond the cut by this fraction of the height, which opens the cut."""
VIEW = (30, -58)
"""Elevation and azimuth of the 3D views in degrees."""
NAME = "openMinCut"
NAME_COLOR = "#d62728"
"""Every figure shows the name openMinCut in this colour (see `highlight_name`)."""


def _figure(**kwargs):
    try:
        from matplotlib.figure import Figure
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("plotting needs matplotlib: run `uv sync`") from exc
    return Figure(**kwargs)


def titled_figure(title: str | None, *, figsize: tuple[float, float]):
    """Return a constrained-layout figure, with a short title above the plots if given.

    Figures carry no explanatory caption; describe them in the text that shows them.
    """
    fig = _figure(figsize=figsize, layout="constrained")
    if title:
        fig.suptitle(title, fontsize=11)
    return fig


def highlight_name(fig):
    """Draw every "openMinCut" in the figure's texts in NAME_COLOR; call on the finished figure.

    Matplotlib has no multicolour text, so this lays out the figure once, fixes that layout,
    hides each affected text (horizontal or rotated by 90 degrees, one or more lines) and
    redraws it line by line and piece by piece, with matplotlib's own line spacing.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.text import Text

    texts = [
        t
        for t in fig.findobj(Text)
        if NAME in t.get_text()
        and t.get_visible()
        and "$" not in t.get_text()
        and round(t.get_rotation()) % 360 in (0, 90)
    ]
    if not texts:
        return fig
    if not isinstance(fig.canvas, FigureCanvasAgg):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig.set_layout_engine("none")  # keep the positions measured below
    to_figure = fig.transFigure.inverted()

    def width(piece, prop):
        return renderer.get_text_width_height_descent(piece, prop, ismath=False)[0]

    for text in texts:
        prop, lines = text.get_fontproperties(), text.get_text().split("\n")
        box = text.get_window_extent(renderer)
        _, lp_height, lp_descent = renderer.get_text_width_height_descent("lp", prop, ismath=False)
        _, first_height, first_descent = renderer.get_text_width_height_descent(
            lines[0], prop, ismath=False)  # fmt: skip
        last_descent = max(lp_descent, renderer.get_text_width_height_descent(
            lines[-1], prop, ismath=False)[2])  # fmt: skip
        # Matplotlib has a setter but no getter for the multi-line alignment.
        align = getattr(text, "_multialignment", None) or text.get_horizontalalignment()
        vertical = round(text.get_rotation()) % 360 == 90  # reads upwards, tops to the left
        start, end = (box.y0, box.y1) if vertical else (box.x0, box.x1)
        # Baseline-to-baseline distance, from the laid-out box (any linespacing setting).
        thickness = box.width if vertical else box.height
        first_ascent = max(lp_height - lp_descent, first_height - first_descent)
        step = (thickness - first_ascent - last_descent) / max(1, len(lines) - 1)
        for row, line in enumerate(lines):
            offset = last_descent + (len(lines) - 1 - row) * step
            free = (end - start) - width(line, prop)
            along = start + {"left": 0, "right": free}.get(align, free / 2)
            for i, part in enumerate(line.split(NAME)):
                for piece, color in ((NAME, NAME_COLOR), (part, text.get_color()))[i == 0 :]:
                    if not piece:
                        continue
                    xy = (box.x1 - offset, along) if vertical else (along, box.y0 + offset)
                    fig.text(*to_figure.transform(xy), piece, color=color, fontproperties=prop,
                             rotation=90 if vertical else 0, rotation_mode="anchor", ha="left",
                             va="baseline")  # fmt: skip
                    along += width(piece, prop)
        text.set_visible(False)
    return fig


def _oriented(solid: np.ndarray, r: AxisResult):
    """Solid, cut side and bond labels with the cut axis moved to the front."""
    if r.source_side is None or r.bond_labels is None:
        raise ValueError("compute the result with keep_labels=True to plot it")
    a = r.axis
    solid0 = np.moveaxis(np.asarray(solid) != 0, a, 0)
    return solid0, np.moveaxis(r.source_side, a, 0), np.moveaxis(r.bond_labels, a, 0)


def _lateral(axis: int) -> tuple[int, int]:
    b, c = (k for k in range(3) if k != axis)
    return b, c


def _unit(r: AxisResult) -> str:
    return "mm$^2$" if r.voxel_size is not None else "px$^2$"


def _area(r: AxisResult) -> float:
    return r.area_mm2 if r.voxel_size is not None else r.area_px2


def _bond_areas(r: AxisResult) -> np.ndarray:
    return r.bond_areas_mm2 if r.voxel_size is not None else r.bond_areas_px2


def _small_limit(r: AxisResult) -> float:
    """The small-bond limit (one voxel face) in the unit of the figure."""
    return SMALL_BOND_PX2 * (1.0 if r.voxel_size is None else (r.voxel_size * 1e3) ** 2)


def count(n: int, noun: str) -> str:
    """'1 bond', '3 bonds'."""
    return f"{n} {noun}" + ("" if n == 1 else "s")


def _legend(fig, lifted: bool = False) -> None:
    from matplotlib.patches import Patch

    handles = [
        Patch(color=SOURCE_COLOR, label="solid on the slice-0 side"),
        Patch(color=SINK_COLOR, label="solid on the other side" + " (lifted in 3D)" * lifted),
        Patch(color=BOND_COLOR, label="bond voxels (the cut)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)


# --- panels ------------------------------------------------------------------------------------


def _best_slice(labels0: np.ndarray) -> tuple[int, int]:
    """(array axis 1 or 2, index) of the slice through the most bonds, then most bond voxels."""
    where = np.nonzero(labels0)
    if not where[0].size:
        return 2, labels0.shape[2] // 2
    labels = labels0[where].astype(np.int64)
    m = int(labels.max()) + 1
    best = None
    for dim in (2, 1):
        position = where[dim].astype(np.int64)
        voxels = np.bincount(position, minlength=labels0.shape[dim])
        bonds = np.bincount(np.unique(position * m + labels) // m, minlength=labels0.shape[dim])
        k = int(np.lexsort((-voxels, -bonds))[0])
        if best is None or (bonds[k], voxels[k]) > best[0]:
            best = ((bonds[k], voxels[k]), dim, k)
    return best[1], best[2]


def side_view(ax, solid: np.ndarray, r: AxisResult) -> None:
    """A slice along the cut direction: which solid is on which side, and where the cut goes.

    The slice is the one that passes through the most bonds (then the most bond voxels).
    """
    from matplotlib.colors import ListedColormap

    solid0, side0, labels0 = _oriented(solid, r)
    b, c = _lateral(r.axis)
    dim, k = _best_slice(labels0)
    s, side, labels = (np.take(a, k, axis=dim) for a in (solid0, side0, labels0))
    image = np.zeros(s.shape, dtype=np.uint8)
    image[s & side] = 1
    image[s & ~side] = 2
    image[labels > 0] = 3
    colors = ListedColormap([VOID_COLOR, SOURCE_COLOR, SINK_COLOR, BOND_COLOR])
    ax.imshow(image, origin="lower", cmap=colors, vmin=0, vmax=3, interpolation="nearest")
    shown, sliced = (b, c) if dim == 2 else (c, b)
    ax.set_xlabel(f"axis {shown}")
    ax.set_ylabel(f"axis {r.axis} (cut direction)")
    ax.set_title(f"side view (slice {k} of axis {sliced})", fontsize=9)


def _top_bond(labels0: np.ndarray) -> np.ndarray:
    """The bond seen along axis 0 at each position: the largest (lowest label) where bonds lie
    behind each other, 0 where there is none."""
    top = np.zeros(labels0.shape[1:], dtype=labels0.dtype)
    for plane in labels0:  # one plane at a time: no copy of the volume
        take = (plane > 0) & ((top == 0) | (plane < top))
        top[take] = plane[take]
    return top


def bond_map(ax, solid: np.ndarray, r: AxisResult) -> None:
    """The bonds seen along the cut direction, one colour per bond (largest first); small bonds
    (smaller than one voxel face) are grey.

    Where bonds lie behind each other the largest is drawn; the title says how many show.
    """
    from matplotlib import colormaps
    from matplotlib.colors import to_rgb

    _, _, labels0 = _oriented(solid, r)
    b, c = _lateral(r.axis)
    top = _top_bond(labels0)
    projection = top.T  # rows: axis c, columns: axis b
    rgb = np.ones((*projection.shape, 3))
    if r.n_bonds:
        # tab20 without its blues and oranges (0-3), which mean "cut side" elsewhere, and without
        # its greys (14, 15), which mean "small bond"
        colours = [colormaps["tab20"](i)[:3] for i in range(4, 20) if i not in (14, 15)]
        palette = np.array([colours[i % len(colours)] for i in range(r.n_bonds)])
        palette[r.small_bonds] = to_rgb(SMALL_BOND_COLOR)
        inside = projection > 0
        rgb[inside] = palette[projection[inside] - 1]
    ax.imshow(rgb, origin="lower", interpolation="nearest")
    ax.set_xlabel(f"axis {b}")
    ax.set_ylabel(f"axis {c}")
    visible = np.count_nonzero(np.bincount(top.ravel(), minlength=r.n_bonds + 1)[1:])
    hidden = f" ({visible} visible)" if visible < r.n_bonds else ""
    ax.set_title(f"bonds seen along axis {r.axis}: {r.n_bonds}{hidden}", fontsize=9)


CUMULATIVE_COLOR = "#1f3b73"
"""The line of the cumulative share in the bond-area panel, and its scale on the right."""


def bond_area_chart(ax, r: AxisResult) -> None:
    """The bond areas: one bar per bond, largest first, and their cumulative share of the cut.

    Bars (left scale, logarithmic): the area of each bond; small bonds (smaller than one voxel
    face) are grey. Line (right scale): the share of the cut area that the bonds up to this one
    hold together, so it shows whether one bond holds the cut or many do. The panel is drawn the
    same way for any number of bonds.
    """
    from matplotlib.patheffects import withStroke
    from matplotlib.ticker import MaxNLocator

    areas = _bond_areas(r)
    if areas.size == 0:
        ax.text(0.5, 0.5, "no bonds:\nthe two faces are\nnot connected by solid", ha="center",
                va="center", transform=ax.transAxes)  # fmt: skip
        ax.set_axis_off()
        return
    rank = np.arange(areas.size + 1)  # bond k is drawn from k - 1 to k
    n_large = areas.size - r.n_small_bonds  # bonds are sorted by area: the small ones come last
    bottom, top = float(areas.min()) / 2, float(areas.max()) * 2
    for first, last, color in (
        (0, n_large, BOND_COLOR),
        (n_large, areas.size, SMALL_BOND_COLOR),
    ):
        if last > first:
            ax.stairs(areas[first:last], rank[first : last + 1], baseline=bottom, fill=True,
                      color=color)  # fmt: skip
    ax.set_yscale("log")
    ax.set_ylim(bottom, top)
    ax.set_xlim(0, areas.size)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.set_xlabel("bonds, largest first")
    ax.set_ylabel(f"bond area [{_unit(r)}] (bars)")
    title = "bond areas"
    if r.n_small_bonds:
        title += f" ({r.n_small_bonds} small, grey)"
    ax.set_title(title, fontsize=9)

    share = np.concatenate([[0.0], 100 * np.cumsum(areas) / areas.sum()])  # of the k largest
    cumulative = ax.twinx()
    halo = [withStroke(linewidth=3.5, foreground="white")]  # keeps the line clear of the bars
    cumulative.plot(rank, share, drawstyle="steps-pre", color=CUMULATIVE_COLOR, linewidth=1.8,
                    path_effects=halo)  # fmt: skip
    cumulative.set_ylim(0, 105)
    cumulative.set_ylabel("cumulative share of the cut [%] (line)", color=CUMULATIVE_COLOR)
    cumulative.tick_params(axis="y", colors=CUMULATIVE_COLOR)
    cumulative.spines["right"].set_color(CUMULATIVE_COLOR)


def _coarsen(solid0, side0, bonds0, factors: tuple[int, int, int]):
    """Reduce the resolution by ``factors`` per axis (majority for solid and side, any for
    bonds).

    A volume that is not a multiple of ``factors`` ends in smaller blocks; the voxels they hold
    are counted, so nothing at the edge is lost.
    """
    if factors == (1, 1, 1):
        return solid0, side0, bonds0
    lengths = [  # block lengths along each axis: the last may be shorter
        np.minimum(f, n - np.arange(0, n, f)) for n, f in zip(solid0.shape, factors, strict=True)
    ]
    i, j, k = np.ix_(*lengths)
    counts = i * j * k  # voxels in each block

    def blocks(a):
        for axis, (n, f) in enumerate(zip(a.shape, factors, strict=True)):
            a = np.add.reduceat(a, np.arange(0, n, f), axis=axis, dtype=np.int32)
        return a

    solid_voxels = blocks(solid0)
    source_voxels = blocks(solid0 & side0)
    return 2 * solid_voxels >= counts, 2 * source_voxels >= solid_voxels, blocks(bonds0) > 0


def _visible_faces(part: np.ndarray, eye: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Faces between ``part`` and the rest that face the viewer: (corners, voxel of each face)."""
    padded = np.pad(part, 1)
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    corners, voxels = [np.empty((0, 4, 3), dtype=np.int64)], [np.empty((0, 3), dtype=np.int64)]
    for axis in range(3):
        if eye[axis] == 0:
            continue
        step = 1 if eye[axis] > 0 else -1
        beyond = np.roll(padded, -step, axis=axis)[1:-1, 1:-1, 1:-1]
        where = np.argwhere(part & ~beyond)
        quad = np.zeros((4, 3), dtype=np.int64)
        quad[:, axis] = step > 0
        quad[:, [k for k in range(3) if k != axis]] = square
        corners.append(where[:, None, :] + quad)
        voxels.append(where)
    return np.concatenate(corners), np.concatenate(voxels)


def _brightness(part: np.ndarray, voxels: np.ndarray, light: np.ndarray) -> np.ndarray:
    """Lambert shading with normals of the smoothed solid: the faces look like a smooth surface."""
    from scipy import ndimage

    smooth = ndimage.gaussian_filter(part.astype(np.float32), 1.2, mode="constant")
    gradient = [  # a volume one voxel thick along an axis is flat along it
        np.gradient(smooth, axis=a) if n > 1 else np.zeros_like(smooth)
        for a, n in enumerate(smooth.shape)
    ]
    normal = -np.stack([g[tuple(voxels.T)] for g in gradient], axis=1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
    return 0.35 + 0.65 * np.clip(normal @ light, 0, 1)


def _surface(solid: np.ndarray, r: AxisResult, target: int = VOXELS_3D, lift: float = LIFT):
    """The faces of the 3D view: (corners, colours, box, factor).

    corners (k, 4, 3) are in voxels of the original volume along (axis b, axis c, cut axis), with
    the solid beyond the cut lifted by ``lift`` times the height; box is the extent (b, c, height
    with the lift). Volumes larger than about ``target`` voxels are coarsened by ``factor``, each
    axis by at most its own length, so that thin volumes keep at least one slice. The blocks at
    the end of an axis that is not a multiple of the factor are cut off at the volume's edge.
    """
    from matplotlib.colors import to_rgb

    solid0, side0, labels0 = _oriented(solid, r)
    factor = max(1, math.ceil((solid0.size / target) ** (1 / 3)))
    factors = tuple(min(factor, n) for n in solid0.shape)
    extent = np.array([solid0.shape[1], solid0.shape[2], solid0.shape[0]], dtype=np.float32)
    solid0, side0, bonds0 = _coarsen(solid0, side0, labels0 > 0, factors)
    # (axis b, axis c, cut axis): the cut axis points up; scale: voxel size in the plot
    filled, side, bonds = (np.moveaxis(a, 0, 2) for a in (solid0 | bonds0, side0, bonds0))
    scale = np.array([factors[1], factors[2], factors[0]], dtype=np.float32)
    elev, azim = np.radians(VIEW)
    eye = np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])
    light = eye + np.array([-0.5, -0.2, 0.9])
    light /= np.linalg.norm(light)
    height = extent[2]
    corners, colours = [], []
    for part, colour, dz in (
        (filled & side, SOURCE_COLOR, 0.0),
        (filled & ~side, SINK_COLOR, lift * height),
    ):
        quads, voxels = _visible_faces(part, eye)
        brightness = _brightness(part, voxels, light)
        rgb = np.outer(brightness, to_rgb(colour))
        red = bonds[tuple(voxels.T)]
        rgb[red] = np.outer(0.6 + 0.4 * brightness[red], to_rgb(BOND_COLOR))  # always bright
        corners.append(np.minimum(quads * scale, extent) + np.array([0.0, 0.0, dz]))
        colours.append(rgb)
    quads, rgb = np.concatenate(corners).astype(np.float32), np.concatenate(colours)
    if len(quads):
        depth = quads.mean(axis=1) @ eye  # faces nearer to the viewer slightly brighter
        rgb *= (0.8 + 0.2 * (depth - depth.min()) / (np.ptp(depth) + 1e-9))[:, None]
    box = (extent[0], extent[1], height * (1 + lift))
    return quads, rgb, box, factor


def view_3d(
    ax, solid: np.ndarray, r: AxisResult, target: int = VOXELS_3D, lift: float = LIFT
) -> int:
    """3D view with the cut direction pointing up and the solid beyond the cut lifted.

    Lifting the solid on the far side of the cut by ``lift`` times the height opens the cut and
    shows its bonds. Any box shape is drawn to scale. Volumes larger than about ``target`` voxels
    are shown at reduced resolution; returns the coarsening factor (see ``_surface``).
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    quads, rgb, (nb, nc, top), factor = _surface(solid, r, target, lift)
    if len(quads):
        ax.add_collection3d(Poly3DCollection(quads, facecolors=rgb, edgecolors=rgb, linewidths=0.3))
    ax.set(xlim=(0, nb), ylim=(0, nc), zlim=(0, top))
    ax.set_box_aspect((nb, nc, top))
    ax.view_init(elev=VIEW[0], azim=VIEW[1])
    ax.set_axis_off()
    resolution = f", 1/{factor} resolution" if factor > 1 else ""
    ax.set_title(f"3D view (axis {r.axis} up{resolution})", fontsize=9)
    return factor


# --- figures -----------------------------------------------------------------------------------


def result_heading(r: AxisResult) -> str:
    """One line with the main numbers of an axis (the minimum cut density if it is known)."""
    density = "" if r.solid_density is None else f", {r.min_cut_density:.3g} kg/m$^3$"
    return (
        f"axis {r.axis}: minimum cut {100 * r.cut_fraction:.3g} % of the cross-section "
        f"({_area(r):.4g} {_unit(r)}{density}), {count(r.n_bonds, 'bond')}"
    )


def rows_figure(title: str, rows, with_3d: bool = True):
    """One row per (heading, solid, AxisResult), below ``title``."""
    ncols = 4 if with_3d else 3
    fig = titled_figure(title, figsize=(3.9 * ncols, 3.6 * len(rows) + 0.6))
    for subfig, (heading, solid, r) in zip(np.atleast_1d(fig.subfigures(len(rows), 1)), rows,
                                         strict=True):  # fmt: skip
        subfig.suptitle(heading, fontsize=10)
        column = 1
        if with_3d:
            view_3d(subfig.add_subplot(1, ncols, 1, projection="3d"), solid, r)
            column = 2
        side_view(subfig.add_subplot(1, ncols, column), solid, r)
        bond_map(subfig.add_subplot(1, ncols, column + 1), solid, r)
        bond_area_chart(subfig.add_subplot(1, ncols, column + 2), r)
    _legend(fig, lifted=with_3d)
    return fig


def gallery_figure(panels):
    """3D views side by side, one per (heading, solid, AxisResult): the demo overview."""
    height = 5.0
    fig = _figure(figsize=(4.4 * len(panels), height), layout="constrained")
    # The layout reserves no room for titles of 3D axes: keep 0.3 inch free for two lines.
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - 0.3 / height))
    for i, (heading, solid, r) in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), i + 1, projection="3d")
        view_3d(ax, solid, r)
        ax.set_title(heading, fontsize=11)
    _legend(fig, lifted=True)
    return fig


def sample_figure(
    solid: np.ndarray, result: MinCutResult, title: str = "openMinCut result", with_3d: bool = True
):
    """One row per analysed axis, below a title naming the sample, its size and solid fraction."""
    heading = (
        f"{title}: {' x '.join(map(str, result.shape))} voxels, solid fraction "
        f"{100 * result.solid_fraction:.3g} %"
    )
    rows = [(result_heading(r), solid, r) for r in result.axes.values()]
    return highlight_name(rows_figure(heading, rows, with_3d))


def validation_case_figure(case_id: str, name: str, solid: np.ndarray, rows):
    """One validation case: per verified axis a side view, the bond map and expected vs computed.

    ``rows`` holds (axis, expected dict from the manifest, AxisResult or None, passed).
    """
    fig = titled_figure(f"{case_id} {name}", figsize=(12, 3.4 * len(rows) + 0.6))
    for row, (axis, expected, r, passed) in enumerate(rows):
        if r is not None:
            side_view(fig.add_subplot(len(rows), 3, 3 * row + 1), solid, r)
            bond_map(fig.add_subplot(len(rows), 3, 3 * row + 2), solid, r)
        text_ax = fig.add_subplot(len(rows), 3, 3 * row + 3)
        text_ax.set_axis_off()
        lines = [f"axis {axis}            expected   computed"]
        for label, key, value in (
            ("cost (units)", "cost", None if r is None else r.cost),
            ("bonds (S_min)", "n_bonds", None if r is None else r.n_bonds),
            ("bonds (S_max)", "n_bonds_max", None if r is None else r.n_bonds_max),
        ):
            got = "-" if value is None else str(value)
            mark = "" if value is None else ("ok" if value == expected[key] else "MISMATCH")
            lines.append(f"{label:16s} {expected[key]!s:>10s} {got:>10s}  {mark}")
        if r is not None:
            cut, expected_cut = 100 * r.cut_fraction, 100 * expected["cut_fraction"]
            lines.append(f"{'cut [%]':16s} {expected_cut:10.3f} {cut:10.3f}")
            certified = r.certificate is not None and r.certificate.ok
            lines.append(f"{'certificate':16s} {'':10s} {'ok' if certified else 'FAILED':>10s}")
        text_ax.text(0, 0.95, "\n".join(lines), family="monospace", fontsize=9, va="top")
        text_ax.text(0, 0.05, "PASS" if passed else "FAIL", fontsize=20, fontweight="bold",
                     color="#2ca02c" if passed else BOND_COLOR)  # fmt: skip
    _legend(fig)
    return fig


def validation_overview(tiles):
    """All validation cases at a glance.

    ``tiles`` holds (case_id, name, solid, AxisResult, passed, caption) per case.
    """
    ncols = 4
    nrows = math.ceil(len(tiles) / ncols)
    fig = _figure(figsize=(3.0 * ncols, 3.3 * nrows + 0.6), layout="constrained")
    for i, (case_id, name, solid, r, ok, caption) in enumerate(tiles):
        ax = fig.add_subplot(nrows, ncols, i + 1, projection="3d")
        view_3d(ax, solid, r)
        ax.set_title(f"{case_id} {name}: {'PASS' if ok else 'FAIL'}", fontsize=10,
                     color="#2ca02c" if ok else BOND_COLOR)  # fmt: skip
        ax.text2D(0.5, 0.0, caption, transform=ax.transAxes, ha="center", va="top", fontsize=8)
    _legend(fig, lifted=True)
    return fig
