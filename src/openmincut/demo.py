"""A visual tour: openMinCut on three synthetic microstructures (``uv run openmincut demo``).

1. grains: rounded grains joined by sintered necks, like snow.
2. foam:   an open-cell foam, with struts along the edges of random cells.
3. fibres: a mat of fibres lying roughly in the plane of axes 1 and 2, like felt or paper. Few
           bonds hold it together across its thickness (axis 0), many along it.

The samples are synthetic, so they have no physical voxel size: areas are in px² and in % of the
cross-section. Each volume is also saved as .npy, to try ``openmincut analyse`` on it.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import plotting
from . import synthetic as syn
from .api import min_cut

DEMO_SIZE = 80
"""Cube side of the demo samples in voxels."""


def demo_samples(size: int = DEMO_SIZE) -> list[tuple[str, str, np.ndarray]]:
    """(name, description, volume) of the three samples."""
    return [
        ("grains", "rounded grains, like snow", syn.sintered_grains(size, seed=5)),
        ("foam", "open-cell foam", syn.open_foam(size, seed=4)),
        ("fibres", "fibre mat, like felt or paper", syn.fibre_mat(size, seed=0)),
    ]


def run_demo(
    out_dir: Path, size: int = DEMO_SIZE, out: Callable[[str], None] = print
) -> list[Path]:
    """Analyse the demo samples, print the results, save an overview, one figure and the volume
    (.npy) of each sample. Returns the figures, the overview first."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths, panels = [], []
    for name, description, solid in demo_samples(size):
        result = min_cut(solid, keep_labels=True)
        out(f"\n=== {name}: {description}")
        out(result.summary())
        np.save(out_dir / f"{name}.npy", solid)
        path = out_dir / f"{name}.png"
        plotting.sample_figure(solid, result, title=f"{name}: {description}").savefig(path, dpi=300)
        paths.append(path)
        r = result[0]
        heading = (
            f"{description}\ncut {100 * r.cut_fraction:.3g} % of the cross-section, "
            f"{plotting.count(r.n_bonds, 'bond')}"
        )
        panels.append((heading, solid, r))
    overview = out_dir / "overview.png"
    plotting.gallery_figure(panels).savefig(overview, dpi=100)
    return [overview, *paths]
