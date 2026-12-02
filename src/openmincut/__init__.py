"""openMinCut: minimum-cut bond analysis of 3D microstructures.

For each array axis, openMinCut finds the smallest area of solid that has to be cut to separate the
two opposite faces of a binary volume of solid and void (e.g. ice and air in snow), splits that
cut into bonds, and proves the result optimal.

    from openmincut import min_cut
    result = min_cut(solid, voxel_um=10)        # solid: 3D boolean array, True = solid
    print(result.summary())

A volume too large for the memory can be reduced first: ``min_cut(solid, downsample_factor=2,
downsample_method="majority")``, see ``downsample``.

Command line: ``uv run openmincut --help``. User guide: docs/GUIDE.md.
"""

from .api import AxisResult, MinCutResult, min_cut
from .downsampling import Downsampling, downsample

__all__ = ["AxisResult", "Downsampling", "MinCutResult", "downsample", "min_cut"]
