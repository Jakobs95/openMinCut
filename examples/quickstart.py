"""Quick start: analyse a 3D volume with openMinCut from your own Python code.

Run it with:

    uv run python examples/quickstart.py

It uses a synthetic sample. To use your own data, replace step 1 (see "YOUR DATA").
"""

from pathlib import Path

from openmincut import min_cut
from openmincut.plotting import sample_figure
from openmincut.synthetic import sintered_grains

# 1. A 3D binary array: True (or 1, or 255) = solid, False (0) = void.
#    YOUR DATA: load the array your image reader produced, e.g.
#        import numpy as np
#        solid = np.load("my_sample.npy")
solid = sintered_grains(64, seed=1)

# 2. The analysis, along all three array axes. Areas come in px² (the area of one voxel face)
#    and in % of the cross-section orthogonal to the axis. keep_labels=True keeps what the
#    figure in step 5 needs.
result = min_cut(solid, keep_labels=True)

# 3. A readable table of all results.
print(result.summary())

# 4. Single numbers, here for axis 0 (result[1] and result[2] are the other axes).
r = result[0]
print(f"\naxis 0: the minimum cut is {100 * r.cut_fraction:.3g} % of the cross-section")
print(f"        ({r.cross_section[0]} x {r.cross_section[1]} px) = {r.area_px2:.4g} px²")
print(f"        in {r.n_bonds} bonds, {r.n_small_bonds} of them smaller than one voxel face")
print("        the largest bonds in % of the cross-section:")
print(f"        {(100 * r.bond_fractions[:5]).round(3)}")
s = r.bond_statistics()  # count, total, mean, median, p05 ... p95, min, max
print(f"        median bond {s['median']:.3g} px², 5 % to 95 %: {s['p05']:.3g} to {s['p95']:.3g}")

# 5. A figure: 3D view, side view, bond map and bond areas for every axis.
out = Path("results")
out.mkdir(exist_ok=True)
sample_figure(solid, result, title="quick start").savefig(out / "quickstart.png", dpi=90)
print(f"\nfigure written to {out / 'quickstart.png'}")

# 6. Optional physical units. The edge length of the cubic voxels (in µm) adds areas in mm²,
#    and the density of the solid (in kg/m³) adds the minimum cut density of Hagenmuller et al.
#    (2014). Here: 10 µm voxels of ice.
physical = min_cut(solid, voxel_um=10, solid_density=917, axes=(0,))[0]
print(f"\nwith 10 um voxels of ice: {physical.area_mm2:.4g} mm² of "
      f"{physical.cross_section_mm2:.4g} mm², minimum cut density "
      f"{physical.min_cut_density:.3g} kg/m³")  # fmt: skip
