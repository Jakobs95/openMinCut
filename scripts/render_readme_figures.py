"""Render the README and user-guide figures with supersampling and full voxel geometry.

Run with ``uv run python scripts/render_readme_figures.py``; ``--output DIR`` writes into DIR
instead of ``docs/images``. demo.png and validation.png are rendered at three times the original
resolution, then downsampled to twice the original PNG dimensions. sample.png is the figure of
``openmincut demo`` for the fibre mat, saved at 90 dpi. ``docs/images/title.svg`` is made by hand
and has no script.
"""

import argparse
from io import BytesIO
from pathlib import Path

from PIL import Image

from openmincut import min_cut, plotting
from openmincut.demo import demo_samples
from openmincut.validation import validation_cases

OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "images"


def save(fig, name: str, original_dpi: int, output: Path = OUTPUT) -> None:
    """Supersample edges and retain enough pixels for high-density displays."""
    with BytesIO() as buffer:
        fig.savefig(buffer, format="png", dpi=original_dpi * 3)
        buffer.seek(0)
        with Image.open(buffer) as rendered:
            size = tuple(round(inches * original_dpi * 2) for inches in fig.get_size_inches())
            rendered.resize(size, Image.Resampling.LANCZOS).save(output / name)
    print(f"Rendered {name}: {size[0]} x {size[1]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT, help="directory for the figures")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    panels = []
    for name, description, solid in demo_samples():
        assert solid.size <= plotting.VOXELS_3D  # preserve every voxel in these figures
        result = min_cut(solid, axes=(0,), keep_labels=True)[0]
        heading = (
            f"{description}\ncut {100 * result.cut_fraction:.3g} % of the cross-section, "
            f"{plotting.count(result.n_bonds, 'bond')}"
        )
        panels.append((heading, solid, result))
        if name == "fibres":  # the figure of the user guide: all axes, as `openmincut demo` shows
            figure = plotting.sample_figure(
                solid, min_cut(solid, keep_labels=True), title=f"{name}: {description}"
            )
            figure.savefig(output / "sample.png", dpi=90)
            print("Rendered sample.png", flush=True)
        print(f"Analysed {name}", flush=True)
    save(plotting.gallery_figure(panels), "demo.png", 100, output)

    tiles = []
    for case in validation_cases():
        assert case.solid.size <= plotting.VOXELS_3D
        axis = max(case.expected, key=lambda a: (len(case.expected[a].bond_costs), -a))
        results = min_cut(case.solid, axes=tuple(case.expected), keep_labels=True)
        for a, expected in case.expected.items():
            result = results[a]
            assert result.cost == expected.cost
            assert tuple(result.bond_costs) == expected.bond_costs
            assert tuple(result.bond_costs_max) == expected.bond_costs_max
            assert result.certificate.ok
        result = results[axis]
        caption = (
            f"axis {axis}: cost {result.cost} (exp. {case.expected[axis].cost}), "
            f"{plotting.count(result.n_bonds, 'bond')}"
        )
        tiles.append((case.id, case.name, case.solid, result, True, caption))
        print(f"Validated {case.id} {case.name}", flush=True)
    save(plotting.validation_overview(tiles), "validation.png", 80, output)


if __name__ == "__main__":
    main()
