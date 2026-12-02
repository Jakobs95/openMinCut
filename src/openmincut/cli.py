"""The ``openmincut`` command (``uv run openmincut --help``).

uv run openmincut demo                    # start here: three synthetic samples, figures
uv run openmincut validate                # synthetic cases with exactly known results
uv run openmincut analyse sample.npy      # your own volume (px² and %)
uv run openmincut analyse scans/          # every volume in a folder, in parallel
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

from .demo import DEMO_SIZE
from .downsampling import METHOD_HELP, METHODS, check_downsampling, folder_tag
from .parallel import default_jobs
from .volumes import SUFFIXES

MIN_DEMO_SIZE = 16
"""Smallest cube side of the demo samples that still gives a meaningful picture."""

EXAMPLES = """examples:
  uv run openmincut demo                         start here: three synthetic samples with figures
  uv run openmincut validate                     check the code on cases with known results
  uv run openmincut analyse sample.npy           your own volume: areas in px2 and % of the
                                             cross-section
  uv run openmincut analyse sample.npy --voxel-um 10 --solid-density 917
                                             also mm2 and the minimum cut density (here: ice)
  uv run openmincut analyse sample.npy --axes 0 2
                                             only these axes (file names first: --axes takes
                                             every number after it, and a file name is an error)
  uv run openmincut analyse scans/ --memory 100  every volume in the folder, in parallel, using at
                                             most about 100 GB of memory
  uv run openmincut analyse scan.mhd --labels    also write scan_labels.mhd: the cut sides of
                                             every axis in one volume (0 = void; solid: e.g. 121)
  uv run openmincut analyse big.npy --downsample 2 --downsample-method majority
                                             a volume too large for the memory: reduced by 2
                                             along every axis first; results go to
                                             results/big_ds2_majority

Explanations of every output: docs/GUIDE.md"""


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        with _plain_warnings():
            if args.command == "demo":
                return _demo(args)
            if args.command in ("analyse", "analyze"):
                return _analyse(args)
            return _validate(args)
    except ValueError as exc:  # bad input: a message, not a traceback
        raise SystemExit(f"error: {exc}") from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openmincut",
        description="Minimum-cut bond analysis of 3D microstructures (binary voxel images, e.g. "
        "snow from micro-CT).",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", metavar="command", required=True)

    demo = commands.add_parser(
        "demo", help="analyse three synthetic samples and save figures (start here)"
    )
    demo.add_argument(
        "--out",
        type=Path,
        default=Path("results/demo"),
        help="output folder (default: %(default)s)",
    )
    demo.add_argument(
        "--size",
        type=_demo_size,
        default=DEMO_SIZE,
        help=f"cube side in voxels, at least {MIN_DEMO_SIZE} (default: %(default)s)",
    )
    demo.add_argument("--open", action="store_true", help="open the overview figure when done")

    analyse = commands.add_parser(
        "analyse", aliases=["analyze"], help="analyse your own volumes (.npy, .npz, .mhd)"
    )
    analyse.add_argument(
        "inputs",
        type=Path,
        nargs="+",
        metavar="file",
        help="3D volumes (.npy, .npz, .mhd, .mha): 0 = void, any other value = solid; or "
        "folders of them",
    )
    analyse.add_argument(
        "--voxel-um",
        type=float,
        help="edge length of the cubic voxels in micrometres; adds areas in mm2 (.mhd files "
        "give it in their header)",
    )
    analyse.add_argument(
        "--solid-density",
        type=float,
        help="density of the solid in kg/m3 (ice: 917); adds the minimum cut density",
    )
    analyse.add_argument(
        "--axes",
        type=int,
        nargs="+",
        choices=[0, 1, 2],
        help="array axes to cut along (default: 0 1 2, except axes only one voxel thick). "
        "Give the file names before --axes, or end the axes with --: it takes every number "
        "after it, so a file name placed behind it is an error",
    )
    analyse.add_argument("--invert", action="store_true", help="the array marks void, not solid")
    analyse.add_argument(
        "--downsample",
        type=_factor,
        metavar="N",
        help="reduce the volume by this whole factor along every axis before the cut (blocks of "
        "N x N x N voxels become one voxel, the voxel size grows N times; sides that are not "
        "multiples of N lose their last voxels). Needs --downsample-method. The results then "
        "state the setup and go to a folder with a suffix such as _ds2_majority",
    )
    analyse.add_argument(
        "--downsample-method",
        choices=METHODS,
        help=f"how --downsample reduces a block: {METHOD_HELP}. No default",
    )
    analyse.add_argument(
        "--out",
        type=Path,
        help="output folder (default: results/<file name>); for several files, the folder "
        "for their folders (default: results). It is refused if it holds results of another "
        "downsampling setup",
    )
    analyse.add_argument(
        "--no-figure", action="store_true", help="skip the figure (less memory and time)"
    )
    analyse.add_argument(
        "--labels",
        action="store_true",
        help="also write <name>_labels.mhd and .zraw (<name>: the input file's, with the "
        "downsampling setup if any): the cut sides of every axis in one volume. 0 = void; a solid "
        "voxel has one digit per axis (ones = axis 0, tens = 1, hundreds = 2): 1 = slice-0 side "
        "of the cut, 2 = the rest of the solid, 0 = axis not cut",
    )
    _parallel_options(analyse)
    analyse.add_argument(
        "--resume", action="store_true", help="reuse axes saved by an earlier, stopped run"
    )
    analyse.add_argument("--open", action="store_true", help="open the figure when done")
    analyse.set_defaults(analyse_parser=analyse)  # for errors that concern several options

    validate = commands.add_parser(
        "validate", help="check openMinCut on synthetic cases with exactly known results"
    )
    validate.add_argument(
        "--dir",
        type=Path,
        default=Path("results/validation"),
        help="folder for the test volumes and results (default: %(default)s)",
    )
    validate.add_argument(
        "--size",
        type=int,
        default=64,
        help="side of the test volumes, even and >= 16 (default: 64)",
    )
    validate.add_argument(
        "--regenerate", action="store_true", help="write the test volumes again even if they exist"
    )
    validate.add_argument(
        "--generate-only",
        action="store_true",
        help="only write the volumes and manifest.json (e.g. to test another program)",
    )
    validate.add_argument("--raw", action="store_true", help="also write raw uint8 volumes")
    validate.add_argument("--no-figures", action="store_true", help="skip the figures")
    _parallel_options(validate, budget=False)
    validate.add_argument("--open", action="store_true", help="open the overview figure when done")
    return parser


def _parallel_options(command: argparse.ArgumentParser, budget: bool = True) -> None:
    command.add_argument(
        "--jobs",
        type=_jobs,
        default="auto",
        help="cuts computed at the same time, each in its own process (default: auto = the "
        + ("number of CPUs, as far as memory allows)" if budget else "number of CPUs)"),
    )
    command.add_argument(
        "--memory",
        type=_gigabytes,
        metavar="GB",
        help="memory the cuts may use together, in GB (default: "
        + ("90%% of the memory that is available when the run starts)" if budget
           else "no limit; the test volumes are small)"),
    )  # fmt: skip


def _gigabytes(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"expected a positive, finite number of GB, got {text!r}")
    return value


def _demo_size(text: str) -> int:
    if not text.isdigit() or int(text) < MIN_DEMO_SIZE:
        raise argparse.ArgumentTypeError(f"expected a whole number of at least {MIN_DEMO_SIZE}")
    return int(text)


def _factor(text: str) -> int:
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"expected a whole number of at least 1, got {text!r}")
    return int(text)


def _jobs(text: str) -> int | str:
    if text == "auto":
        return text
    if not text.isdigit() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"expected a number of at least 1 or auto, got {text!r}")
    return int(text)


def _parallel(args) -> tuple[int, int | None]:
    jobs = default_jobs() if args.jobs == "auto" else args.jobs
    return jobs, None if args.memory is None else int(args.memory * 1e9)


# --- commands ----------------------------------------------------------------------------------


def _demo(args) -> int:
    from .demo import run_demo

    print("Analysing three synthetic samples. The first run compiles the solver (10-20 s).")
    paths = run_demo(args.out, size=args.size)
    print("\nFigures (open overview.png first):")
    for path in paths:
        print(f"  {path}")
    print("Colours: blue = solid connected to slice 0, orange = solid on the other side of the")
    print(
        "cut (lifted in the 3D views), red = bonds, where the minimum cut goes through the solid."
    )
    print(f"To try `openmincut analyse`: uv run openmincut analyse {args.out / 'grains.npy'}")
    if args.open:
        _open(paths[0])
    return 0


def _analyse(args) -> int:
    from .batch import Input, analyse_files, write_table

    if args.voxel_um is not None and not args.voxel_um > 0:
        raise ValueError(f"--voxel-um must be a positive number, got {args.voxel_um:g}")
    try:
        factor, method = check_downsampling(args.downsample, args.downsample_method)
    except ValueError as exc:  # --downsample and --downsample-method belong together
        args.analyse_parser.error(str(exc))
    jobs, memory = _parallel(args)
    files = []
    for path in args.inputs:
        if path.is_dir():
            found = sorted(p for p in path.iterdir() if p.suffix.lower() in SUFFIXES)
            if not found:
                raise ValueError(f"{path} holds no .npy, .npz, .mhd or .mha files")
            files += found
        else:
            files.append(path)
    single = len(files) == 1
    axes = None if args.axes is None else tuple(args.axes)
    out = args.out or Path("results")
    tag = folder_tag(factor, method)  # keeps downsampled results apart from full-resolution ones
    inputs = [Input(p, axes, out=args.out if single else None) for p in files]
    results = analyse_files(
        inputs,
        out,
        voxel_um=args.voxel_um,
        solid_density=args.solid_density,
        invert=args.invert,
        downsample_factor=args.downsample,
        downsample_method=args.downsample_method,
        figure=not args.no_figure,
        labels=args.labels,
        jobs=jobs,
        memory=memory,
        resume=args.resume,
    )
    failed = {path: error for path, error in results.items() if isinstance(error, str)}
    if single:
        (path, result) = next(iter(results.items()))
        folder = args.out or out / (files[0].stem + tag)
        if failed:
            raise SystemExit(f"error: {path}: {failed[path].removeprefix('ValueError: ')}")
        print("\n" + result.summary())
        written = sorted(p.name for p in folder.iterdir() if p.is_file())
        print(f"\nWritten to {folder}: {', '.join(written)}")
        if args.open and not args.no_figure:
            _open(folder / "figure.png")
        return 0
    table = out / f"summary{tag}.csv"
    write_table(results, table)
    print(f"\n{len(results) - len(failed)} of {len(results)} files done; one folder each in "
          f"{out}, all numbers in {table}")  # fmt: skip
    for path, error in failed.items():
        print(f"  FAILED {path}: {error}")
    return 1 if failed else 0


def _validate(args) -> int:
    from .validation import generate, run, validation_cases

    validation_cases(args.size)  # check the size before writing anything
    if args.regenerate or args.generate_only or not _volumes_current(args.dir, args.size):
        generate(args.dir, args.size, args.raw)
        print(f"Wrote the test volumes and manifest.json to {args.dir}")
    if args.generate_only:
        return 0
    jobs, memory = _parallel(args)
    ok = run(args.dir, figures=not args.no_figures, jobs=jobs, memory=memory)
    if args.open and not args.no_figures:
        _open(args.dir / "figures" / "overview.png")
    return 0 if ok else 1


# --- helpers -----------------------------------------------------------------------------------


def _volumes_current(directory: Path, size: int) -> bool:
    """Is there a manifest.json for this size and version of the case set, with all its volumes?
    False for a missing, damaged or outdated manifest, or a missing volume: they are written again.
    """
    from .validation import MANIFEST_FORMAT

    try:
        written = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        return (
            written["size"] == size
            and written["format"] == MANIFEST_FORMAT
            and all((directory / case["files"]["npy"]).is_file() for case in written["cases"])
        )
    except (OSError, ValueError, KeyError, TypeError):  # incl. JSON that is not a manifest
        return False


@contextlib.contextmanager
def _plain_warnings():
    """Show warnings of the library as ``warning: text`` on stderr, without the source line of the
    call (which would be a line of this file) that Python adds by default."""

    def show(message, *_args, **_kwargs):
        print(f"warning: {message}", file=sys.stderr)

    with warnings.catch_warnings():
        warnings.showwarning = show
        yield


def _open(path: Path) -> None:
    """Open a file with the default program of the operating system."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False)
    except OSError as exc:
        print(f"could not open {path}: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
