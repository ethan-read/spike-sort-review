"""Command-line entry point for Spike Sort Review."""

import argparse
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def executable(value=None):
    path = value or os.environ.get("SPIKE_REVIEW_SPC") or shutil.which("spc")
    if path:
        p = Path(path).expanduser().resolve()
        if p.is_file() and os.access(p, os.X_OK):
            return p


def sorting_arguments(parser):
    parser.add_argument(
        "--dataset", type=Path, help="defaults to the last folder opened in the viewer"
    )
    for key in ("recording", "channel", "name"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--method", choices=("si", "lrr"), required=True)
    for key in ("subject", "segment", "source-id"):
        parser.add_argument("--" + key)
    parser.add_argument(
        "--threshold",
        type=float,
        default=5.0,
        help="multiple of robust noise (default 5)",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--features", type=int, default=10, help="wavelet features (1 to 63)"
    )
    parser.add_argument(
        "--group-distance",
        type=float,
        default=1.8,
        help="Combinato MaxDistMatchGrouping",
    )
    parser.add_argument("--polarity", choices=("both", "pos", "neg"), default="both")
    parser.add_argument(
        "--spc", type=Path, help="trusted local SPC clustering executable"
    )


def doctor():
    """Check the local environment without starting the review interface."""
    checks = []

    def record(name, passed, detail):
        checks.append(passed)
        print(f"{'OK' if passed else 'FAIL'}  {name}: {detail}", flush=True)

    record("Python", sys.version_info[:2] == (3, 11), sys.version.split()[0])
    for distribution in (
        "numpy",
        "scipy",
        "PyWavelets",
        "matplotlib",
        "PyQt5",
        "tables",
        "blosc2",
        "h5py",
        "pandas",
        "neo",
        "platformdirs",
    ):
        try:
            record(distribution, True, importlib.metadata.version(distribution))
        except importlib.metadata.PackageNotFoundError:
            record(distribution, False, "not installed")

    try:
        with tempfile.TemporaryDirectory(prefix="spike-review-doctor-") as temp:
            env = os.environ.copy()
            env["QT_QPA_PLATFORM"] = "offscreen"
            env["MPLCONFIGDIR"] = str(Path(temp) / "mpl")
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from PyQt5.QtWidgets import QApplication; "
                    "from spike_review.combinato_browser.window import SessionBrowser; "
                    "app = QApplication([]); app.processEvents()",
                ],
                cwd=temp,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            record(
                "Qt offscreen plugin",
                result.returncode == 0,
                "available"
                if result.returncode == 0
                else (result.stderr.strip()[-500:] or f"exit {result.returncode}"),
            )
    except (OSError, subprocess.SubprocessError) as exc:
        record("Qt offscreen plugin", False, str(exc))

    try:
        import h5py
        import numpy as np
        import tables

        with tempfile.TemporaryDirectory(prefix="spike-review-hdf-") as temp:
            path = Path(temp) / "test.h5"
            values = np.arange(5)
            with h5py.File(path, "w") as handle:
                handle["values"] = values
            with tables.open_file(path, "r") as handle:
                actual = handle.root.values.read()
            if not np.array_equal(values, actual):
                raise ValueError("HDF5 values differ after reading")
        record("HDF5 round trip", True, "passed")
    except Exception as exc:
        record("HDF5 round trip", False, str(exc))

    try:
        from .combinato_browser.runtime import PROJECT_ROOT

        PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=PROJECT_ROOT):
            pass
        record("Reviewer state", True, str(PROJECT_ROOT))
    except (OSError, ImportError) as exc:
        record("Reviewer state", False, str(exc))

    sorter = executable()
    print(f"INFO  Optional sorter: {sorter or 'not found'}")
    return 0 if all(checks) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="spike-review")
    commands = parser.add_subparsers(dest="command")
    opening = commands.add_parser("open", help="open a dataset folder")
    opening.add_argument("folder", type=Path)
    opening.add_argument(
        "--core-only",
        action="store_true",
        help="skip voltage verification until Refresh",
    )
    commands.add_parser("doctor", help="check the local environment")
    export = commands.add_parser("export", help="convert trusted legacy sorting runs")
    export.add_argument("root", type=Path)
    export.add_argument("destination", type=Path)
    export.add_argument(
        "--run",
        action="append",
        nargs=2,
        metavar=("NAME", "SEGMENT_FOLDER"),
        required=True,
    )
    export.add_argument("--channel", action="append", default=[])
    mode = export.add_mutually_exclusive_group()
    mode.add_argument("--core-only", action="store_true")
    mode.add_argument(
        "--npy",
        action="store_true",
        help="write uncompressed voltage for older viewers",
    )
    export.add_argument(
        "--automatic",
        action="store_true",
        help="use original automatic groups and labels instead of saved review choices",
    )
    export.add_argument("--warning", default="")
    results = commands.add_parser(
        "export-results",
        help="export lightweight metadata, event-time lists and summary plots for Git",
    )
    results.add_argument("dataset", type=Path)
    results.add_argument("destination", type=Path)
    for flag in ("subject", "recording", "channel", "method"):
        results.add_argument("--" + flag, action="append", default=[])
    results.add_argument(
        "--candidates-only",
        action="store_true",
        help="export only populated MU and SU groups",
    )
    plot_mode = results.add_mutually_exclusive_group()
    plot_mode.add_argument(
        "--all-plots",
        action="store_true",
        help="also render summary PNG plots for artifact and unassigned groups",
    )
    plot_mode.add_argument(
        "--no-plots",
        action="store_true",
        help="skip PNG plot generation",
    )
    results.add_argument(
        "--include-notes",
        action="store_true",
        help="include matching reviewer notes (shared-notes.json) and confidence",
    )
    results.add_argument("--author", default="", help="signature appended to exported notes")
    results.add_argument(
        "--use-baseline",
        action="store_true",
        help="ignore local review edits and export dataset baseline groups/types",
    )
    results.add_argument(
        "--replace",
        action="store_true",
        help="replace a previous export in destination while preserving .git and other files",
    )
    commands.add_parser("validate", help="verify exported files").add_argument(
        "folder", type=Path
    )
    sorting_arguments(
        commands.add_parser(
            "sort", help="create a named local sorting from cleaned voltage"
        )
    )
    args = parser.parse_args(argv)
    if args.command == "sort":
        try:
            from . import sorting

            sorting.run(args)
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            TypeError,
            IndexError,
            OverflowError,
        ) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "export-results":
        import json
        from . import results_export

        try:
            result = results_export.export_results(
                args.dataset,
                args.destination,
                subjects=args.subject,
                recordings=args.recording,
                channels=args.channel,
                methods=args.method,
                candidates_only=args.candidates_only,
                plots=not args.no_plots,
                all_plots=args.all_plots,
                include_notes=args.include_notes,
                author=args.author,
                use_baseline=args.use_baseline,
                replace=args.replace,
            )
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            IndexError,
            OverflowError,
        ) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        return 0
    if args.command in ("export", "validate"):
        import json
        from . import exporter

        try:
            result = (
                exporter.validate(args.folder)
                if args.command == "validate"
                else exporter.export(
                    args.root,
                    args.destination,
                    args.run,
                    args.channel,
                    args.core_only,
                    args.warning,
                    npy=args.npy,
                    automatic=args.automatic,
                )
            )
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            IndexError,
            OverflowError,
        ) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "doctor":
        return doctor()
    from .inventory import launch

    return (
        launch(args.folder, voltage=not args.core_only)
        if args.command == "open"
        else launch()
    )


if __name__ == "__main__":
    raise SystemExit(main())
