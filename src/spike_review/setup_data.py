"""Install downloaded review components without overwriting existing data."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from zipfile import BadZipFile, ZipFile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install(downloads, destination):
    source = Path(downloads).expanduser().resolve(strict=True)
    root = Path(destination).expanduser().resolve()
    if not source.is_dir() or root.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError(
            "Choose a downloads folder and a data destination outside the checkout."
        )
    core = source / "core.zip"
    if not core.is_file() and not (root / "core/checksums.json").is_file():
        raise ValueError(
            "Choose the folder containing core.zip for the first installation."
        )
    archives = sorted(
        p
        for p in source.glob("traces-*.zip")
        if re.fullmatch(r"traces-(?:subject-[0-9]+-)?(?:si|lrr)\.zip", p.name)
    )
    if core.is_file():
        archives.insert(0, core)
    notes = source / "shared-notes.json"
    sums = source / "SHA256SUMS.txt"
    expected = {}
    if sums.is_file():
        for line in sums.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                checksum, name = line.split(maxsplit=1)
                expected[name.lstrip("*")] = checksum.lower()
    root.mkdir(parents=True, exist_ok=True)
    for path in archives + ([notes] if notes.is_file() else []):
        name = path.stem if path != notes else path.name
        target = root / name
        if target.is_symlink():
            raise ValueError(f"Refusing linked destination {target}")
        if path.name in expected:
            print(f"Checking {path.name}", flush=True)
            if digest(path) != expected[path.name]:
                raise ValueError(
                    f"Checksum mismatch for {path.name}. Download it again."
                )
        else:
            print(f"No external checksum supplied for {path.name}.")
        with tempfile.TemporaryDirectory(dir=root, prefix=".install-") as tmp:
            staged = Path(tmp) / name
            if path == notes:
                from .datasets import shared_notes

                shared_notes(path)
                shutil.copyfile(path, staged)
            else:
                with ZipFile(path) as archive:
                    files = [
                        entry for entry in archive.infolist() if not entry.is_dir()
                    ]
                    if (
                        shutil.disk_usage(root).free < sum(f.file_size for f in files)
                        and not target.exists()
                    ):
                        raise ValueError(f"Insufficient disk space for {path.name}")
                    if target.is_dir() and (
                        target / "checksums.json"
                    ).read_bytes() == archive.read(name + "/checksums.json"):
                        print(f"Already installed {name}")
                        continue
                    if target.exists():
                        raise ValueError(
                            f"Different data already exists at {target}. Choose another destination."
                        )
                    print(f"Extracting {path.name}", flush=True)
                    for entry in files:
                        parts = entry.filename.split("/")
                        if (
                            parts[0] != name
                            or len(parts) not in (2, 3)
                            or any(
                                not re.fullmatch(
                                    r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", part
                                )
                                or Path(part).is_reserved()
                                for part in parts
                            )
                        ):
                            raise ValueError(
                                f"Unexpected archive layout in {path.name}"
                            )
                        out = Path(tmp).joinpath(*parts)
                        out.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(entry) as inp, out.open("xb") as dest:
                            shutil.copyfileobj(inp, dest, 1024 * 1024)
                index = staged / "checksums.json"
                actual = {
                    p.relative_to(staged).as_posix(): digest(p)
                    for p in staged.rglob("*")
                    if p.is_file() and p != index
                }
                if not actual or actual != json.loads(index.read_bytes()):
                    raise ValueError(f"Invalid contents in {path.name}")
            if target.exists():
                if target.is_file() and digest(target) == digest(staged):
                    continue
                raise ValueError(
                    f"Preserved existing {target}. Check versions before replacing it."
                )
            staged.rename(target)
    print(f"Review folder: {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("downloads", type=Path)
    parser.add_argument(
        "--destination", type=Path, default=Path.home() / "SpikeReviewData"
    )
    args = parser.parse_args()
    try:
        install(args.downloads, args.destination)
    except (BadZipFile, OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Setup stopped. {error}\n")
