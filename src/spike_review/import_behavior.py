"""Copy preprocessed behavior into a review dataset. Reading Parquet needs pyarrow<22."""

import argparse
from pathlib import Path
import tempfile

import h5py
import pandas as pd

from .exporter import checksum, hashes, write_json
from .movement import MANIFEST, TIME_ORIGIN

COMPONENT = "behavior"
TIME = "ts"
POSITION = ["x_position", "y_position", "z_position"]


def import_session(source: Path, component: Path) -> None:
    subject, recording = source.parts[-3:-1]
    name = f"{subject}-{recording}"
    behavior = pd.read_parquet(source, columns=[TIME, *POSITION])
    if not behavior[TIME].diff().iloc[1:].eq(1).all():
        raise ValueError(f"Expected one row per millisecond in {name}")
    target = component / name
    target.mkdir()
    positions = target / "positions.h5"
    with h5py.File(positions, "w") as f:
        f.create_dataset(
            "positions",
            data=behavior[POSITION].to_numpy(),
            chunks=(min(65536, len(behavior)), 1),
            compression="gzip",
            shuffle=True,
        )
    write_json(
        target / MANIFEST,
        dict(
            schema=1,
            id=f"{COMPONENT}-{name}",
            name=f"Player position · {recording}",
            subject=subject,
            recording=recording,
            sample_rate_hz=1000,
            time_origin=TIME_ORIGIN,
            start_ms=int(behavior[TIME].iloc[0]),
            sample_count=len(behavior),
            positions=positions.name,
            sha256=checksum(positions),
        ),
    )


def import_behavior(processed: Path, dataset: Path) -> Path:
    """Publish the component only after every session was written."""
    root = Path(dataset).expanduser().resolve(strict=True)
    target = root / COMPONENT
    if target.exists():
        raise ValueError(f"Preserved existing {target}. Move it before importing.")
    sources = sorted(
        Path(processed).expanduser().resolve(strict=True).glob("*/*/behav.parquet")
    )
    if not sources:
        raise ValueError("Expected <subject>/<recording>/behav.parquet files")
    with tempfile.TemporaryDirectory(dir=root, prefix=".install-") as temp:
        staged = Path(temp) / COMPONENT
        staged.mkdir()
        for source in sources:
            print(f"Importing {'/'.join(source.parts[-3:-1])}", flush=True)
            import_session(source, staged)
        write_json(staged / "checksums.json", hashes(staged))
        staged.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed", type=Path)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    print(import_behavior(args.processed, args.dataset))
