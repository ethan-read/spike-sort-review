"""Spatial firing of one group, following the place_cell_isotropy analysis. No Qt."""

from concurrent.futures import CancelledError
from dataclasses import dataclass
from itertools import product
from threading import Event

import numpy as np

AXES = ("x", "y", "z")
POOL_SIZE = np.array([360, 180, 70])
VOXEL_SIZE = 10
GRID = tuple(int(n) for n in POOL_SIZE // VOXEL_SIZE)
SMOOTHING_RADIUS = 1.5


@dataclass(frozen=True)
class Occupancy:
    """Everything that depends on the movement but not on the selected group."""

    positions: np.ndarray
    usable: np.ndarray
    smooth_dwell: np.ndarray


@dataclass(frozen=True)
class SpatialFiring:
    spikes: np.ndarray
    smooth_rate: np.ndarray
    outside: int


def check(cancel: Event) -> None:
    if cancel.is_set():
        raise CancelledError()


def smooth_counts(
    positions: np.ndarray, cancel: Event, weights: np.ndarray | None = None
) -> np.ndarray:
    """Sum of truncated distance weights around each voxel center."""
    total = np.zeros(np.prod(GRID))
    for start in range(0, len(positions), 200_000):
        block = positions[start : start + 200_000].T / VOXEL_SIZE
        base = np.floor(block).astype(np.int64)
        offset = block - base - 0.5
        squared = {step: (offset - step) ** 2 for step in (-1, 0, 1)}
        for steps in product((-1, 0, 1), repeat=3):
            check(cancel)
            distance = sum(squared[step][axis] for axis, step in enumerate(steps))
            near = np.flatnonzero(distance < SMOOTHING_RADIUS**2)
            cell = base[:, near] + np.array(steps)[:, None]
            inside = ((cell >= 0) & (cell < np.array(GRID)[:, None])).all(axis=0)
            indices = near[inside]
            contribution = np.exp(-0.5 * np.sqrt(distance[indices]))
            if weights is not None:
                contribution *= weights[start + indices]
            total += np.bincount(
                np.ravel_multi_index(cell[:, inside], GRID),
                weights=contribution,
                minlength=len(total),
            )
    return total.reshape(GRID)


def measure_occupancy(
    positions: np.ndarray, exposure_ms: np.ndarray, *, cancel: Event
) -> Occupancy:
    """Weigh time per voxel over the recorded and unmasked milliseconds only."""
    usable = exposure_ms > 0
    return Occupancy(
        positions=positions,
        usable=usable,
        smooth_dwell=smooth_counts(positions[usable], cancel, exposure_ms[usable]),
    )


def divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.zeros(GRID), where=denominator > 0)


def spatial_firing(
    occupancy: Occupancy, spike_ms: np.ndarray, *, cancel: Event
) -> SpatialFiring:
    """Pair spikes with positions by millisecond, then map the firing rate."""
    in_range = spike_ms[(spike_ms >= 0) & (spike_ms < len(occupancy.positions))]
    paired = in_range[occupancy.usable[in_range]]
    check(cancel)
    # Several distinct detections may share the same position sample.
    spikes = occupancy.positions[paired]
    weights = smooth_counts(spikes, cancel)
    return SpatialFiring(
        spikes=spikes,
        smooth_rate=1000 * divide(weights, occupancy.smooth_dwell),
        outside=len(spike_ms) - len(paired),
    )


def project(rate: np.ndarray, visited: np.ndarray, axis: int) -> np.ndarray:
    """Mean rate of the visited voxels along one axis, undefined without any."""
    count = visited.sum(axis=axis)
    total = np.where(visited, rate, 0).sum(axis=axis)
    return np.where(count > 0, total / np.maximum(1, count), np.nan)
