"""Numerical calculations independent of Qt and browser state."""


def autocorrelogram(times, max_lag_ms=200, bin_ms=1):
    """Correlate time-binned event counts and exclude each event's self-pair."""
    if bin_ms <= 0 or max_lag_ms < 0 or max_lag_ms % bin_ms:
        raise ValueError("Lag must be nonnegative and divisible by a positive bin width.")
    import numpy as np
    from scipy.fft import irfft, next_fast_len, rfft

    times = np.asarray(times, dtype=float)
    times = times[np.isfinite(times)]
    counts = np.zeros(max_lag_ms // bin_ms + 1, dtype=np.int64)
    if not len(times):
        return counts
    bins = np.floor((times - times.min()) / bin_ms).astype(np.int64)
    # On sparse recordings count only occupied pairs within the visible lag.
    # Multiplicity preserves same-bin ordered pairs and repeated timestamps.
    if len(times) * 4 < bins.max():
        occupied, weights = np.unique(bins, return_counts=True)
        ends = np.searchsorted(occupied, occupied + len(counts))
        widths = ends - np.arange(len(occupied))
        # Bound temporary pair arrays independently of the recording duration.
        if widths.sum() <= max(1_000_000, bins.max()):
            rows = max(1, 65536 // int(widths.max()))
            for start in range(0, len(occupied), rows):
                sizes = widths[start:start + rows]
                left = np.repeat(np.arange(start, start + len(sizes)), sizes)
                right = left + np.arange(len(left)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
                np.add.at(counts, occupied[right] - occupied[left], weights[left] * weights[right])
            counts[0] -= len(times)
            return counts
        del occupied, weights, ends, widths
    train = np.bincount(bins).astype(float)
    length = min(len(counts), len(train))
    # Only the requested lags need protection from circular wraparound.
    nfft = next_fast_len(len(train) + length - 1, real=True)
    spectrum = rfft(train, n=nfft)
    del train
    np.square(spectrum.real, out=spectrum.real)
    np.square(spectrum.imag, out=spectrum.imag)
    spectrum.real += spectrum.imag
    spectrum.imag = 0
    correlation = irfft(spectrum, n=nfft, overwrite_x=True)
    counts[:length] = np.rint(correlation[:length]).astype(np.int64)
    counts[0] -= len(times)
    return counts
