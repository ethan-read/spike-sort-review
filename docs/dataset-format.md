# Local dataset format

The current reader is [datasets.py](../src/spike_review/datasets.py). It scans the chosen folder recursively for UTF-8 `sort.json` and optional `trace.json` manifests with `schema: 1`. Use a separate folder for authorized data. The examples below use fictional identifiers and illustrative hashes.

## Sort manifest

For example, `wire-a/sort.json` could contain

```json
{
  "schema": 1,
  "id": "example-sort-wire-a",
  "name": "Example sorting",
  "run_id": "example-run",
  "subject": "example-subject",
  "recording": "example-session",
  "channel": "wire-a",
  "sample_rate_hz": 32000,
  "time_origin": "ms_from_first_retained_sample",
  "segments": [
    {"time_start_ms": 0, "sample_count": 32000, "source_start_sample": 0},
    {"time_start_ms": 1500, "sample_count": 32000, "source_start_sample": 48000}
  ],
  "events": "events.h5",
  "sortings": {"pos": "sort_pos.h5"},
  "source": {
    "id": "example-trace-wire-a",
    "name": "Example processed trace",
    "uv_per_count": 0.2,
    "processing": "example-filter-v1",
    "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
  }
}
```

Give each channel sorting a unique `id`. Use the same ID for both signs of that channel and include both `pos` and `neg` in `sortings` when present. Use a shared `run_id` across wires of the same run. Display names may repeat, so IDs distinguish otherwise identical names. Keep IDs and source files stable to preserve review identity.

Paths are relative to the manifest directory, use forward slashes, and must resolve inside the selected folder. Files are read-only. Do not include executable configuration. Segment counts describe the concatenated retained samples. Include the integer `source_start_sample` for each segment in both manifests. Preserve gaps in `time_start_ms` and keep the first segment at zero.

The event HDF5 file contains `pos/times` and `pos/spikes` for positive events, and corresponding `neg` datasets for negative events when used. Waveforms are rows of `spikes` and align with `times`. Each sorting HDF5 file has a `sign` attribute and `index`, `classes`, `matches`, `groups` and `types` datasets in Combinato format. Indices refer to rows of the corresponding event arrays.

## Optional trace

A stored-event review can open without a continuous trace. To enable trace evidence, add a `trace.json` in the selected tree with the ID referenced by `source.id`. For the example above it could contain

```json
{
  "schema": 1,
  "id": "example-trace-wire-a",
  "name": "Example processed trace",
  "subject": "example-subject",
  "recording": "example-session",
  "channel": "wire-a",
  "sample_rate_hz": 32000,
  "time_origin": "ms_from_first_retained_sample",
  "segments": [
    {"time_start_ms": 0, "sample_count": 32000, "source_start_sample": 0},
    {"time_start_ms": 1500, "sample_count": 32000, "source_start_sample": 48000}
  ],
  "voltage": "processed.npy",
  "uv_per_count": 0.2,
  "processing": "example-filter-v1",
  "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
}
```

The voltage must reproduce the exact processed sorting input, a one-dimensional little-endian int16 array with the sum of the segment sample counts. The example uses legacy NPY storage. For NPY, replace the example hash with the file's lowercase SHA-256 in both manifests. Identity, calibration, processing and segment timing must agree. A transformed copy cannot serve as the sorting input.

An optional `packet_clock_sha256` records the packet clock fingerprint. Cross-wire comparisons require matching verified clock and timing information and a shared run ID. Equal sample rates alone do not establish a common clock. Duplicate trace IDs are ambiguous and prevent trace attachment.

## Optional supplements

A sort may reference a relative raw NCS file with `raw` and its `raw_sha256`. A boolean NPY mask or a compressed HDF5 mask in the mask_io format may be referenced with `mask` and `mask_sha256` in `sort.json`. Keep the referenced files inside the selected tree. These supplements require matching provenance and do not replace the processed trace.

Optional stored thumbnails sit beside `sort.json` under `thumbnails/<sign>/`, for example `thumbnails/pos/class_001_minus1_5_plus1_5ms.npz`. Use matching sign and class identifiers.

## Limits

The [trial exporter](export.md) converts supported local sorting folders. The viewer does not convert folders on open. Availability depends on the selected channel and verified inputs. Preserve source metadata when moving a dataset, then refresh the inventory. Review edits are stored separately in the per-user application directory. Keep private data and exports outside the software repository.

## Timing and validation rules

Timestamps are milliseconds from the first retained sample. Stored waveform amplitudes are in µV. Omit `segments` if the retained intervals are unknown. In that case rates, Fano and alignment with continuous voltage or other wires are unavailable. The viewer uses inline numeric HDF5 arrays. External links and virtual datasets are unsupported. Supply only approved, trusted lab files.

For a common Neuralynx packet clock, hash all packet timestamps in microseconds followed by all valid-sample counts, each encoded as a little-endian signed 64-bit array. Store the same lowercase SHA-256 in both manifests. The reader compares supplied clock evidence and source offsets across channels. It recomputes the clock for a raw NCS attachment. The mask is one boolean per retained sample, with true meaning valid. File hashes include NPY headers. Set `transformed` to true on a derived substitute to prevent attachment as an exact input.

A run may include many channels but only one sort per subject, recording, segment and channel. Use a new run ID for an alternative sorting. The optional `segment`, `bandpass` and `warning` fields are display text on the sort. Extended thumbnails use 97 samples at 32 kHz. Otherwise the viewer uses the stored waveform extent. Refresh after changing optional files. Leave open files in place during analysis.

## Fast exclusion checks

New exports can include an optional `excluded_sample_ranges_v1` dataset inside each compressed mask HDF5 file. Its signed 64-bit integer rows are start-inclusive, stop-exclusive intervals in the concatenated sample array. The original boolean mask remains authoritative. The exporter checks the index against those samples, and the mask checksum covers both. The viewer splits intervals at segment boundaries before applying clock offsets.

Older masks work unchanged. The viewer builds the index on demand and shares it between the timeline and stacked waveform calculations. It keeps at most 32 indices of up to 1 MiB each in memory. If the ranges exceed that limit, it uses direct sample access. Changing a verified mask requires refreshing the recording.

## Lossless voltage storage

New exports set `storage` to `blosc2-100ms-v1`, `voltage` to `voltage.srv` and `chunk_samples` to the sample rate divided by ten, rounded to the nearest integer with ties to even. Missing `storage` means NPY. The concatenated sample order is unchanged. Storage blocks carry no timing meaning and may span a segment boundary. The segment table still determines which waveform windows are valid.

The little-endian header contains eight ASCII bytes `SRVOLT01`, the unsigned 64-bit sample count and the unsigned 32-bit chunk length in samples. Each independent Blosc2 buffer uses two-byte elements, Bitshuffle and Zstandard level 5. The final block contains only remaining samples. The file ends with one unsigned 64-bit absolute byte offset per block followed by the offset of the index itself.

The component's `checksums.json` covers the actual compressed files. The source and trace `sha256` fields cover the canonical uncompressed NPY v1.0 header (flat `<i2`, C order) and samples. This keeps source IDs stable across export options. The viewer streams through the samples for verification and reuses the result while the file is unchanged in the session. Interactive reads cache up to 8 MiB of decoded samples per trace across at most eight traces. No expanded voltage file is written.

## On-demand phase plot

**Generate phase plot** uses group times, a verified validity mask and a separate verified raw wire with a matching packet clock and intervals. The viewer supports 32 kHz recordings with `provenance.waveform_guard_samples` equal to `[-24, 50]`. Set `phase_reference` in the sort manifest to the channel name of that wire. If omitted, the viewer can use a single unambiguous compatible reference. Hover over the button to see the reference. No saved phase report is read or required.

## Optional movement data

The **Place fields** tab needs player positions in a `behavior` folder beside `core`. Each session has a `behavior.json` and a `positions.h5` holding one x, y, z row per millisecond. `start_ms` is on the packet clock of the recording. To create the folder from preprocessed `<subject>/<recording>/behav.parquet` files, run

```sh
uv run --locked --with "pyarrow<22" python -m spike_review.import_behavior "path to processed" "$HOME/SpikeReviewData"
```

The import copies the files and never replaces an existing `behavior` folder. A session is offered when its subject matches and its time overlaps the recording. The sort needs its verified `clock.npz`.

Each detection counts separately, even when several share a position. The viewer checks the exact event time against the recording and exclusion intervals before choosing the nearest position sample. A tie goes to the later sample. Each position represents the millisecond centered on its timestamp, weighted by the fraction recorded and unmasked. The firing rate map divides spikes by time per voxel after smoothing both. Only recorded and unmasked time counts. The tab does not test whether the spatial tuning is significant.

## Optional sorting recipe

New core exports add `method_id` (`si`, `lrr` or null) and `sorting_settings_sha256` to the manifest. The digest covers the adjacent UTF-8 `sorting_settings.json`. Schema 1 stores the method, recorded provenance and reconstructed defaults separately. A null defaults field means review only. See [named sorting](sorting.md) for requirements.

The viewer discovers local variants under the reviewer workspace using completed `result.json` manifests. Both the original sorting ID and source trace ID must match. The dataset validator checks the downloaded files independently of local experiments.
