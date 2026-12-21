# Export a trial review dataset

The exporter reads trusted local processing outputs. A run is a segment folder with a shared `MANIFEST.json`, a packet clock, and one or more `<channel>/combinato/RUN.json` files. A combined recording can be one run. Each channel needs the original event HDF5, automatic catalog tables, a compressed validity mask and the exact sorter input. Close active writers before exporting. Keep all inputs inside the specified research root.

## One channel or a whole recording

The following names are examples. Run the command from the software checkout. Replace the first path with the research root and the second with a **new** directory outside Git. Each run folder is relative to the research root or an absolute path within it.

```sh
uv run spike-review export "/research" "/review/trial-01" --run "Spectral v1" "outputs/day1/spectral/combined" --run "Blocked LR v1" "outputs/day1/lr/combined" --channel A1
uv run spike-review validate "/review/trial-01"
uv run spike-review open "/review/trial-01"
```

- Repeat `--channel` to select multiple wires. The selection applies to every run. Omit it to process every channel with a RUN file in each selected segment folder. Check the reported skipped channels against the recording inventory. A whole-recording export skips channels explicitly recorded as having no clustered polarity. A requested single channel without any clustering fails.
- Repeat `--run` for other segments or methods. Use distinct, stable labels for alternative runs of the same channel. Give a revised pipeline a new name and a fresh destination. Different recordings and channels can use the same method label.
- Use `--core-only` to omit the voltage output. The exporter still reads the exact input once to identify it. To work without any voltage files on the review machine, copy just the **core** directory into an empty folder, retaining its name. Open that parent folder.
- By default, new exports start with your saved cluster-to-group assignments and artifact, multi-unit and single-unit labels. Close the viewer after saving edits before exporting. Use `--automatic` for the original automatic assignments and labels. Existing exports and local review copies remain unchanged.
- Optional `--warning "Provisional processing"` adds a visible caution to every sort. Use short labels and avoid identifying comments.
- The default export stores voltage in lossless 100 ms chunks. At 32 kHz each full chunk contains 3,200 samples. Keep the resulting `voltage.srv` beside its `trace.json`. No separate decompression command or expanded copy is needed. Use `--npy` for older viewers that require uncompressed voltage.
- The command reports file sizes in bytes. Failed exports are staged in temporary storage and never replace a previous snapshot.

## What travels

The **core** directory holds extracted times and stored waveforms, thresholds when present, original detection-to-cluster assignments, saved groups and classifications, original automatic tables, match categories, clock evidence, compressed validity masks, provenance and checksums. Unclustered event arrays are retained when another polarity was clustered. These detections do not become artificial groups. The viewer renders stored samples. Generated extended thumbnails are omitted.

The **traces** directory holds exact cleaned voltage and matching trace identities. Copy it beside **core**, then select Refresh. For selective use the viewer can discover individual trace folders anywhere under the selected parent. The validation command checks a complete exported component. A subset of a traces directory with its original full checksums will fail that check. Export a smaller selection if a separately verifiable subset is needed.

The exporter rebuilds numeric HDF5 arrays from an allowlist. It preserves `groups_orig` and `types_orig` alongside the starting `groups` and `types`. The provenance field `baseline` records `saved_groups` or `automatic`. Detection assignments use `curation/original_classes` when available. Notes, confidence scores, manual event overlays, edit histories, arbitrary HDF5 attributes, scripts, logs and original path strings are excluded. A group consisting exclusively of manual overlay events will not travel with this export. It preserves subject, recording, channel, acquisition timing and selected processing metadata. These files are **restricted scientific data**. Inspect labels, warnings, provenance and authorization before distribution. Checksums detect file changes and do not authenticate the sender.

## Verification and limits

During export, numeric arrays are read back against their sources. Voltage is streamed without requantizing or closing timing gaps. NPZ sources must declare assembly order and calibration. A quantized archive with a transformation record is eligible only when the sorting and target metadata explicitly reference the saved counts. The exporter reports documented pre-sort clipping. It rejects undocumented additional filters, mismatched source maps, inconsistent masks, clock gaps inside a retained segment and missing automatic baselines.

Validation rechecks component inventories, checksums, packet timing, identities, HDF5 structure, mask lengths and available trace links after relocation. A source hash computed today cannot prove what an undocumented historical process read. Use the original provenance to establish that the declared input is authoritative. This tool does not regenerate preprocessing, assess sorting quality, select reference methods or exchange reviews.

## Test separate downloads

The viewer and validator also support three sibling folders, `core`, `traces-si` and `traces-lrr`. Each folder has its own `checksums.json`. Extract the core ZIP into a new directory, then extract either or both optional trace ZIPs into that same directory. Select the parent directory in the viewer. Avoid nesting another copy under it. A single combined `traces` folder is an alternative to the two method folders. Keep the two layouts separate.

For subject downloads, the ZIP name and its top-level folder use the form `traces-subject-91-lrr` or `traces-subject-91-si` for a subject named `subject_91`. Extract each next to `core`. Each includes all available traces for that subject and method. Do not combine overlapping bundles.

## Export lightweight results for a separate Git repository

Keep `core.zip` and voltage traces in separate storage. To publish small review outputs (metadata, event-time lists and 2×2 summary plots — with no thumbnails, HDF5 files, waveforms, or continuous traces) into a separate private results repository:

```sh
uv run spike-review export-results "/path/to/SpikeReviewData" "/path/to/results-repo"
```

- Outputs `manifest.json`, `README.md`, and per-sort `metadata.json`, `events/group_<id>.txt` (plain-text event times in ms, loadable with `numpy.loadtxt(path, comments="#")`), and `plots/group_<id>.png` for populated SU and MU groups.
- Uses your saved local review labels when present, or pass `--use-baseline` to export the dataset's baseline labels.
- Reviewer notes and confidence are excluded by default. Pass `--include-notes --author "Name"` to write matching entries to `shared-notes.json` (in the same format the viewer reads alongside `core/`).
- Filter with repeatable `--subject`, `--recording`, `--channel`, or `--method` flags. Use `--candidates-only`, `--all-plots`, or `--no-plots` as needed.
- Pass `--replace` to update an existing results repository checkout; `.git` and unrelated files are preserved.
