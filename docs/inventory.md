# Component inventory

The complete baseline consists of 34 application and support files plus 14 test modules. The source map below records the original migration inventory. Historical counts describe the initial selection and private baseline. Synthetic fixtures are used for repository tests.

## Current workflow

Run `uv run spike-review` to review the last dataset or the default `~/SpikeReviewData` folder, or `uv run spike-review open "<folder>"` to open it directly. Click **Refresh** after changes. Dataset inputs are read-only and reviewer state is stored per user. See [Dataset format](dataset-format.md) and [Installation](installation.md).

## Stage 1 source map

| Responsibility | Components | Treatment |
|---|---|---|
| Application | combinato_session_browser, combinato_browser package, window, widgets, session, tasks, messages | Preserve launch and lifecycle behavior. Replace imports during packaging. |
| Host setup | runtime | Held. Replace local installation, temporary directories, import path edits and working-directory changes. |
| Dataset discovery | catalog, navigation | Held. Extract folder, processing label, channel and session rules into a compatibility adapter and manifest fields. |
| Recording details | recording, methods | Held. Convert channel-specific references, acquisition assumptions and known exclusions into verified metadata. Preserve warnings. |
| Curation | curation, manual, notes, note_store | Keep transaction and undo behavior. Move writes out of source sortings and replace path-derived IDs before sharing. |
| Waveforms | thumbnails, extended_cluster_thumbnails, generate_combinato_thumbnails, waveform_projection_pane | Preserve deterministic sampling, scale and PCA. Separate the write-capable backfill tool from read-only viewing. |
| Trace access | individual_events, trace_windows, wire_means, wire_store, wire_panel | Keep bounded reads. Gate continuous waveform requests and resolve optional inputs relative to dataset roots. |
| Evidence | calculations, timeline, overlap, combinato_rate_trace, combinato_mask_regions, combinato_cross_channel_overlap, mask_io | Preserve time bases, fingerprints and mask semantics. Separate derived files from inputs. |
| Neuralynx | neo_valid_samples, neo_multisegment_valid_samples | Optional packet readers. Test valid counts and gaps against the selected Neo version. |
| Sorting | Combinato package plus css-extract, css-prepare-sorting, css-cluster, css-combine | Source only. Keep generated run scripts in the research archive. The named sorting command uses packaged modules and a separately installed SPC executable. |

Held tests cover browser services, sessions, manual edits, recording information, overlap, wire means and extended thumbnails. Replace project-specific examples with synthetic identities and restore dependent tests together. Retain all underlying timing, exclusion and curation assertions.

## Environment inventory

Observed on the original macOS host with Python 3.10.5. These versions document the baseline and do not constitute a portable lockfile.

| Function | Observed distributions |
|---|---|
| Desktop | PyQt5 5.15.10, Matplotlib 3.8.2 |
| Arrays, signal processing and PCA | NumPy 1.26.4, SciPy 1.15.3, PyWavelets 1.6.0 |
| HDF5 | tables 3.10.1, h5py 3.15.1 |
| Packet reading | Neo 0.14.2 |
| Additional upstream paths | pandas 2.3.3, external SPC command for sorting |

The original upstream package expected generated options and searched the working directory for local Python configuration. The packaged viewer now uses bundled defaults. The optional compiled correlogram has a Python fallback. Check native dependencies separately on both target operating systems. The observed Windows clustering program is a 32-bit executable despite its filename.

## Distribution boundaries

| Location | Contents |
|---|---|
| Software repository | Reviewed code, upstream notices, synthetic tests and generic documentation |
| Restricted core bundle | Approved event times and waveforms, automatic assignments, match codes, thresholds, units, segment timing, exclusions and provenance. Extended thumbnails are optional. |
| Restricted trace supplements | Separately authorized cleaned traces, masks, clock mappings and optional original acquisition files |
| Reviewer workspace | Editable copies, histories, notes, confidence, selections, derived reports, new runs and explicit review exports |
| Private research archive | Original inputs and outputs, backups, generated scripts, exploratory analyses, logs, reports, project instructions and identifiable metadata |

A review folder may already include manual assignments. Never assume it is an automatic baseline. Inspect HDF5 attributes, nested manifests and embedded paths before any export. Preserve excluded runs as provenance. Do not upload real data to this repository.

## Stage 2 implementation

The five held modules are restored. The seven previously held test modules retain their regression cases with synthetic identities. All 184 legacy cases are part of the portable suite. The compatibility catalog is used by regression fixtures. The public entry point uses the manifest inventory. The reader and per-user copies are in `datasets.py`. The Qt selection, refresh and verification workflow is in `inventory.py`. The console and environment checks live in `cli.py`.

Stage 3A adds export and validation of trial snapshots in `exporter.py`. See [export instructions](export.md). Automated sorting, review exchange and publication remain separate milestones.
