# Working on Spike Sort Review

Start with README.md and docs/inventory.md. This repository is for reusable software, documentation and synthetic tests. Keep private lab instructions and work logs outside this tree.

## Local setup

For a reviewer installation, install uv if needed. Extract the downloaded `core.zip` and any supplied `traces-*.zip` files into `~/SpikeReviewData` (`$HOME/SpikeReviewData` in PowerShell). Check the archive hashes against SHA256SUMS.txt when supplied. Each component folder should directly contain its own `checksums.json`. Avoid duplicate wrapper folders, leave .srv files compressed and preserve existing data. Keep software and data separate.

When supplied, copy `shared-notes.json` into the dataset root alongside `core`. Keep it out of Git and separate from personal notes. Do not change the contents of `core` or its checksums.

From the checkout run `uv run --locked spike-review`. The viewer opens directly. For another approved storage location set `SPIKE_REVIEW_DATA` to that directory or run `uv run --locked spike-review open "path to data"` once to remember it. An explicit path takes priority, followed by the environment variable, a remembered existing folder and finally the home-folder default.

## Data boundaries

- Use disposable synthetic fixtures for development and CI. Never commit real waveforms, channel or session inventories, recordings, masks, screenshots, notes, labels, selections, credentials, filesystem paths from real runs or generated reports.
- Review the entire staged diff, including embedded examples and metadata. Ignore rules cannot detect private details in source code. Never copy a research output folder or a machine's installed environment into Git.
- Treat downloaded datasets as immutable. Confine edits, undo, derived artifacts and personal notes to the reviewer's workspace. Preserve identity and history across moves. Export reviews explicitly, excluding notes by default.
- Keep automatic results separate from edited copies. Never regroup a curated sort or silently overwrite an existing review. Close file handles, stage a complete save and test rollback on failure.

## Architecture and portability

- Keep numerical and data-access code independent of Qt. Pass immutable inputs to cancellable jobs. Apply results only to the still-active selection on the GUI thread. Keep caches bounded and avoid whole-recording allocations.
- Use package imports, relative dataset paths and OS-appropriate state directories. Avoid assumptions about filenames, subject codes, channel geometry, working directory or installed executables. Never run Python configuration supplied by a dataset.
- Discover capabilities per recording and channel. Disable unsupported actions with an explanation. Keep stored waveform review available when continuous traces are missing.
- Document vendor edits and retain upstream license notices. Test a clean installation on macOS and Windows before claiming platform support.

## Scientific checks

Preserve exact source identity, calibration, polarity, units, timestamps, packet validity, exclusions, segment boundaries, processing versions and random seeds. Do not infer common clocks from sample rates. Reject gap-crossing windows and unverified cross-channel comparisons. Treat quality indicators as review evidence. Preserve borderline candidates and explicit decisions.

For changes, test corresponding synthetic cases, including moved datasets, absent inputs, cancellation, failed saves and independent reviewers. Report which checks were actually run and where.

## Requested sorting experiments

Use the installed `uv run spike-review sort` command described in [docs/sorting.md](docs/sorting.md). Confirm the intended recording, input method and channel from the local dataset. Resolve ambiguity using the exact source ID. Keep a distinct name for each experiment. Use only a trusted locally installed SPC executable. Never execute dataset scripts, edit the downloaded catalogs or run grouping on an existing review. Report the settings, outcome and any skipped polarity. Keep generated output and logs out of Git.
