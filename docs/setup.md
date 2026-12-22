# Set up Spike Sort Review

## What reviewers need to do

1. Clone [the public application repository](https://github.com/ethan-read/spike-sort-review) or give your agent that link.
2. Download **core.zip** from the lab's restricted file share. Leave it zipped. You can leave everything in Downloads.
3. Give your agent the two folder paths. Copy this message and replace the bracketed text.

> I cloned Spike Sort Review into [repository folder] and downloaded the data into [downloads folder]. Follow docs/setup.md in the repository. Install the viewer, set up the files I have, and launch it. If I only have core.zip, proceed with review.

No manual folder arrangement is needed. Use approved storage for the data. Keep it outside the repository.

## Which files to download

| File | Purpose |
|---|---|
| **core.zip** | Only required download for review. About 660 MB, or 835 MB extracted. Includes stored waveforms, event times, labels, masks and timing. |
| SHA256SUMS.txt | Recommended. Checks any listed downloads you have. Missing optional downloads are fine. |
| shared-notes.json | Optional signed group comments. Your own notes and decisions stay private. |
| traces-subject-*-si.zip | Optional spectral interpolation traces for one subject. |
| traces-subject-*-lrr.zip | Optional SI plus linear regression reference traces for one subject. |

Core alone supports navigation, waveform PCA, group plots, timing-based channel overlap where available, and curation. Matching traces unlock individual events, continuous previews, RMS and wire means where coverage allows. Raw recordings are separate. The viewer works without a sorting executable.

The full dataset takes about 23.6 GB extracted. Allow about 50 GB free before downloading and extracting all ZIPs together. You can add trace bundles later.

## Instructions for the setup agent

Use the paths supplied by the reviewer. Locate the checkout containing `pyproject.toml` and the folder directly containing `core.zip`. Use files from the same release. If uv is missing, install it using the [uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/). The first run needs internet access for Python 3.11 and dependencies. Leave existing Python and Conda environments alone.

Run these commands one at a time in macOS Terminal or Windows PowerShell. Replace the two quoted example paths with actual paths. Stop on errors.

```sh
cd "path to repository"
uv run --locked python -m spike_review.setup_data "path to downloads"
uv run --locked spike-review doctor
uv run --locked spike-review open "$HOME/SpikeReviewData"
```

The setup command checks available archive hashes, extracts recognized ZIPs, verifies each new component against its internal checksums and copies shared notes if present. It leaves the downloads intact. Ignore a missing optional sorter in the diagnostics. Confirm the viewer opens a recording. On later launches run `uv run --locked spike-review` from the repository.

The default layout is the same on both platforms. Only the first component is required.

```text
SpikeReviewData/
  core/checksums.json
  shared-notes.json
  traces-subject-1-si/checksums.json
  traces-subject-1-lrr/checksums.json
```

- If the downloads are in separate folders, run setup first for core and then for each additional folder. On an existing installation, rerun setup with just the new downloads and click **Refresh**. Leave the .srv files compressed.
- If the browser already extracted a ZIP, locate the component folder directly containing `checksums.json`. Copy that entire folder under the data root without overwriting an existing copy. Avoid duplicate wrapper folders. Validate the result with `uv run --locked spike-review validate "$HOME/SpikeReviewData"`.
- For a different approved location, append `--destination "path to data"` to the setup command and use that same path with `spike-review open`.
- On a checksum mismatch, check the release and download the affected file again. Preserve conflicting versions and personal reviews. Never delete or replace data to make setup pass.
