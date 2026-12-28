# Spike Sort Review

Review Combinato spike sortings locally. Each reviewer keeps independent assignments and notes. Continuous voltage is optional. There is no server or shared list of recordings.

## First launch

**Only `core.zip` is required for review.** Download it from the lab file share and leave it zipped. Give your agent the repository and download locations using the [setup instructions and copyable prompt](docs/setup.md). The agent can arrange the files and launch the viewer.

### Manual installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) once. With Git installed, run these commands in macOS Terminal or Windows PowerShell. No GitHub account is required to clone the application.

```sh
git clone https://github.com/ethan-read/spike-sort-review.git
cd spike-sort-review
uv run --locked python -m spike_review.setup_data "$HOME/Downloads"
uv run --locked spike-review open "$HOME/SpikeReviewData"
```

On Windows, you can review and curate existing sorts without installing a clustering executable. If `doctor` reports that the optional sorter is missing, you can continue reviewing.

The first run needs internet access to set up the project's Python 3.11 environment and locked dependencies. Leave your system Python and Conda environment alone. If setup stops before the viewer opens, check that `uv --version` works in a new terminal, then try `uv sync --locked` to see the download or installation error. Once installed, run `uv run spike-review doctor` for local diagnostics.

Replace `$HOME/Downloads` with the folder containing your downloads if necessary. See [setup instructions](docs/setup.md) for optional files and custom storage locations.

The review window opens directly and remembers your last sorting, channel and polarity. Use the top dropdowns and **Open** to switch. Selecting a new recording or segment defaults to **SI + linear regression reference** when available. You can still select SI manually. Click **Refresh** after adding data. With only the core files, you can still review groups and edit labels and notes.

If supplied, place `shared-notes.json` beside the extracted `core` folder and click **Refresh**. Signed comments appear above your private notes only when the original sort, polarity, group and events match. You can replace the shared file without changing any sorting files.

For a custom folder, use `uv run spike-review open "path to data"` once. Add `--core-only` to skip voltage verification until you click **Refresh**.

New voltage exports stay compressed on disk. Open the dataset directly after extracting any outer ZIP. The viewer verifies voltage on first use and reads short sections as needed. Existing NPY datasets still open.

**Prev group** and **Next group** follow the group selector through both polarities and across channels, including Artifacts and Unassigned. They stop at the ends of the selected recording, segment and preprocessing method. **Prev candidate** and **Next candidate** only visit populated MU and SU groups. New exports start with the saved group labels unless the exporter chooses `--automatic`.

**Reset sort…** works on your private reviews. Choose the open session or everything in the attached dataset, including named sortings. The confirmation shows the number of channel sorts. Reset keeps the reserved Artifacts and Unassigned groups, marks groups made entirely of automatic artifact clusters as Artifact, sets other groups to Multi-unit and lowers confidence to Low. Notes and group membership stay intact. Reset clears undo and redo. Recovery copies of changed files stay in the reviewer directory under `outputs/curation_backups`.

## Add movement data

The **Place fields** tab shows where the current group fired: the movement with spikes, a 3D firing rate map in Hz and its projections to the three planes. It needs the optional `preprocessed_behav` folder. Everything else works without it.

1. Set up the core data first, as described above.
2. Download `preprocessed_behav` (about 2.1 GB) from the lab file share. If it arrives as a ZIP, extract it. Keep it outside this repository, for example in Downloads, with this structure:

   ```text
   preprocessed_behav/
     subject_1/
       2020-08-22/behav.parquet
       2020-08-23/behav.parquet
     subject_2/
       2020-10-22/behav.parquet
   ```

3. From this repository, run the import once. Replace the first path if you saved the folder elsewhere.

   ```sh
   uv run --locked --with "pyarrow<22" python -m spike_review.import_behavior "$HOME/Downloads/preprocessed_behav" "$HOME/SpikeReviewData"
   ```

4. Click **Refresh** in the viewer, or open it again. Select a group and then the **Place fields** tab.

The import writes smaller copies (about 360 MB) to `SpikeReviewData/behavior`, beside `core`. Do not put the Parquet files there yourself, because the viewer does not read them directly. Afterwards you can delete the download. Keep the subject and date folder names, since they link each session to its recording.

- **The tab is greyed out.** The open recording has no movement data from the same time. Check that the import finished, then click **Refresh**.
- **The import stops with "Preserved existing".** Movement data is already installed. To replace it, move `SpikeReviewData/behavior` elsewhere first and run the import again.

See the [format details](docs/dataset-format.md#optional-movement-data) for file contents and timing.

## Try a different sorting

With cleaned traces and a separately installed SPC executable, run a named experiment from the terminal. Replace the example recording and channel with your own.

```sh
uv run spike-review sort --recording day --channel A1 --method lrr --threshold 4.5 --name threshold_4_5
```

Click **Refresh**, choose the new name under **Sorting**, then click **Open**. **Original** keeps the supplied sorting. See [sorting setup and options](docs/sorting.md) for prerequisites, method names and parameters. Native Windows sorting still needs validation.

## Scope

Try the [synthetic tutorial](docs/installation.md) or [export and validate a trial dataset](docs/export.md) from supported Combinato runs. Review exchange is a later milestone. Reviewing an existing sort requires no SPC executable.

Keep data in a separate, approved location. Only the application and synthetic tests belong in Git. macOS Apple silicon and Windows x64 are the intended platforms. See [validation status](docs/installation.md#validation-status) before rollout.

- [Local dataset format](docs/dataset-format.md)
- [Component inventory](docs/inventory.md)
- [Development and data protection](AGENTS.md)
- [Combinato source and changes](THIRD_PARTY_NOTICES.md)

## Citations and licensing

**Spike sorting.** This application includes a modified copy of [Combinato by Johannes Niediek](https://github.com/jniediek/combinato/tree/91bbf02c8eebadba3314e1ccaa0a928216cc5471). Please cite the paper requested by the upstream project when reporting results obtained with Combinato.

- Niediek J, Boström J, Elger CE, Mormann F (2016). [Reliable Analysis of Single-Unit Recordings from the Human Brain under Noisy Conditions: Tracking Neurons over Hours](https://doi.org/10.1371/journal.pone.0166598). *PLOS ONE* 11(12), e0166598.

**Preprocessing.** The viewer opens previously processed traces. For analyses using these traces, describe the relevant processing steps and cite the corresponding methods.

- **Spectral interpolation (SI).** Our variant detects narrow peaks in overlapping windows and caps elevated Fourier magnitudes toward the local background while retaining phase. For the related spectrum interpolation method, see Leske S, Dalal SS (2019). [Reducing power line noise in EEG and MEG data via spectrum interpolation](https://doi.org/10.1016/j.neuroimage.2019.01.026). *NeuroImage* 189, 763–776.
- **Linear regression reference (LRR).** Following SI, the blocked regression estimates each target channel's shared voltage from other simultaneous channels and subtracts that estimate. This can also remove shared neural activity. The reference method follows Young D et al. (2018). [Signal processing methods for reducing artifacts in microelectrode brain recordings caused by functional electrical stimulation](https://doi.org/10.1088/1741-2552/aa9ee8). *Journal of Neural Engineering* 15(2), 026014.

Combinato is distributed under the [MIT license](vendor/combinato/LICENSE.txt), copyright © 2015–2020 Johannes Niediek. See [third-party notices](THIRD_PARTY_NOTICES.md) for the source revision and local changes. The lab has not selected a license for its own code. Access to the data is managed separately.
