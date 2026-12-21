# Make a named sorting

Open the downloaded dataset once. Choose the recording and channel, then run the following from the checkout. Replace the example identifiers with the ones shown in the viewer.

```sh
uv run spike-review sort --recording day --channel A1 --method lrr --name threshold_4_5 --threshold 4.5
```

Choose **Refresh** in the viewer. Select **Sorting → threshold_4_5**, then **Open**. To go back, select **Original** and click **Open**. Original preserves the assignments supplied by the exporter. Every named run starts from voltage and gets its own private review, notes and undo history.

## Requirements

- Use a supported 32 kHz export with the matching cleaned voltage, mask, clock and sorting settings. A core-only download supports review. Attach the matching traces under the same data folder before sorting. The command checks the selected input and reads compressed traces directly.
- Obtain a trusted, compatible Combinato SPC clustering executable separately. Point `SPIKE_REVIEW_SPC` at its absolute path, pass `--spc "/path/to/executable"`, or install it as `spc` on PATH. Run `uv run spike-review doctor` to check discovery. Discovery alone cannot establish binary compatibility. Never run binaries from a dataset.
- A macOS pilot used an existing local SPC executable. The repository does not distribute SPC. Native Windows sorting remains unverified. The viewer works independently of this executable.

## Options

| Option | Meaning |
| --- | --- |
| `--dataset "path to data"` | Override the last folder opened by this reviewer. |
| `--recording`, `--channel`, `--method` | Select one input. Use `si` for spectral interpolation or `lrr` for SI + linear regression reference. |
| `--subject`, `--segment`, `--source-id` | Disambiguate the input. A combined segment retains its original boundaries and time gaps. |
| `--name` | Required local label. Use a fresh name for each variation on a channel. Original is reserved. |
| `--threshold` | Positive multiplier of median absolute valid core voltage divided by 0.6745. Default 5. Lower values generally detect more events. |
| `--polarity` | Cluster `pos`, `neg` or `both` (default). Extraction counts include both signs. A sign needs at least 15 detections to cluster. |
| `--seed` | Positive 31-bit integer. Defaults to the original seed. |
| `--features` | Number of selected wavelet features, 1 through 63. Default 10. |
| `--group-distance` | Positive Combinato MaxDistMatchGrouping value. Default 1.8. |

The channel selector and sequential navigation cover channels with the selected sorting name. Use the same label across channels for a common experiment. Peer plots use the named sorting where available and the original for other channels.

## Provenance and recovery

New exports place a checksummed `sorting_settings.json` beside each `sort.json`. It separates recorded metadata from defaults reconstructed for known legacy layouts and the bundled Combinato revision. Unknown recipes remain reviewable. The runner rejects unsupported recipes. The extractor uses 60-second cores with 100 ms of context on either side within each segment. It rejects events whose guard window crosses a mask or segment boundary. It applies no additional filter or denoising.

Find the reviewer directory with `uv run spike-review doctor`. Completed runs in `new-sortings` include settings, input identities, software versions, binary checksum, event file, catalogs, logs and a result manifest. Keep logs private as they can contain local paths. Failed or interrupted runs remain in hidden `.work-*` directories for diagnosis. Only completed directories appear in the viewer. Moving the dataset preserves matching by ID. Re-exporting changed baseline data can produce a different ID.

For a colleague to try the same settings, share the command and source ID through an approved channel. Check the recorded binary and dependency versions when comparing results. Different builds can affect clustering.
