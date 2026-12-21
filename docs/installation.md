# Installation and first review

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open a terminal in the cloned repository. Follow [local setup](../AGENTS.md#local-setup), then start with `uv run --locked spike-review`. Initial setup may download Python and scientific packages. For a repeat launch without a network connection after setup, use `uv run --offline --locked spike-review`.

## Synthetic tutorial

From the checkout, these commands create two short fictional channels in a **new** temporary folder and print its location. They work in PowerShell and macOS Terminal.

```sh
uv run python -c "import runpy,tempfile; d=tempfile.mkdtemp(prefix='Review demo '); make=runpy.run_path('tests/portable_fixture.py')['make_run']; make(d,trace=False); make(d,'two','A2'); print(d)"
uv run spike-review open "replace with the printed folder"
```

1. Substitute the path printed by the first command in the second command. The viewer opens directly. Both channels have stored events. Only A2 has a cleaned trace.
2. Open A1. Check the stored waveform duration, interval plots and waveform PCA. Individual events and continuous previews need the identified input. Overlap needs shared clock evidence and events, even without voltage. Wire averages need at least two compatible traces.
3. Switch polarity, move through groups and try a classification change. Use Undo, then add a private note. Reopen the same channel, polarity and group to check persistence. The first group shown can change after reclassification.
4. Select A2 and click **Open**. Try individual events and RMS in the recording information tab. An original-voltage overview requires a separately verified NCS file.
5. Use the toolbar dropdowns and **Open** to switch runs. After adding data, click **Refresh**. First-time verification can take a while. To return to your usual data, open its folder explicitly with the same command.
6. Use `uv run spike-review doctor` to find the reviewer state folder. A separate profile can be selected with the `SPIKE_REVIEW_HOME` environment variable. Keep profiles outside dataset and Git folders. A profile contains private notes, curated catalogs, selections and derived files. Review exchange is not yet implemented.

## Troubleshooting

- **uv fails before launch** — Reopen the terminal, check `uv --version`, free space and network access, and run `uv sync --locked`. If a package or Python download is blocked, ask local IT about approved mirrors or certificates. Preserve the lockfile.
- **An import or GUI fails** — Run `uv run spike-review doctor` and record the failed check. The viewer does not require an external clustering executable.
- **A recording is absent** — Check the [manifest format](dataset-format.md), including IDs, relative paths and polarities. Quote paths containing spaces. A moved dataset retains review identity if its sort IDs and baseline HDF5 files are unchanged.
- **A trace is rejected** — Obtain the exact source ID shown for the sort. Remove duplicate manifests from the selected tree. Renaming or rescaling another voltage file cannot restore alignment.
- **A save fails** — Check workspace permissions and disk space, then retry or undo in the viewer. Close other viewers using the same review. Do not replace the baseline or delete an active lock.

Keep real identifiers, screenshots, paths and notes out of issue reports. Reproduce problems with synthetic data.

## Validation status

| Check | Result |
|---|---|
| Apple silicon macOS, installed wheel | Seven synthetic integration tests passed with native Qt and again offscreen. A separate Cocoa launch check displayed the inventory, opened a sort, changed group, saved a note and recovered it after refresh. |
| Windows x64 | The Windows runner uses Python 3.11 and synthetic datasets to check installation, offscreen Qt navigation, saving and reopening. A colleague still needs to check the visible interface with real data. The external sorter is optional for review. |
| Hosted CI and colleague pilots | The [macOS and Windows workflow](../.github/workflows/ci.yml) runs on pushes and pull requests. Colleague pilots are outstanding. No native sorting support is claimed. |

For development, use `uv run --locked python -m unittest discover -s tests`. Set `QT_QPA_PLATFORM=offscreen` for unattended tests. CI also installs the built wheel outside the checkout and exercises it with synthetic inputs.

The synthetic candidate navigation benchmark on the development Mac took about 40 ms median across five warmed trials, compared with roughly 33 ms in the earlier environment. Profiling placed most time in Matplotlib plot updates. The 160,000-event autocorrelogram peaked at about 44 MiB of traced allocations. These figures do not measure whole-process memory or real-dataset throughput.
