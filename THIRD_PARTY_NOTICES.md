# Third-party source

[Combinato](https://github.com/jniediek/combinato/tree/91bbf02c8eebadba3314e1ccaa0a928216cc5471) by Johannes Niediek is included under the [MIT license](vendor/combinato/LICENSE.txt). The license applies to that component. No license for the original lab code has been selected in this stage.

The upstream project requests citation of Niediek J, Boström J, Elger CE, Mormann F (2016), [Reliable Analysis of Single-Unit Recordings from the Human Brain under Noisy Conditions: Tracking Neurons over Hours](https://doi.org/10.1371/journal.pone.0166598), *PLOS ONE* 11(12), e0166598. The original copyright and permission notice is included in the distribution.

The snapshot under vendor/combinato includes the tracked Python, Qt UI and Cython source in the combinato package and four command scripts. It includes the lab's working-tree changes in three files.

- `cluster/create_groups.py` refuses destructive automatic regrouping of curated sorts.
- `guisort/sessions.py` passes the staging callback through the save path.
- `manager/manager_cat.py` stages saves, snapshots live HDF5 catalogs through PyTables on Windows to respect file locks, manages handle recovery and handles singleton event selections.

A historical patch covering only the manager is insufficient. Preserve all three changes when rebasing. Compiled extensions, SPC binaries, generated options, installed packages and logs are excluded. Review provenance, distribution terms and platform compatibility before including native components. Review the GUI dependency licenses and obtain a lab licensing decision before distribution.

Stage 2 uses packaged default options in `combinato/__init__.py`, disables file logging and compiled correlograms there, and removes ambient Python configuration loading from `extract/extract_spikes.py`. The manager no longer searches neighboring or launch directories for acquisition headers at startup. Missing optional thresholds are logged at information level. Raw inputs are resolved through the viewer manifest.
