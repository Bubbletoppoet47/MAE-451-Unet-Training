# The numbers behind the report

Copies, unchanged, of the small text, CSV and JSON files that the report's tables and charts were made from. Numbers only: no recordings, no pictures, no LiDAR data and no models.

| Folder | What it holds | Used for |
|---|---|---|
| `filter_test\<run>\` | One folder per Filter test run (`..._max15`, `..._max26`, `..._max10`, `..._max8`; the number is the maximum error in per cent). `summary.json` for all four. `settings.json`, `rounds.csv` and `summary.txt` where the run has them (max15 and max26 have the first two, max15 also has `summary.txt`). | The Filter test tables: how many pictures were kept, the three random and three filtered networks, the test group |
| `size_sweeps\` | `runs_15pct.csv`, `runs_10pct.csv`, `runs_8pct.csv`: one row per network (Speck, Tiny, Nano, Small), as the sweep tool wrote it | The size-sweep table |
| `trainer_diagnostics\` | The Trainer's `lidar_*_diagnostic.txt` files (settings, epoch lines, error by distance) | The network and training-curve charts |
| `figure_data\` | `fig8_networks.csv`, `filter_test_run_numbers.csv`, `facts.json`, written by `report_figures\make_figures.py` | Charts and the dataset table |

## Left out on purpose

- Each Filter test run also wrote `pictures.csv` (one row per picture, 13 to 14 MB) and a `good_dataset` folder (the kept pictures). Neither is here. The chart script `report_figures\make_figures.py` reads `pictures.csv`, so it cannot be re-run from this repository alone; the files it wrote are in `figure_data\`.
- The runs' own folders of models, logs and pictures.

## Things to know when reading these files

- `summary.json` has a field `good_dataset` with a path on the author's computer. It is a leftover and points to nothing here.
- In the three `runs_*.csv` files the column `training_minutes` is not the training time (it reads 0.2 for the 15 % Speck, a run that took about ten minutes of training). `total_minutes` is the whole run's time. The report's size-sweep table gets its Minutes column from the sum of each run's epoch times in the run's own history file, which is not in this repository.
- The recordings are named by the time they started (for example `20261201_172705`). The names are the only thing in these files that points to a recording.
