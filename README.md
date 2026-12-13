# How Visualization Methods Treat Missing Data in Medical Time Series


## Requirements

Python 3.14 and the packages in `requirements.txt`:

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

In the commands below, `python` means `.venv/bin/python`. Static export of Plotly figures (Kaleido) needs a
Chromium-based browser.

## Data

No data are included. All six databases are openly available on PhysioNet and are downloaded into `data/`:

```bash
cd analysis
python download.py             # BUT CGM
python download_databases.py   # the other five
```

| Database | Version | Licence |
|---|---|---|
| [BUT CGM](https://physionet.org/content/but-cgm/1.0.0/) | 1.0.0 | CC BY 4.0 |
| [BIG IDEAs](https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/) | 1.1.3 | ODC-By 1.0 |
| [eICU demo](https://physionet.org/content/eicu-crd-demo/2.0.1/) | 2.0.1 | ODbL 1.0 |
| [MIMIC-III Waveform](https://physionet.org/content/mimic3wdb/1.0/) | 1.0 | ODbL 1.0 |
| [VitalDB](https://physionet.org/content/vitaldb/1.0.0/) | 1.0.0 | CC BY 4.0 |
| [CTU-UHB](https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/) | 1.0.0 | ODC-By 1.0 |

Record selection uses fixed random seeds. Please cite the databases as described on their PhysioNet pages.

## Running

Synthetic tests with gaps of known position (folder `synthetic/`):

```bash
python run_tests.py
python altair_modes.py
```

Measurements on the real data (folder `analysis/`), in this order:

```bash
python table_databases.py
python experiments.py
python all_methods.py
python confidence.py but_cgm big_ideas mimic3 vitaldb
python confidence.py eicu
python confidence.py ctu_ctg
python confidence.py rule plotly
python confidence.py rule altair
python confidence.py
python split_ends.py matplotlib
python split_ends.py plotly
python split_ends.py altair
python split_ends.py downsampling
python split_ends.py
python graded_strip.py
python m4_gaps.py matplotlib
python m4_gaps.py altair
python m4_gaps.py plotly
python m4_gaps.py aligned
python m4_gaps.py
python sensitivity.py
python lttb_check.py
python latex_tables.py
```

Results are written to `analysis/results/`. Some steps take a long time.

Figures of the paper (folder `analysis/`), written to `paper_figures/`:

```bash
python fig_gap_widths.py              # Fig. 1
python fig_same_series.py             # Fig. 2
python fig_displays.py                # Fig. 3
python fig_displays_points.py         # the numbers of Fig. 3 as a dot chart
python fig_visibility.py              # Fig. 4
python fig_pixels.py                  # measurements for Fig. 5
python fig_pixels.py compact          # Fig. 5
python fig_graded_strip.py compact    # Fig. 6
```

## Where the results of the paper come from

| In the paper | Script |
|---|---|
| Table II, gaps per database | `table_databases.py` |
| Table IV, gaps surviving processing | `experiments.py`, `split_ends.py downsampling` |
| Errors of filling (RQ2) | `experiments.py` |
| Gaps visible by display, with intervals (RQ3) | `all_methods.py`, `confidence.py`, `split_ends.py`, `graded_strip.py` |
| M4 and NaNM4 (RQ4) | `m4_gaps.py` |
| Sensitivity to thresholds | `sensitivity.py` |
| LTTB and empty values | `lttb_check.py` |
| Synthetic tests | `synthetic/run_tests.py`, `synthetic/altair_modes.py` |

The remaining files are modules used by these scripts. Some of them can also be run on their own
(`measure_gaps.py`, `compare_processing.py`, `compare_displays.py` on BUT CGM only, `visibility_curve.py`
and `widths.py`); their output is not reported in the paper.
