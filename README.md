# Crossdating of sensor records with clock errors

Code for the method, the comparison methods, and the analyses. The folder contains no data and no results. The data are downloaded from public sources at the first use.

Crossdating finds the true time of the readings of a log with clock errors. The method learns the expected reading of the log from related sensors with correct times, finds the changes of the clock, and determines absolute time from the last entries of the log, whose times are known (the anchor).

## Installation

Python 3.13 on Linux.

```
pip install -r requirements.txt
```

## Demo

```
cd src
python demo.py
```

The demo dates a simulated log of 3,000 entries in less than 10 seconds. Expected output:

```
clock errors in the log        16
changes found by crossdating   16
entries with the correct time  99.8%
mean probability of the offsets 0.996
```

## Use with other data

```python
from crossdate import crossdate
result = crossdate(y, X, S=36, end=known_offsets, A=30)
result['offset']   # the true time of entry t is t + result['offset'][t]
result['conf']     # probability of the offset
```

`y` is the log with `n` entries. `X` contains the related sensors in `n + 2 S` rows, and row `S + s` holds the readings at the true time `s`. `known_offsets` contains the offsets of the last `A` entries.

## Analyses

```
cd src
python analyses.py ANALYSIS [...]
```

Without a name, all analyses run except the adjustment on the development series and sites. The results are written to `results/`. The data (about 200 MB) are stored in `data/` or in the folder given by the environment variable `CROSSDATING_DATA`, and `WORKERS` sets the number of processes (two by default).

| Analysis | Content |
|---|---|
| `development_series`, `development_sites`, `calibration` | adjustment of the methods on separate series and sites |
| `benchmark`, `example` | logs with injected clock errors |
| `components`, `robustness`, `constant_offset` | crossdating without single components, and different clock errors, noise levels, sensors, and anchors |
| `chronologies_and_paths` | three chronologies with three path searches |
| `simulated_logs` | simulated logs |
| `us_and_portuguese_records`, `australia`, `other_records`, `hourly_evidence`, `solar_power_plant` | daylight saving time changes |
| `groups_of_meters`, `additional_path` | electricity meters with one clock |
| `wood` | tree-ring cores with absent rings |
| `columns` | source columns of every series |

`python single_clock_error.py` simulates logs with a single clock error.

## Files

| File in `src/` | Content |
|---|---|
| `crossdate.py` | crossdating |
| `comparison_methods.py` | comparison methods |
| `injected_errors.py` | injected clock errors |
| `datasets.py` | series for the adjustment and for the test |
| `daylight_saving.py` | daylight saving time changes and record of a solar power plant |
| `ring_widths.py`, `wood.py`, `tree_files.txt` | ring widths and dating of wood |
| `single_clock_error.py` | simulated logs with a single clock error |
| `analyses.py` | all analyses |
| `demo.py` | demo |

## Data sources

| Data | Source |
|---|---|
| Electricity, road traffic, solar power, and exchange rates | https://github.com/laiguokun/multivariate-time-series-data |
| Transformers | https://github.com/zhouhaoyi/ETDataset |
| Air quality, bicycles, turbine, building, power consumption, and steelworks | https://archive.ics.uci.edu |
| Weather | https://www.bgc-jena.mpg.de/wetter |
| Pump | https://github.com/waico/SKAB |
| Brain waves | https://www.openml.org |
| US electricity demand | https://github.com/panambY/Hourly_Energy_Consumption |
| Australian electricity demand | https://zenodo.org/records/4659727 |
| Solar power plant | https://github.com/pvlib/pvanalytics |
| Ring widths | https://www.ncei.noaa.gov/products/paleoclimatology/tree-ring |
