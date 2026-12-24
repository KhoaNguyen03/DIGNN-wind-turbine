# Data

The dataset is not in this repository (157 MB, above GitHub's 100 MB file limit). Put this file here:

`wind-farm-1-signals-labeled-multiclass_v2_2016_2017.csv`

SHA-256: `e261ffd254ec5789d45f4ba9e817572b3e9ef563217ecede181f516454111962`

It is based on the EDP Open Data "Wind Farm 1" SCADA signals (10-minute averages) and failure logbooks for 2016 and 2017
(https://www.edp.com/en/innovation/data). Check EDP's licence terms before redistributing the file.

Expected columns: `Turbine_ID` (T01, T06, T07, T11), `Timestamp`, the SCADA signals, and `Target_Label`:

| Label | Meaning | Faults 2016 | Faults 2017 |
|---|---|---|---|
| 0 | normal | | |
| 1 | transformer | 2 | 1 |
| 2 | gearbox | 1 | 1 |
| 3 | generator / generator bearing | 7 | 2 |
| 4 | hydraulic group | 2 | 5 |

Turbine T09 is not included.

TODO (authors): describe how the signals and logbooks were merged into this file, and why T09 was left out.
