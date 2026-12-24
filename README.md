# DIGNN: early fault warning for wind turbines from SCADA temperatures

DIGNN (attention + LSTM) learns how the 24 temperature sensors of a healthy turbine behave. When the measured
temperatures move away from the prediction, the pipeline raises an alarm for that turbine.

This repository holds the configuration `final_42`: 4-model ensemble (seeds 42-45), 6 h prediction horizon, alarm
threshold chosen on 2016, MACD gate off. These are the defaults of `dignn_pipeline.py`.

## Results (2017, 4 turbines, 9 faults)

Mean and standard deviation of 5 runs. Each run trains its own 4-model ensemble (first seeds 42, 46, 50, 54, 58), so no model is shared.

| | DIGNN, 5 runs | Random alarms, same number per turbine |
|---|---|---|
| Faults with an alarm in the 200 h before | **5.2 ± 0.4 of 9** | 3.4 of 9 (3.7 of 9 if at least 48 h apart) |
| False alerts per turbine-month | 1.56 ± 0.08 | |
| Mean lead time | 130 ± 10 h | 108 h |
| Alarm threshold | 75.4 ± 0.5 °C | |
| Fault type correct (STEP 7) | 4 ± 9 % | |

| Run | Seeds | Faults detected | False alerts per turbine-month | Mean lead time (h) | Threshold (°C) | P(random >= run) |
|---|---|---|---|---|---|---|
| 1 (`final_42`) | 42-45 | 6 / 9 | 1.60 | 117 | 74.95 | 0.10 - 0.14 |
| 2 | 46-49 | 5 / 9 | 1.56 | 129 | 75.33 | 0.23 - 0.30 |
| 3 | 50-53 | 5 / 9 | 1.58 | 140 | 75.61 | 0.23 - 0.30 |
| 4 | 54-57 | 5 / 9 | 1.66 | 140 | 74.98 | 0.26 - 0.34 |
| 5 | 58-61 | 5 / 9 | 1.43 | 122 | 76.24 | 0.18 - 0.24 |

The random column places the same number of alarm groups per turbine at random times (10,000 simulations per run) and scores them
with the same 200 h rule. The two P values are for free placement and for groups at least 48 h apart. **No run is significantly
better than random alarms.** The standard deviation covers the choice of seed only, not the uncertainty from having just 9 faults.

Four faults are detected in all 5 runs (T01 transformer, T06 gearbox, T07 generator on 20 August, T07 hydraulic in October), two in
3 of 5 runs (T07 hydraulic in June, T07 generator on 21 August) and three in none (T06 hydraulic, both T11 hydraulic faults).

Full output: `results/five_runs/` (log of each run, `experiment_summary.csv`). Run 1 is the default configuration; its log, metrics
and figures are in `results/final_42.log`, `results/final_42.json` and `results/figures/`.

## Pipeline

```
SCADA temperatures (24 sensors, 10 min)
  -> STEP 1  split by year: 2016 development, 2017 test
  -> STEP 2  remove wind / ambient / speed / power effects (random forest, fitted on 2016 training rows)
  -> STEP 3  DIGNN: linear -> attention -> MLP -> LSTM; reads 6 h, predicts 6 h ahead; mean of 4 models
  -> STEP 4-5  SOH = L2 norm of (measured - predicted), in deg C
  -> STEP 6  alarm if SOH > threshold for 2 points in a row -> 48 h groups -> group re-check (mean / P75 / max)
  -> STEP 7  fault type by leave-one-out Spearman correlation
```

MACD (change of the correlation between sensors) is computed in parallel from the raw temperatures. By default it is only
monitored. With `DIGNN_MACD_GATE=1` an alarm needs SOH > threshold AND MACD >= its normal level.

DIGNN is trained on normal 2016 data only; the 200 h before each fault are removed. The 2016 fault dates are used to choose the
alarm threshold.

## Run

Reference run: Python 3.12, PyTorch 2.7.1 (CUDA 11.8), Linux (WSL2).

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118   # or .../whl/cpu
```

Put the dataset in `data/` (see `data/README.md`), then:

```bash
python dignn_pipeline.py                      # 0.5 to 2.5 h on a laptop GPU (MX330); output in outputs/single/
python run_experiments.py --n 5               # 5 independent runs, mean and std
```

`run_experiments.py` moves the seed by 4 per run, so two runs never share an ensemble member. Small differences between GPUs
are normal.

## Main settings

| Setting | Default | Environment variable |
|---|---|---|
| Seed | 42 | `DIGNN_SEED` |
| Ensemble size | 4 | `DIGNN_ENSEMBLE` |
| Prediction horizon (10-min steps) | 36 (6 h) | `DIGNN_HORIZON_STEPS` |
| Threshold | `fa_budget`: most 2016 faults with at most 1 false alert per turbine-month | `DIGNN_THRESHOLD_MODE`, `DIGNN_FA_BUDGET` |
| MACD gate | off | `DIGNN_MACD_GATE` |
| Anomaly score | `raw_l2` | `DIGNN_SOH_SCORE` |
| Hours removed before 2016 faults | 200 | `DIGNN_EXCLUDE_PREFAULT_H` |
| Forest fitted on | `train` rows | `DIGNN_RF_FIT` |
| Validation split | `chrono` (last 20 % of 2016) | `DIGNN_VAL_MODE` |
| Lagged ambient / power inputs | off | `DIGNN_ENV_LAG_H` |

## Limitations

- **2017 is not an untouched test set.** No model was fitted on it, but its results were looked at many times during development.
  The MACD gate, the anomaly score and the 6 h horizon were settled after seeing them. With the gate on, the model of run 1 finds
  4 / 9 faults at 0.74 false alerts per turbine-month.
- **Three of the six faults detected in run 1** (T01 transformer, T06 gearbox, T07 hydraulic in October) rest only on alerts that several
  turbines raised within the same hour. These mostly follow starts, stops or large power changes, so the hits may be coincidence.
  This was checked for run 1 only; the same three faults are detected in all 5 runs.
- **Few events.** Nine faults, and the two T07 generator faults (20 and 21 August) are one physical event.
- **2016 detection figures are optimistic** (6 / 12 in the log). The forest has seen the normal 2016 rows but not the rows before
  faults, which makes the latter look more unusual. Do not report them as evidence.
- **The fault type is not identified**: one correct fault event over all 5 runs. STEP 7 overall accuracy (40 ± 8 %) comes almost only
  from recognising false alerts.

## Author

Khoa Nguyen Dang

## Licence and citation

TODO (authors): add a `LICENSE` file and the citation of the paper. The dataset has its own terms, see `data/README.md`.
