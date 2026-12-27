# DIGNN: early fault warning for wind turbines from SCADA temperatures

DIGNN is a spectral graph network. It learns how the 24 temperature sensors of a healthy turbine behave together. When the
measured temperatures move away from the prediction, the pipeline raises an alarm for that turbine.

The network is a re-implementation from the text of Jiang et al. 2024 (Meas. Sci. Technol. 35, 116141); the authors' code is not
available. Layer sizes, learning rate and epochs are not given in the paper and were chosen here (listed in `spectral_net.py`). The
steps around the network, the 6 h horizon and the evaluation differ from the paper, so the results are not comparable with theirs.

Default configuration: spectral network, 4-model ensemble (seeds 42-45), 6 h prediction horizon, alarm threshold chosen on 2016,
MACD gate off. The earlier attention + LSTM network (configuration `final_42`) is available with `DIGNN_NET=attention_lstm`.

## Results (2017, 4 turbines, 9 faults)

Mean and standard deviation of 5 runs. Each run trains its own 4-model ensemble (first seeds 42, 46, 50, 54, 58), so no model is shared.

| | DIGNN (spectral) | Attention + LSTM | Random alarms, same number per turbine as DIGNN |
|---|---|---|---|
| Faults with an alarm in the 200 h before | **6.2 ± 0.4 of 9** | 5.2 ± 0.4 of 9 | 3.3 of 9 (3.6 of 9 if at least 48 h apart) |
| False alerts per turbine-month | 1.43 ± 0.42 | 1.56 ± 0.08 | |
| Mean lead time | 109 ± 17 h | 130 ± 10 h | 108 h |
| Alarm threshold | 80.8 ± 4.5 °C | 75.4 ± 0.5 °C | |
| Validation RMSE (2016) | 4.92 °C | 4.68 °C | |

| Run | Seeds | Faults detected | False alerts per turbine-month | Mean lead time (h) | Threshold (°C) | P(random >= run) |
|---|---|---|---|---|---|---|
| 1 (default) | 42-45 | 6 / 9 | 1.81 | 123 | 77.20 | 0.15 - 0.22 |
| 2 | 46-49 | 6 / 9 | 1.72 | 123 | 77.49 | 0.14 - 0.20 |
| 3 | 50-53 | 7 / 9 | 1.68 | 118 | 77.80 | 0.04 - 0.07 |
| 4 | 54-57 | 6 / 9 | 0.95 | 91 | 85.53 | 0.02 - 0.03 |
| 5 | 58-61 | 6 / 9 | 0.99 | 91 | 85.89 | 0.02 - 0.03 |

The random column places the same number of alarm groups per turbine at random times (10,000 simulations per run) and scores them
with the same 200 h rule. The two P values are for free placement and for groups at least 48 h apart.

A second test keeps the alarms and shifts the 2017 fault dates of each turbine together (20,000 shifts), using the mean of the 5 runs:

| | Shift within ±45 days | Shift over the whole year |
|---|---|---|
| DIGNN (spectral): 6.2 of 9 | P = 0.03 | P = 0.04 |
| Attention + LSTM: 5.2 of 9 | P = 0.11 | P = 0.16 |
| Difference between the two: 1.0 fault | P = 0.10 | P = 0.18 |

These P values are not corrected for the many configurations that were tried on 2017 (see Limitations). **The advantage over the
attention + LSTM network is not statistically significant.** The 5 runs share the same 9 faults, so they are not 5 independent tests,
and the standard deviation covers the choice of seed only.

Six faults are detected in all 5 runs (T01 transformer, T06 gearbox, T07 hydraulic in June and October, T07 generator on 20 and
21 August), one in 1 of 5 runs (T11 hydraulic in April) and two in none (T06 hydraulic, the other T11 hydraulic fault).

### Same threshold level, and without a network

The threshold is the 0.998 or 0.999 quantile of the 2016 validation score, whichever meets the false-alert budget. Runs 4 and 5 took
0.999, which is why they have fewer false alerts. At the same quantile (mean of 5 runs; checked after the 2017 results were known):

| Quantile | DIGNN (spectral) | Attention + LSTM | No network (STEP 2 residuals only) |
|---|---|---|---|
| 0.998 | 6.2 / 9, FA 1.75 | 5.2 / 9, FA 1.56 | 6.0 / 9, FA 1.74 |
| 0.999 | 6.0 / 9, FA 0.96 | 4.6 / 9, FA 0.77 | 6.0 / 9, FA 1.22 |

FA = false alerts per turbine-month. The environmental correction of STEP 2 alone already finds 6 of 9 faults. The network is not
shown to add detections; at the 0.999 quantile it has fewer false alerts than STEP 2 alone, a difference that was not tested.

### Files

`results/spectral/`: log of each run, `experiment_summary.csv`, metrics and figures of run 1 (the default configuration). In the logs the
runs are named `spectral_h36_<first seed>`. `results/attention_lstm/`: the same for the attention + LSTM network.

## Pipeline

```
SCADA temperatures (24 sensors, 10 min)
  -> STEP 1  split by year: 2016 development, 2017 test
  -> STEP 2  remove wind / ambient / speed / power effects (random forest, fitted on 2016 training rows)
  -> STEP 3  DIGNN: sensor graph of each 6 h window (edge = 1 - correlation) -> graph Fourier transform -> DFT -> 1D CNN
             -> inverse DFT -> spectral graph filter -> inverse graph Fourier transform -> output layer;
             reads 6 h, predicts 6 h ahead; mean of 4 models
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
python dignn_pipeline.py                      # about 1 to 1.5 h on a laptop GPU (MX330); output in outputs/single/
python run_experiments.py --n 5               # 5 independent runs, mean and std
```

`run_experiments.py` moves the seed by 4 per run, so two runs never share an ensemble member. Small differences between GPUs
are normal. The spectral network is not bit-for-bit repeatable even on one GPU: a repeat of run 1 found the same 6 faults with the same
lead times, at 1.79 instead of 1.81 false alerts per turbine-month (threshold 77.36 instead of 77.20 °C).

## Main settings

| Setting | Default | Environment variable |
|---|---|---|
| Network | `spectral` (or `attention_lstm`) | `DIGNN_NET` |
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
  The network, the MACD gate, the anomaly score and the 6 h horizon were settled after seeing them. The spectral network with
  next-step prediction (10 min ahead, seeds 42-45) finds only 1 / 9 faults at 1.05 false alerts per turbine-month.
- **Some detections may be coincidence.** Alerts that several turbines raise within the same hour mostly follow starts, stops or large
  power changes. The T01 transformer fault rests only on such alerts in all 5 runs, the T06 gearbox fault in 4 of 5, and the T07
  hydraulic faults in June and October in 2 of 5 each. Only the two T07 generator faults have an alert of their own in every run.
- **Few events.** Nine faults, and the two T07 generator faults (20 and 21 August) are one physical event.
- **2016 detection figures are optimistic** (6 / 12 in the log of run 1). The forest has seen the normal 2016 rows but not the rows before
  faults, which makes the latter look more unusual. Do not report them as evidence.
- **The fault type is not reliably identified.** STEP 7 labels 59 ± 14 % of the detected fault profiles correctly, but most of these are
  the two T07 generator faults, which are one physical event and match each other. Of the hydraulic profiles, 4 of 9 are correct;
  transformer and gearbox faults have no second example to compare with. Overall STEP 7 accuracy is 55 ± 10 %.
