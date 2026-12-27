"""
DIGNN — Wind Turbine Temperature Anomaly Detection (standalone script)

Converted from DIGNN_Production_full_05_06.ipynb — runs the full pipeline
(STEP 1 through STEP 7) end to end as a plain Python script.

Usage:
    python dignn_pipeline.py

Requirements: see requirements.txt in this same folder.
Data: expects data/wind-farm-1-signals-labeled-multiclass_v2_2016_2017.csv
      (not in the repository, see data/README.md).
Outputs: all console metrics are printed to stdout; every figure the
         original notebook produced is saved as a PNG under
         outputs/<run_id>/figures/ (headless-safe: no GUI window is required).
"""
import os
import matplotlib
matplotlib.use('Agg')  # headless-safe backend: figures are saved to disk, not shown interactively

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
RUN_ID = os.environ.get('DIGNN_RUN_ID', 'single')  # set by run_experiments.py for multi-run comparisons
FIG_DIR = os.path.join(SCRIPT_DIR, 'outputs', RUN_ID, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
_fig_idx = 1

def _save_current_figure(name_hint=''):
    """Save whatever figure is currently active, then let plt.show() no-op under Agg."""
    global _fig_idx
    import matplotlib.pyplot as _plt
    suffix = f'_{name_hint}' if name_hint else ''
    fname = os.path.join(FIG_DIR, f'fig_{_fig_idx:02d}{suffix}.png')
    _plt.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'[figure saved] {fname}')
    _fig_idx += 1


# ==============================================================================
# # Dynamic Industrial Graph Neural Network (DIGNN)
# ## Wind Turbine Temperature Anomaly Detection
#
# ---
#
# ### Overview
# Early fault warning for wind turbines from multi-sensor SCADA temperature data.
# The model is **DIGNN** (spectral graph network, spectral_net.py; the earlier attention + LSTM network is still available, see CONFIG['network']). Its prediction error (SOH) raises alarms, which are grouped and re-checked by a two-layer filter. MACD (sensor correlation) is monitored; it gates alarms only if CONFIG['macd_gate'] is on.
#
# ---
#
# ### Data
# | Item | Value |
# |---|---|
# | Turbines | T01, T06, T07, T11 (4 turbines) |
# | Sensors | 24 temperature sensors in 7 physical groups |
# | SCADA interval | 10 minutes per sample |
# | Split | 2016 = model development (normal data only, chronological train/val) / 2017 = test (all labels, never used for fitting) |
#
# ### Seven-step pipeline
#
# | Step | Description |
# |---|---|
# | **STEP 1** | Split the multi-turbine data by year (2016 development / 2017 test) |
# | **STEP 2** | Covariate preprocessing: remove environmental effects (RF regression) |
# | **STEP 3** | Train DIGNN (spectral graph network) |
# | **STEP 4** | KDE detection threshold (95th percentile); replaced in STEP 6d when threshold_mode is 'fa_budget' |
# | **STEP 5** | Suspected fault analysis by sensor group (z-score deviation) |
# | **STEP 6** | Early fault detection: SOH inference + graph correlation monitor + two-layer filter |
# | **STEP 7** | Fault class prediction |
# ==============================================================================

# ==============================================================================
# ## Setup and configuration
# Imports, global constants and model configuration.
# ==============================================================================

# ----- (from notebook cell 2) -----
# Import libraries
import os
import warnings
from scipy import stats
from scipy.stats import spearmanr

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KernelDensity

warnings.filterwarnings('ignore')

# PyTorch imports
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    import torch.nn.functional as F
    import torch.nn.init as init
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    PYTORCH_AVAILABLE = True
    print(f"PyTorch {torch.__version__} loaded successfully")
except ImportError:
    PYTORCH_AVAILABLE = False
    print("PyTorch not found. Please install PyTorch.")

# Configuration
CONFIG = {
    'data_path': os.path.join(DATA_DIR, 'wind-farm-1-signals-labeled-multiclass_v2_2016_2017.csv'),
    'num_features': 24,
    'num_turbines': 4,
    'sequence_length': 36,
    'dev_year': 2016,
    'test_year': 2017,
    'val_fraction': 0.2,
    'kde_percentile': 0.95,  # locked: standard anomaly-detection convention, chosen independently of 2017 test results
    # Seed for torch / RF / numpy. Defaults to 42 for a single run; run_experiments.py passes a
    # different DIGNN_SEED per run so that mean +/- std reflects real seed-to-seed variance.
    'random_state': int(os.environ.get('DIGNN_SEED', 42)),
    # Hours before each 2016 fault that are removed from the "normal" training/validation data.
    # These pre-fault windows may contain degradation; keeping them would (a) teach the model that
    # degradation is normal and (b) make 2016 pre-fault windows in-sample, so 2016 faults could not
    # be used as a development set. Set DIGNN_EXCLUDE_PREFAULT_H=0 to reproduce the old behaviour.
    'exclude_prefault_hours': int(os.environ.get('DIGNN_EXCLUDE_PREFAULT_H', 200)),
    # Thermal inertia: component temperatures follow the heat input of the past hours, not only the
    # current ambient temperature / power. For each column in ENV_LAG_COLUMNS, causal trailing means
    # over these windows (per turbine, time-based, so data gaps are respected) are added as extra
    # inputs of the STEP 2 environmental correction. Off by default: in a 4-seed test they halved the regression RMSE but did not improve detection over random.
    # Enable with DIGNN_ENV_LAG_H="1,6,24".
    'env_lag_hours': [int(h) for h in os.environ.get('DIGNN_ENV_LAG_H', '').split(',') if h.strip()],
    # 2016 train/validation split. 'chrono' (default): last val_fraction of each turbine's run (= Oct-Dec).
    # 'blocks': days VAL_BLOCK_DAYS of EVERY month are validation, VAL_BUFFER_DAYS around them are dropped
    # (neither train nor val, to limit leakage through autocorrelation), so the threshold and the residual
    # scale see all seasons. Env DIGNN_VAL_MODE.
    'val_mode': os.environ.get('DIGNN_VAL_MODE', 'chrono'),
    # Rows the STEP 2 environmental RF is fitted on: 'train' (default: training rows only, so validation
    # residuals - and the KDE threshold - are out-of-sample) or 'all' (original behaviour: all 2016 normal
    # rows incl. validation; makes the threshold too low). Env DIGNN_RF_FIT.
    'rf_fit': os.environ.get('DIGNN_RF_FIT', 'train'),
    # Prediction horizon of DIGNN in 10-min steps: the model sees rows [t-H-WIN+1, t-H] and predicts row t.
    # 36 (default) = 6 h ahead; 1 = original next-step behaviour. Larger H makes the model rely on sensor
    # interactions instead of copying the last value, so slow pre-fault drifts show up in the error.
    # Env DIGNN_HORIZON_STEPS.
    'horizon_steps': max(1, int(os.environ.get('DIGNN_HORIZON_STEPS', 36))),
    # How STEP 6d's DETECTION_THRESHOLD is set. 'fa_budget' (default): chosen on 2016 by running the STEP 6d
    # alarm logic and keeping false alerts in the 2016 validation region <= fa_budget per turbine-month.
    # 'kde': original KDE percentile threshold from STEP 4. Env DIGNN_THRESHOLD_MODE, DIGNN_FA_BUDGET.
    'threshold_mode': os.environ.get('DIGNN_THRESHOLD_MODE', 'fa_budget'),
    # Number of DIGNN models (seeds random_state, random_state+1, ...) whose predictions are averaged.
    # 4 (default): more stable scores, ~4x training time. 1 = single model.
    # Env DIGNN_ENSEMBLE.
    'n_ensemble': max(1, int(os.environ.get('DIGNN_ENSEMBLE', 4))),
    # SOH score from DIGNN residuals (see calculate_soh). 'z_groupmax': per-sensor standardized,
    # worst physical sensor group. 'raw_l2' (default): original L2 norm in degC. Env DIGNN_SOH_SCORE.
    'soh_score': os.environ.get('DIGNN_SOH_SCORE', 'raw_l2'),
    # STEP 6d MACD gate. False (default): alarms depend on the DIGNN SOH only; MACD is still computed and
    # plotted in STEP 6c. True: an alarm also needs MACD >= its normal mean. Env DIGNN_MACD_GATE=1 / 0.
    'macd_gate': os.environ.get('DIGNN_MACD_GATE', '0').strip() == '1',
    # Network of STEP 3. 'spectral' (default): spectral graph network (spectral_net.py).
    # 'attention_lstm': the earlier network (configuration final_42). Env DIGNN_NET.
    'network': os.environ.get('DIGNN_NET', 'spectral').strip().lower(),
    'fa_budget': float(os.environ.get('DIGNN_FA_BUDGET', 1.0)),
    'threshold_quantiles': [0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995],
}
if CONFIG['network'] not in ('spectral', 'attention_lstm'):
    raise ValueError(f"unknown network {CONFIG['network']!r}")
VAL_BLOCK_DAYS = range(15, 21)   # 15..20 -> ~20% of each month
VAL_BUFFER_DAYS = (14, 21)
ENV_LAG_COLUMNS = ['Amb_Temp_Avg', 'Grd_Prod_Pwr_Avg']
print(f"Random seed: {CONFIG['random_state']} | pre-fault hours excluded from 2016 normal data: {CONFIG['exclude_prefault_hours']}"
      f" | env lag windows (h): {CONFIG['env_lag_hours'] or 'none'}"
      f" | val split: {CONFIG['val_mode']} | RF fit on: {CONFIG['rf_fit']}"
      f" | prediction horizon: {CONFIG['horizon_steps']} step(s) = {CONFIG['horizon_steps'] * 10} min"
      f" | DIGNN ensemble: {CONFIG['n_ensemble']} | threshold: {CONFIG['threshold_mode']}"
      f" | network: {CONFIG['network']}"
      f" | MACD gate: {'on' if CONFIG['macd_gate'] else 'off'}")

print("DIGNN Multi-Turbine Temperature Anomaly Detection")
print(f"Features: {CONFIG['num_features']} temperature sensors")
print(f"Turbines: {CONFIG['num_turbines']} wind turbines")

# ==============================================================================
# ## Temperature feature definitions
# The 24 temperature sensors, grouped into **7 physical groups** that correspond to turbine components.
# ==============================================================================

# ----- (from notebook cell 4) -----
# Temperature Features - 7 Physical Component Groups
GROUP_GENERATOR = [
    'Gen_Bear_Temp_Avg', 'Gen_Phase1_Temp_Avg', 'Gen_Phase2_Temp_Avg',
    'Gen_Phase3_Temp_Avg', 'Gen_SlipRing_Temp_Avg', 'Gen_Bear2_Temp_Avg'
]
GROUP_TRANSFORMER = [
    'HVTrafo_Phase1_Temp_Avg', 'HVTrafo_Phase2_Temp_Avg', 'HVTrafo_Phase3_Temp_Avg'
]
GROUP_GRID = [
    'Grd_Busbar_Temp_Avg', 'Grd_InverterPhase1_Temp_Avg', 'Grd_RtrInvPhase1_Temp_Avg',
    'Grd_RtrInvPhase2_Temp_Avg', 'Grd_RtrInvPhase3_Temp_Avg'
]
GROUP_GEARBOX = ['Gear_Bear_Temp_Avg', 'Gear_Oil_Temp_Avg']
GROUP_CONTROLLER = [
    'Cont_VCP_ChokcoilTemp_Avg', 'Cont_Hub_Temp_Avg', 'Cont_VCP_Temp_Avg',
    'Cont_Top_Temp_Avg', 'Cont_VCP_WtrTemp_Avg', 'Hyd_Oil_Temp_Avg'
]
GROUP_NACELLE = ['Nac_Temp_Avg']
GROUP_SPINNER = ['Spin_Temp_Avg']

PAPER_TEMP_FEATURES = (
    GROUP_GENERATOR + GROUP_TRANSFORMER + GROUP_GRID + 
    GROUP_GEARBOX + GROUP_CONTROLLER + GROUP_NACELLE + GROUP_SPINNER
)

FEATURE_GROUPS = {
    'Generator':    {'id': 0, 'features': GROUP_GENERATOR,    'indices': list(range(0, 6))},
    'Transformer':  {'id': 1, 'features': GROUP_TRANSFORMER,  'indices': list(range(6, 9))},
    'Grid':         {'id': 2, 'features': GROUP_GRID,          'indices': list(range(9, 14))},
    'Gearbox':      {'id': 3, 'features': GROUP_GEARBOX,       'indices': list(range(14, 16))},
    'Controller':   {'id': 4, 'features': GROUP_CONTROLLER,    'indices': list(range(16, 22))},
    'Nacelle':      {'id': 5, 'features': GROUP_NACELLE,       'indices': [22]},
    'Spinner':      {'id': 6, 'features': GROUP_SPINNER,       'indices': [23]},
}

NODE_GROUP_IDS = []
for feature in PAPER_TEMP_FEATURES:
    for group_name, group_info in FEATURE_GROUPS.items():
        if feature in group_info['features']:
            NODE_GROUP_IDS.append(group_info['id'])
            break

LABEL_COLUMN = 'Target_Label'

print(f"Total features defined: {len(PAPER_TEMP_FEATURES)} sensors over {len(FEATURE_GROUPS)} components.")

# ==============================================================================
# ## Load and clean the data
# Read the file, drop duplicate records and sort by time.
# ==============================================================================

# ----- (from notebook cell 6) -----
# Load data
data_path = CONFIG['data_path']
if os.path.exists(data_path):
    for encoding in ['utf-8', 'latin-1', 'cp1252']:
        try:
            df = pd.read_csv(data_path, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
else:
    raise FileNotFoundError(f"Data file not found: {data_path}")

available_features = [col for col in PAPER_TEMP_FEATURES if col in df.columns]
feature_cols = available_features
print(f"Data Shape: {df.shape}. Available Temp Features: {len(available_features)}/24")

# Clean Data
timestamp_cols = [col for col in df.columns if any(keyword in col.lower() for keyword in ['time', 'date', 'timestamp'])]
if timestamp_cols:
    timestamp_col = timestamp_cols[0]
else:
    df['row_index'] = range(len(df))
    timestamp_col = 'row_index'

original_size = len(df)
df['composite_key'] = (df['Turbine_ID'].astype(str) + '_' + df[timestamp_col].astype(str))
df_dedup = df.drop_duplicates(subset=['composite_key'], keep='first')
df_sorted = df_dedup.sort_values(['Turbine_ID', timestamp_col]).reset_index(drop=True)
df_final = df_sorted.drop(columns=['composite_key'])
if 'row_index' in df_final.columns and timestamp_col == 'row_index':
    df_final = df_final.drop(columns=['row_index'])

df = df_final.copy()
print(f"Data cleaning complete. Removed {original_size - len(df)} duplicate rows. Final size: {len(df)} samples.")


def add_env_lag_features(frame, ts_col, columns, hours):
    """Causal, time-based trailing means per turbine: <col>_mean<h>h = mean of <col> over (t - h, t].
    Computed on the full timeline (before any filtering), using only past/current environmental values."""
    if not hours:
        return frame, []
    ts = pd.to_datetime(frame[ts_col])
    new_cols = []
    for col in columns:
        if col not in frame.columns:
            continue
        s = pd.Series(frame[col].values.astype(float), index=ts)
        for h in hours:
            name = f'{col}_mean{h}h'
            out = np.empty(len(frame))
            for _, idx in frame.groupby('Turbine_ID', sort=False).indices.items():
                out[idx] = s.iloc[idx].rolling(f'{h}h', min_periods=1).mean().values
            frame[name] = out
            new_cols.append(name)
    return frame, new_cols


df, ENV_LAG_FEATURES = add_env_lag_features(df, timestamp_col, ENV_LAG_COLUMNS, CONFIG['env_lag_hours'])
if ENV_LAG_FEATURES:
    print(f"Added {len(ENV_LAG_FEATURES)} thermal-inertia env features: {ENV_LAG_FEATURES}")

# ==============================================================================
# ## STEP 1 — Split the multi-turbine data by year (2016 development / 2017 test)
# The split is by **calendar year** for each turbine, not by percentage:
# - **2016** -> development set: only normal data is kept (`Target_Label == 0`).
# - **2017** -> test set (all labels): not used to fit or calibrate any parameter, only for scoring.
#   Note: some options (macd_gate, soh_score, horizon_steps) were settled AFTER 2017 results had been seen (see README, "Limitations").
# ==============================================================================

# ----- (from notebook cell 8) -----
TURBINE_ID_MAPPING = {'T01': 0, 'T06': 1, 'T07': 2, 'T11': 3}

turbine_data = {}
data_with_index = df.copy()
data_with_index['original_csv_index'] = range(len(df))

for turbine_id_str, numeric_id in TURBINE_ID_MAPPING.items():
    turbine_mask = data_with_index['Turbine_ID'] == turbine_id_str
    turbine_df = data_with_index[turbine_mask].copy().reset_index(drop=True)
    
    turbine_year = pd.to_datetime(turbine_df[timestamp_col]).dt.year
    turbine_data[numeric_id] = {
        'turbine_id_str': turbine_id_str,
        'train': turbine_df[turbine_year == CONFIG['dev_year']].reset_index(drop=True).copy(),   # 2016 - model development
        'test': turbine_df[turbine_year == CONFIG['test_year']].reset_index(drop=True).copy()    # 2017 - test year
    }

train_normal_list = []
test_all_list = []

PREFAULT_EXCLUDE_STEPS = CONFIG['exclude_prefault_hours'] * 6  # 10-min SCADA -> 6 steps/hour
n_prefault_excluded = 0
for tid, data in turbine_data.items():
    dev_df = data['train']
    dev_df['dev_position'] = np.arange(len(dev_df))  # row position in this turbine's full 2016 timeline
    keep = (dev_df[LABEL_COLUMN] == 0).values
    if PREFAULT_EXCLUDE_STEPS > 0:
        for fpos in np.where(dev_df[LABEL_COLUMN].values > 0)[0]:
            n_prefault_excluded += int(keep[max(0, fpos - PREFAULT_EXCLUDE_STEPS):fpos].sum())
            keep[max(0, fpos - PREFAULT_EXCLUDE_STEPS):fpos] = False
    normal_train = dev_df[keep].copy()
    if len(normal_train) > 0:
        normal_train['turbine_id'] = tid
        normal_train['turbine_id_str'] = data['turbine_id_str']
        train_normal_list.append(normal_train)

    test_data = data['test'].copy()
    if len(test_data) > 0:
        test_data['turbine_id'] = tid
        test_data['turbine_id_str'] = data['turbine_id_str']
        test_data['test_position'] = range(len(test_data))
        test_data['test_relative_position'] = (test_data['test_position'] / len(test_data))
        test_all_list.append(test_data)

train_normal = pd.concat(train_normal_list, ignore_index=True)
test_all_classes = pd.concat(test_all_list, ignore_index=True)
print(f"Excluded {n_prefault_excluded} pre-fault rows (2016) from normal training/validation data")

temp_features = [col for col in feature_cols if col in train_normal.columns]
X_train_normal = train_normal[temp_features].values
y_train_labels = train_normal[LABEL_COLUMN].values
train_turbine_ids = train_normal['turbine_id'].values

X_test_all = test_all_classes[temp_features].values
y_test_labels = test_all_classes[LABEL_COLUMN].values
test_turbine_ids = test_all_classes['turbine_id'].values
y_test_binary = (y_test_labels > 0).astype(int)

print(f"Train Data Prepared: {X_train_normal.shape} (Normal only)")
print(f"Test Data Prepared: {X_test_all.shape} (All classes)")
print(f"Total Anomalies in Test: {np.sum(y_test_binary)}")

# ==============================================================================
# ## STEP 2 — Covariate preprocessing
# Remove the effect of the environmental variables from the temperatures with a **multi-output random forest** fitted on 2016 data (time order kept, no shuffling). The **last 20% of each turbine's 2016 data** is marked as the internal chronological validation set used in STEP 3/4/6c.
# ==============================================================================

# ----- (from notebook cell 10) -----
normal_subset = train_normal.copy()  # no shuffle: order must stay chronological per turbine for sequence building

env_variable_mapping = {
    'Wind_Speed': 'Amb_WindSpeed_Avg',
    'Ambient_Temp': 'Amb_Temp_Avg',  
    'Generator_Speed': 'Gen_RPM_Avg',
    'Power_Output': 'Grd_Prod_Pwr_Avg',
}
env_variable_mapping.update({c: c for c in ENV_LAG_FEATURES})

available_env_vars = {}
for var_name, column_name in env_variable_mapping.items():
    if column_name in normal_subset.columns:
        available_env_vars[var_name] = column_name

env_features = []
env_data_dict = {}
for var_name, column_name in available_env_vars.items():
    env_data = normal_subset[column_name].values
    env_data_dict[var_name] = np.nan_to_num(env_data, nan=np.nanmean(env_data))
    env_features.append(var_name)

temp_features_available = [col for col in temp_features if col in normal_subset.columns]
X_env = np.column_stack([env_data_dict[var] for var in env_features])
y_temp = normal_subset[temp_features_available].values

def chronological_val_mask(turbine_ids_array, val_fraction):
    """Mark the last `val_fraction` of each turbine's own chronological run as validation (True)."""
    mask = np.zeros(len(turbine_ids_array), dtype=bool)
    for tid in np.unique(turbine_ids_array):
        idx = np.where(turbine_ids_array == tid)[0]
        cut = int(len(idx) * (1 - val_fraction))
        mask[idx[cut:]] = True
    return mask


def day_of_month(series):
    return pd.to_datetime(series).dt.day.values


if CONFIG['val_mode'] == 'blocks':
    _dom = day_of_month(normal_subset[timestamp_col])
    dev_is_val = np.isin(_dom, list(VAL_BLOCK_DAYS))
    dev_is_buf = np.isin(_dom, list(VAL_BUFFER_DAYS))
else:
    dev_is_val = chronological_val_mask(normal_subset['turbine_id'].values, CONFIG['val_fraction'])
    dev_is_buf = np.zeros(len(normal_subset), dtype=bool)

rf_multioutput = MultiOutputRegressor(
    RandomForestRegressor(n_estimators=20, max_depth=10, random_state=CONFIG['random_state'], n_jobs=1)
)
_rf_rows = (~dev_is_val & ~dev_is_buf) if CONFIG['rf_fit'] == 'train' else np.ones(len(X_env), dtype=bool)
rf_multioutput.fit(X_env[_rf_rows], y_temp[_rf_rows])
print(f"Environmental RF fitted on {int(_rf_rows.sum())} of {len(X_env)} normal 2016 rows ({CONFIG['rf_fit']})")
y_temp_predicted = rf_multioutput.predict(X_env)
temperature_residuals = y_temp - y_temp_predicted


print(f"Environmental Preprocessing Complete. Residuals shape: {temperature_residuals.shape}")
print(f"Dev split (2016, {CONFIG['val_mode']}): {int((~dev_is_val & ~dev_is_buf).sum())} train rows, "
      f"{int(dev_is_val.sum())} val rows, {int(dev_is_buf.sum())} buffer rows dropped")

# ==============================================================================
# ## STEP 3 — Train DIGNN (PyTorch)
# Sliding-window sequences are built **separately for each turbine** (no window crosses from one turbine to another). Train/val are split **by time** (80/20 chronological, using the validation flag from STEP 2), not at random. The scaler is fitted on the training part only; after training, the **best checkpoint** (lowest validation loss) is restored.
# ==============================================================================

# ----- (from notebook cell 12) -----
from spectral_net import SpectralDIGNN

class FixedDIGNN(nn.Module):
    """Attention + LSTM network (CONFIG['network'] = 'attention_lstm')."""
    def __init__(self, input_dim, hidden_dims, num_sensors, num_heads=4, dropout=0.15):
        super(FixedDIGNN, self).__init__()
        self.feature_projection = nn.Linear(input_dim, hidden_dims[0])
        self.feature_norm = nn.BatchNorm1d(hidden_dims[0])
        self.attention_layer = nn.MultiheadAttention(embed_dim=hidden_dims[0], num_heads=num_heads, dropout=dropout, batch_first=True)
        self.processing_layers = nn.Sequential(
            nn.Linear(hidden_dims[0], hidden_dims[1]), nn.ReLU(), nn.BatchNorm1d(hidden_dims[1]), nn.Dropout(dropout),
            nn.Linear(hidden_dims[1], hidden_dims[2]), nn.ReLU(), nn.BatchNorm1d(hidden_dims[2]), nn.Dropout(dropout)
        )
        self.lstm = nn.LSTM(input_size=hidden_dims[2], hidden_size=hidden_dims[1], num_layers=1, batch_first=True)
        self.output_layer = nn.Linear(hidden_dims[1], num_sensors)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.xavier_uniform_(m.weight)
                if m.bias is not None: init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name: init.xavier_uniform_(param)
                    elif 'bias' in name: init.zeros_(param)

    def forward(self, x):
        batch_size, seq_len, features = x.shape
        x_proj = F.relu(self.feature_norm(self.feature_projection(x.reshape(-1, features))))
        x_seq = x_proj.reshape(batch_size, seq_len, -1)
        attn_out, _ = self.attention_layer(x_seq, x_seq, x_seq)
        x_processed = self.processing_layers(attn_out.reshape(-1, attn_out.size(-1)))
        lstm_out, _ = self.lstm(x_processed.reshape(batch_size, seq_len, -1))
        return self.output_layer(lstm_out[:, -1, :])

def create_sliding_window_sequences(data, window_size, step=1, horizon=1):
    """Input = window_size rows ending horizon-1 rows before the target; target = row i.
    horizon=1 is the original next-step setup. Targets start at row window_size + horizon - 1."""
    sequences, targets = [], []
    for i in range(window_size + horizon - 1, len(data), step):
        end = i - horizon + 1
        sequences.append(data[end-window_size:end])
        targets.append(data[i])
    return np.array(sequences), np.array(targets)

SOH_SD, SOH_GROUP_IDX = None, None   # set after training (STEP 3) from the validation residuals

def calculate_soh(residuals, method=None):
    """SOH per row from per-sensor residuals.
    'raw_l2'     : L2 norm of the raw residuals in degC (original). Sensors with large natural variance dominate.
    'z_groupmax' : residual of each sensor divided by its 2016 validation std; RMS within each physical group
                   (FEATURE_GROUPS); SOH = the largest group value (dimensionless, ~1 = typical validation error)."""
    method = CONFIG['soh_score'] if method is None else method
    if method in ('raw_l2', 'l2_norm'):
        return np.sqrt(np.sum(np.square(residuals), axis=1))
    if method == 'z_groupmax':
        z2 = np.square(residuals / SOH_SD)
        return np.max(np.stack([np.sqrt(np.mean(z2[:, g], axis=1)) for g in SOH_GROUP_IDX], axis=1), axis=1)
    raise ValueError(f"unknown soh_score {method!r}")

def build_turbine_sequences(residuals, turbine_ids, is_val_row, window_size, horizon=1):
    """Build sliding-window sequences separately per turbine (never crosses a turbine boundary),
    tagging each produced sequence train/val using the same chronological cut as its target row."""
    seqs, tgts, is_val_seq = [], [], []
    for tid in np.unique(turbine_ids):
        mask = turbine_ids == tid
        turb_res = residuals[mask]
        turb_is_val = is_val_row[mask]
        if len(turb_res) <= window_size + horizon - 1:
            continue
        s, t = create_sliding_window_sequences(turb_res, window_size, step=1, horizon=horizon)
        seqs.append(s)
        tgts.append(t)
        is_val_seq.append(turb_is_val[window_size + horizon - 1:])
    return np.concatenate(seqs, axis=0), np.concatenate(tgts, axis=0), np.concatenate(is_val_seq, axis=0)

def train_fixed_dignn(X_train_seq, y_train_seq, X_val_seq, y_val_seq, epochs=30, batch_size=64, lr=0.005, seed=None):
    seed = CONFIG['random_state'] if seed is None else seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_scaler = StandardScaler()
    target_scaler = StandardScaler()

    # Fit scalers ONLY on the training split (never on validation data)
    input_scaler.fit(X_train_seq.reshape(-1, X_train_seq.shape[-1]))
    target_scaler.fit(y_train_seq)

    def normalize_sequences(X_seq):
        X_norm = np.zeros_like(X_seq)
        for i in range(X_seq.shape[0]):
            flat = X_seq[i].reshape(-1, X_seq[i].shape[-1])
            X_norm[i] = input_scaler.transform(flat).reshape(X_seq[i].shape)
        return X_norm

    X_train_norm = normalize_sequences(X_train_seq)
    X_val_norm = normalize_sequences(X_val_seq)
    y_train_norm = target_scaler.transform(y_train_seq)
    y_val_norm = target_scaler.transform(y_val_seq)

    X_train_tensor = torch.FloatTensor(X_train_norm)
    y_train_tensor = torch.FloatTensor(y_train_norm)
    X_val_tensor = torch.FloatTensor(X_val_norm)
    y_val_tensor = torch.FloatTensor(y_val_norm)

    train_loader = DataLoader(TensorDataset(X_train_tensor.to(device), y_train_tensor.to(device)), batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(X_val_tensor.to(device), y_val_tensor.to(device)), batch_size=batch_size, shuffle=False)

    if CONFIG['network'] == 'spectral':
        model = SpectralDIGNN(num_sensors=y_train_seq.shape[1], window=X_train_seq.shape[1]).to(device)
    else:
        model = FixedDIGNN(input_dim=X_train_seq.shape[2], hidden_dims=[96, 64, 32], num_sensors=y_train_seq.shape[1]).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    criterion = nn.MSELoss()
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)
    warmup_scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=3)

    train_losses, val_losses = [], []
    best_val_loss, patience_counter = float('inf'), 0
    best_state_dict = None
    print(f"Training DIGNN on {device}...")
    for epoch in range(epochs):
        model.train()
        epoch_train_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_X), batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            epoch_train_loss += loss.item()

        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                epoch_val_loss += criterion(model(batch_X), batch_y).item()

        avg_t_loss = epoch_train_loss / len(train_loader)
        avg_v_loss = epoch_val_loss / len(val_loader)
        train_losses.append(avg_t_loss)
        val_losses.append(avg_v_loss)

        if epoch < 3: warmup_scheduler.step()
        else: scheduler.step(avg_v_loss)

        if avg_v_loss < best_val_loss:
            best_val_loss = avg_v_loss; patience_counter = 0
            best_state_dict = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:2d}/{epochs} | Train Loss: {avg_t_loss:.4f} | Val Loss: {avg_v_loss:.4f}")

        if patience_counter >= 8:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f"Restored best checkpoint (Val Loss: {best_val_loss:.4f})")

    return model, train_losses, val_losses, input_scaler, target_scaler

def predict_sequences(X_seq, model, in_scaler, out_scaler, batch=256):
    device_local = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    preds_norm = []
    with torch.no_grad():
        for i in range(0, len(X_seq), batch):
            bx = X_seq[i:min(i + batch, len(X_seq))]
            bx_norm = np.array([in_scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape) for x in bx])
            preds_norm.append(model(torch.FloatTensor(bx_norm).to(device_local)).cpu().numpy())
    return out_scaler.inverse_transform(np.vstack(preds_norm))

window_size = CONFIG['sequence_length']
# row state: 0 = train, 1 = validation, 2 = buffer (dropped); a sequence takes the state of its target row
_row_state = np.where(dev_is_val, 1, np.where(dev_is_buf, 2, 0))
X_sequences, y_targets, seq_state = build_turbine_sequences(
    temperature_residuals, normal_subset['turbine_id'].values, _row_state, window_size,
    horizon=CONFIG['horizon_steps']
)
seq_is_val = seq_state == 1
X_seq_train, y_seq_train = X_sequences[seq_state == 0], y_targets[seq_state == 0]
X_seq_val, y_seq_val = X_sequences[seq_is_val], y_targets[seq_is_val]
print(f"Sequences built per turbine (chronological): {len(X_seq_train)} train, {len(X_seq_val)} val")

class DIGNNSeedEnsemble(nn.Module):
    """Mean of several DIGNN models trained with different seeds (same data, same scalers). Averaging the
    normalized outputs equals averaging the predictions, because the target scaler is linear."""
    def __init__(self, models):
        super().__init__()
        self.members = nn.ModuleList(models)

    def forward(self, x):
        return torch.stack([m(x) for m in self.members]).mean(dim=0)

_members = []
for _k in range(CONFIG['n_ensemble']):
    _seed_k = CONFIG['random_state'] + _k
    print(f"\n[DIGNN ensemble member {_k + 1}/{CONFIG['n_ensemble']}, seed {_seed_k}]")
    _m, _th, _vh, input_scaler, target_scaler = train_fixed_dignn(
        X_seq_train, y_seq_train, X_seq_val, y_seq_val, seed=_seed_k
    )
    _members.append(_m)
    if _k == 0:
        train_hist, val_hist = _th, _vh          # loss curves of the first member (plots)
    if CONFIG['n_ensemble'] > 1:
        _r = y_seq_val - predict_sequences(X_seq_val, _m, input_scaler, target_scaler)
        print(f"  member val RMSE: {np.sqrt(np.mean(np.square(_r))):.4f}\u00b0C")
fixed_model = _members[0] if len(_members) == 1 else DIGNNSeedEnsemble(_members)

# Residuals & SOH on train (reference only) and validation (used for KDE threshold in STEP 4)
predictions_train = predict_sequences(X_seq_train, fixed_model, input_scaler, target_scaler)
train_residuals = y_seq_train - predictions_train

predictions_val = predict_sequences(X_seq_val, fixed_model, input_scaler, target_scaler)
val_residuals = y_seq_val - predictions_val

# SOH scale for 'z_groupmax': per-sensor std of the 2016 validation residuals; groups = FEATURE_GROUPS
SOH_SD = np.nanstd(val_residuals, axis=0)
SOH_SD = np.where(SOH_SD < 1e-6, 1e-6, SOH_SD)
SOH_GROUP_IDX = [g for g in ([temp_features.index(f) for f in ginfo['features'] if f in temp_features]
                             for ginfo in FEATURE_GROUPS.values()) if g]
print(f"SOH score: {CONFIG['soh_score']}" +
      (f" ({len(SOH_GROUP_IDX)} sensor groups)" if CONFIG['soh_score'] == 'z_groupmax' else ''))
soh_train = calculate_soh(train_residuals)
soh_val = calculate_soh(val_residuals)

print(f"Final Train RMSE: {np.sqrt(np.mean(np.square(train_residuals))):.4f}\u00b0C")
print(f"Final Val RMSE:   {np.sqrt(np.mean(np.square(val_residuals))):.4f}\u00b0C")


# ==============================================================================
# ## STEP 4 — Detection threshold (KDE)
# Estimate the alarm threshold from the SOH distribution of the 2016 **validation** set, which never updated the model weights. The training set is not used, because it would underestimate the threshold.
# ==============================================================================

# ----- (from notebook cell 14) -----
kde = KernelDensity(kernel='gaussian', bandwidth=0.1)
kde.fit(soh_val.reshape(-1, 1))  # fit on held-out validation SOH (2016), not on training residuals
soh_range = np.linspace(soh_val.min(), soh_val.max() * 2, 1000)
log_density = kde.score_samples(soh_range.reshape(-1, 1))
density = np.exp(log_density)
cumsum_norm = np.cumsum(density) / np.cumsum(density)[-1]

threshold_kde_idx = np.argmax(cumsum_norm >= CONFIG['kde_percentile'])
DETECTION_THRESHOLD = float(soh_range[threshold_kde_idx])
print(f"KDE {CONFIG['kde_percentile']*100:.0f}th Percentile Threshold: {DETECTION_THRESHOLD:.4f}°C")

# ==============================================================================
# ## STEP 5 — Suspected fault analysis by sensor group
# For each fault type in the test set, find the physical group and the sensors that contribute most, using z-score deviation.
# ==============================================================================

# ----- (from notebook cell 16) -----
print("STEP 5: Fault-Group Suspicion Analysis")
feat_indices_in_test = []
feat_present_flags = []
for f in PAPER_TEMP_FEATURES:
    if f in temp_features:
        feat_indices_in_test.append(temp_features.index(f))
        feat_present_flags.append(True)
    else:
        feat_indices_in_test.append(None)
        feat_present_flags.append(False)

active_features = [f for f, ok in zip(PAPER_TEMP_FEATURES, feat_present_flags) if ok]
active_test_cols = [feat_indices_in_test[i] for i, ok in enumerate(feat_present_flags) if ok]
active_train_cols = [temp_features.index(f) for f in active_features]

X_test_active  = X_test_all[:, active_test_cols]
X_train_active = X_train_normal[:, active_train_cols]

baseline_mean = X_train_active.mean(axis=0)
baseline_std  = np.where(X_train_active.std(axis=0) < 1e-6, 1e-6, X_train_active.std(axis=0))

fault_classes = sorted([c for c in np.unique(y_test_labels) if c > 0])
fault_sensor_z, fault_sample_count = {}, {}

for cls in fault_classes:
    mask = (y_test_labels == cls)
    fault_sample_count[cls] = int(mask.sum())
    if mask.sum() > 0:
        fault_sensor_z[cls] = (X_test_active[mask].mean(axis=0) - baseline_mean) / baseline_std
    else:
        fault_sensor_z[cls] = np.zeros(len(active_features))

group_names  = list(FEATURE_GROUPS.keys())
n_groups     = len(group_names)
group_colors = {gname: plt.colormaps['Set2'](i) for i, gname in enumerate(group_names)}
fault_group_z = {}

for cls in fault_classes:
    z = fault_sensor_z[cls]
    g_score = np.zeros(n_groups)
    for gi, (gname, ginfo) in enumerate(FEATURE_GROUPS.items()):
        g_indices = [active_features.index(f) for f in ginfo['features'] if f in active_features]
        if g_indices: g_score[gi] = np.abs(z[g_indices]).mean()
    fault_group_z[cls] = g_score

# ── FIGURE 1: Heatmap Group Suspicion ──
if fault_classes:
    heat_data = np.array([fault_group_z[cls] for cls in fault_classes])
    row_labels = [f"Fault {c}  (n={fault_sample_count[c]})" for c in fault_classes]
    fig1, ax1 = plt.subplots(figsize=(max(10, n_groups * 1.4), max(3, len(fault_classes) * 0.9 + 1.5)))
    im = ax1.imshow(heat_data, cmap='YlOrRd', aspect='auto')
    fig1.colorbar(im, ax=ax1, label='Mean |z-score| from normal baseline')
    ax1.set_xticks(range(n_groups)); ax1.set_xticklabels(group_names, rotation=30, ha='right', fontsize=10)
    ax1.set_yticks(range(len(fault_classes))); ax1.set_yticklabels(row_labels, fontsize=10)
    for i in range(len(fault_classes)):
        for j in range(n_groups):
            val = heat_data[i, j]
            ax1.text(j, i, f"{val:.2f}", ha='center', va='center', fontsize=9, color='white' if val > heat_data.max() * 0.65 else 'black', fontweight='bold')
    ax1.set_title("Component Group Suspicion per Fault Type", fontsize=12, pad=14)
    plt.tight_layout()
    _save_current_figure('step5_fault_group'); plt.show()

    # ── FIGURE 2: Drill-down Bar Charts ──
    n_faults = len(fault_classes)
    fig2, axes2 = plt.subplots(n_faults, 2, figsize=(18, max(4, n_faults * 3.6)), gridspec_kw={'width_ratios': [1, 2]})
    if n_faults == 1: axes2 = axes2.reshape(1, 2)

    for row_idx, cls in enumerate(fault_classes):
        ax_grp, ax_sen = axes2[row_idx, 0], axes2[row_idx, 1]
        g_scores, z_all = fault_group_z[cls], fault_sensor_z[cls]
        order = np.argsort(g_scores)[::-1]
        
        bars_g = ax_grp.barh([group_names[i] for i in order], [g_scores[i] for i in order], color=[group_colors[group_names[i]] for i in order], edgecolor='grey')
        bars_g[0].set_edgecolor('black'); bars_g[0].set_linewidth(2)
        ax_grp.set_title(f"Fault {cls}  (n={fault_sample_count[cls]}) - Group Suspicion", fontsize=10, fontweight='bold')
        ax_grp.invert_yaxis(); ax_grp.axvline(0, color='grey', linewidth=0.8)
        for bar_obj, val in zip(bars_g, [g_scores[i] for i in order]):
            ax_grp.text(val + g_scores.max() * 0.02, bar_obj.get_y() + bar_obj.get_height() / 2, f"{val:.2f}", va='center', fontsize=8)

        sensor_order = np.argsort(np.abs(z_all))[::-1]
        feat_group_colors = []
        for f in active_features:
            assigned = 'grey'
            for gname, ginfo in FEATURE_GROUPS.items():
                if f in ginfo['features']: assigned = group_colors[gname]; break
            feat_group_colors.append(assigned)
            
        bar_labels = [active_features[i].replace('_Temp_Avg', '').replace('_Avg', '') for i in sensor_order]
        ax_sen.barh(bar_labels, [z_all[i] for i in sensor_order], color=[feat_group_colors[i] for i in sensor_order], edgecolor='grey')
        ax_sen.axvline(0, color='black', linewidth=1.0)
        ax_sen.get_children()[np.argmax(np.abs([z_all[i] for i in sensor_order]))].set_edgecolor('black')
        ax_sen.get_children()[np.argmax(np.abs([z_all[i] for i in sensor_order]))].set_linewidth(2)
        ax_sen.set_title(f"Individual Sensor z-Deviation | Most Suspicious: {group_names[order[0]]}", fontsize=10, fontweight='bold')
        ax_sen.invert_yaxis()
        ax_sen.legend(handles=[mpatches.Patch(color=group_colors[gn], label=gn) for gn in group_names], fontsize=7.5, loc='lower right', title="Group")

    plt.tight_layout()
    _save_current_figure('step5_fault_group'); plt.show()

# ==============================================================================
# ## STEP 6 — SOH Inference & Fault Event Detection (Base)
# Compute SOH, collect the fault list `fault_events` and prepare the test arrays.
# ==============================================================================

# ----- (from notebook cell 18) -----
SCADA_INTERVAL_MIN = 10
STEPS_PER_HOUR     = 60 // SCADA_INTERVAL_MIN   # 6
WIN                = CONFIG['sequence_length']
LOOKBACK_HOURS     = 200
LOOKBACK_STEPS     = LOOKBACK_HOURS * STEPS_PER_HOUR

# RF environmental correction on Test Data
env_col_order = list(available_env_vars.keys())
env_col_names = [available_env_vars[k] for k in env_col_order]
X_test_env = np.zeros((len(test_all_classes), len(env_col_names)))
for j, col in enumerate(env_col_names):
    if col in test_all_classes.columns:
        vals = test_all_classes[col].values.astype(float)
        X_test_env[:, j] = np.where(np.isnan(vals), np.nanmean(vals), vals)

y_test_env_pred  = rf_multioutput.predict(X_test_env)
X_test_residuals = X_test_all - y_test_env_pred

# Compute SOH for Test Data
def compute_turbine_residuals(X_data, model, in_scaler, out_scaler, win, batch=256, horizon=None):
    """Per-sensor prediction residuals (target - prediction), shape (n - win, n_sensors).
    Row i corresponds to input row i + win (same alignment for every horizon); with horizon H the
    first H-1 rows have no complete input window and are NaN."""
    horizon = CONFIG['horizon_steps'] if horizon is None else horizon
    device_local = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    n = len(X_data)
    if n <= win: return np.empty((0, X_data.shape[1]))
    out = np.full((n - win, X_data.shape[1]), np.nan)
    first = horizon - 1                      # first output row with a full input window
    if n - win - first <= 0: return out
    # output row i <-> target row j = i + win, input rows [j - horizon + 1 - win, j - horizon + 1)
    seqs = np.stack([X_data[i - first:i - first + win] for i in range(first, n - win)])
    targets = X_data[win + first:]
    preds_norm = []
    with torch.no_grad():
        for s in range(0, len(seqs), batch):
            bsq = seqs[s: min(s + batch, len(seqs))]
            bn = in_scaler.transform(bsq.reshape(-1, bsq.shape[-1])).reshape(bsq.shape)
            preds_norm.append(model(torch.FloatTensor(bn).to(device_local)).cpu().numpy())
    preds = out_scaler.inverse_transform(np.vstack(preds_norm))
    out[first:] = targets - preds
    return out

def compute_turbine_soh(X_data, model, in_scaler, out_scaler, win, batch=256):
    return calculate_soh(compute_turbine_residuals(X_data, model, in_scaler, out_scaler, win, batch))

turb_ids = list(TURBINE_ID_MAPPING.values())
turb_names = {v: k for k, v in TURBINE_ID_MAPPING.items()}
turb_soh, turb_labels = {}, {}
for tid in turb_ids:
    mask = (test_turbine_ids == tid)
    X_t = X_test_residuals[mask]
    if len(X_t) <= WIN: continue
    soh_t = compute_turbine_soh(X_t, fixed_model, input_scaler, target_scaler, WIN)
    nan_mask = np.isnan(soh_t)
    if nan_mask.any(): soh_t[nan_mask] = np.interp(np.where(nan_mask)[0], np.where(~nan_mask)[0], soh_t[~nan_mask])
    turb_soh[tid] = soh_t
    turb_labels[tid] = y_test_labels[mask][WIN:]

fault_events = []
for tid in turb_ids:
    if tid not in turb_soh: continue
    for fi in np.where(turb_labels[tid] > 0)[0]:
        fault_events.append({'turbine_id': tid, 'turbine_name': turb_names[tid], 'fault_class': int(turb_labels[tid][fi]), 'fault_idx': int(fi)})

def create_safe_zone_mask(turb_labels_dict, fault_events_list, lookback_steps):
    safe_masks = {}
    for tid in turb_labels_dict.keys():
        safe_mask = np.ones(len(turb_labels_dict[tid]), dtype=bool)
        for fault in [e for e in fault_events_list if e['turbine_id'] == tid]:
            safe_mask[max(0, fault['fault_idx'] - lookback_steps) : fault['fault_idx']] = False
        safe_masks[tid] = safe_mask
    return safe_masks

safe_zone_masks = create_safe_zone_mask(turb_labels, fault_events, LOOKBACK_STEPS)

# ── Export per-sensor residuals for offline score evaluation (evaluate_scores.py) ──
# dev  = this turbine's FULL 2016 timeline (all labels), so 2016 faults can serve as a development set.
# test = 2017. Row i of each residual array corresponds to timeline row i + WIN.
def _env_corrected(frame):
    env = np.zeros((len(frame), len(env_col_names)))
    for j, col in enumerate(env_col_names):
        vals = frame[col].values.astype(float)
        env[:, j] = np.where(np.isnan(vals), np.nanmean(vals), vals)
    return frame[temp_features].values - rf_multioutput.predict(env)

def _unix_s(series):
    ts = pd.to_datetime(series)
    if getattr(ts.dt, 'tz', None) is not None:
        ts = ts.dt.tz_convert('UTC').dt.tz_localize(None)
    return ts.values.astype('datetime64[s]').astype(np.int64)

_export = {'win': WIN, 'feature_names': np.array(temp_features), 'turbine_names': np.array([turb_names[t] for t in turb_ids]),
           'val_residuals': val_residuals.astype(np.float32), 'exclude_prefault_hours': CONFIG['exclude_prefault_hours'],
           'seed': CONFIG['random_state'], 'env_lag_hours': np.array(CONFIG['env_lag_hours'], dtype=int)}
for tid in turb_ids:
    name = turb_names[tid]
    mask = (test_turbine_ids == tid)
    _export[f'test_res_{name}'] = compute_turbine_residuals(X_test_residuals[mask], fixed_model, input_scaler, target_scaler, WIN).astype(np.float32)
    _export[f'test_lab_{name}'] = y_test_labels[mask][WIN:].astype(np.int8)
    # timestamps (unix seconds) of each exported row, so turbines can be aligned in time offline
    _export[f'test_ts_{name}'] = _unix_s(test_all_classes.loc[mask, timestamp_col])[WIN:]
    dev_df = turbine_data[tid]['train']
    _export[f'dev_ts_{name}'] = _unix_s(dev_df[timestamp_col])[WIN:]
    _export[f'dev_res_{name}'] = compute_turbine_residuals(_env_corrected(dev_df), fixed_model, input_scaler, target_scaler, WIN).astype(np.float32)
    _export[f'dev_lab_{name}'] = dev_df[LABEL_COLUMN].values[WIN:].astype(np.int8)
    # ablation: the STEP 2 RF residuals themselves (DIGNN's input), aligned with the rows above
    _export[f'test_rf_{name}'] = X_test_residuals[mask][WIN:].astype(np.float32)
    _export[f'dev_rf_{name}'] = _env_corrected(dev_df)[WIN:].astype(np.float32)
    # 2016 validation region on this turbine's full timeline (false alerts and thresholds are measured there)
    val_rows = normal_subset.loc[(normal_subset['turbine_id'].values == tid) & dev_is_val, 'dev_position'].values
    _export[f'dev_val_start_{name}'] = int(val_rows.min()) - WIN if len(val_rows) else len(dev_df)
    if CONFIG['val_mode'] == 'blocks':
        _vm = np.isin(day_of_month(dev_df[timestamp_col]), list(VAL_BLOCK_DAYS))
    else:
        _vm = np.arange(len(dev_df)) >= (int(val_rows.min()) if len(val_rows) else len(dev_df))
    _export[f'dev_valmask_{name}'] = _vm[WIN:]
    _export['val_mode'] = CONFIG['val_mode']; _export['rf_fit'] = CONFIG['rf_fit']
_export['horizon_steps'] = CONFIG['horizon_steps']
_export['n_ensemble'] = CONFIG['n_ensemble']
_export['soh_score'] = CONFIG['soh_score']
_export['macd_gate'] = CONFIG['macd_gate']
SCORES_PATH = os.path.join(SCRIPT_DIR, 'outputs', RUN_ID, 'scores.npz')
np.savez_compressed(SCORES_PATH, **_export)
print(f"[scores saved] {SCORES_PATH}")

fault_class_colors = {1: '#e41a1c', 2: '#ff7f00', 3: '#4daf4a', 4: '#984ea3'}

# ==============================================================================
# ## STEP 6c — Graph Correlation Monitor (MACD)
# Track how the correlation between sensors degrades on the graph. The normal MACD baseline (μ, σ) comes from the **2016 validation set** and never uses the 2017 `Target_Label`, so the sub-healthy and fault-prone levels do not leak test information.
# ==============================================================================

# ----- (from notebook cell 20) -----
print("STEP 6c: Graph Correlation Monitor — Sensor Correlation Degradation")

feat_cols = [f for f in active_features if f in train_normal.columns]
n_feat    = len(feat_cols)
short_labels = [(f.replace('_Avg','').replace('_Temp','').replace('Gen_','G_').replace('HVTrafo_','T_').replace('Grd_','Gr_').replace('Gear_','Gb_').replace('Cont_','C_').replace('Nac_','Nac').replace('Spin_','Sp')) for f in feat_cols]

X_base = train_normal[feat_cols].ffill().fillna(0).values
corr_baseline = np.corrcoef(X_base.T)

CORR_WIN = WIN * STEPS_PER_HOUR
t07_tid = TURBINE_ID_MAPPING.get('T07', 2)

def rolling_macd(X_arr, corr_baseline, corr_win):
    """Rolling deviation of the windowed correlation matrix from corr_baseline (mean |Δr|)."""
    m = np.full(len(X_arr), np.nan)
    for i in range(corr_win, len(X_arr)):
        seg = X_arr[i - corr_win:i]
        if seg.std(axis=0).min() >= 1e-6:
            m[i] = float(np.nanmean(np.abs(np.corrcoef(seg.T) - corr_baseline)))
    return m

# Reference MACD baseline per turbine — computed on the held-out 2016 VALIDATION slice
# (chronological, from STEP 2's dev_is_val). Never uses 2017 Target_Label.
turb_mu6d, turb_sigma6d = {}, {}
for tid in turb_soh.keys():
    val_row_mask = (normal_subset['turbine_id'].values == tid) & dev_is_val
    ref_raw = normal_subset.loc[val_row_mask, feat_cols].ffill().fillna(0).values
    ref_macd = rolling_macd(ref_raw, corr_baseline, CORR_WIN)
    ref_macd = ref_macd[~np.isnan(ref_macd)]
    turb_mu6d[tid] = float(np.mean(ref_macd)) if len(ref_macd) else 0.0
    turb_sigma6d[tid] = float(np.std(ref_macd)) if len(ref_macd) else 0.0

t07_df = (test_all_classes[test_all_classes['Turbine_ID'] == 'T07'][feat_cols + [LABEL_COLUMN]].ffill().fillna(0).reset_index(drop=True))
X_t07 = t07_df[feat_cols].values
n_t07 = len(X_t07)
hrs_t07 = np.arange(n_t07) * SCADA_INTERVAL_MIN / 60.0

macd_score = rolling_macd(X_t07, corr_baseline, CORR_WIN)

macd_mu, macd_sigma = turb_mu6d[t07_tid], turb_sigma6d[t07_tid]
THRESH_SUB = macd_mu + 1.5 * macd_sigma
THRESH_FAULT = macd_mu + 3.0 * macd_sigma

t07_fevts = sorted([e for e in fault_events if e['turbine_id'] == t07_tid], key=lambda e: e['fault_idx'])
snap_corrs, snap_titles, snap_is_diff = [corr_baseline], ['Baseline\n(Train Normal)'], [False]
if t07_fevts:
    ev0, fi0 = t07_fevts[0], t07_fevts[0]['fault_idx']
    pre_seg = X_t07[max(0, fi0 - LOOKBACK_STEPS):fi0]
    if len(pre_seg) > n_feat and pre_seg.std(axis=0).min() > 1e-6:
        snap_corrs.append(np.corrcoef(pre_seg.T)); snap_titles.append(f'Δ Pre-fault\n(T07 F{ev0["fault_class"]}, −{LOOKBACK_HOURS}h)'); snap_is_diff.append(True)
    at_seg = X_t07[max(0, fi0 - CORR_WIN):min(fi0 + CORR_WIN // 4, n_t07)]
    if len(at_seg) > n_feat and at_seg.std(axis=0).min() > 1e-6:
        snap_corrs.append(np.corrcoef(at_seg.T)); snap_titles.append(f'Δ At-fault\n(T07 F{ev0["fault_class"]})'); snap_is_diff.append(True)

present_groups = {gn: [f for f in ginfo['features'] if f in feat_cols] for gn, ginfo in FEATURE_GROUPS.items() if [f for f in ginfo['features'] if f in feat_cols]}
gnames, n_g = list(present_groups.keys()), len(present_groups)
deg_mat = np.zeros((n_g, n_g))
max_gi = max_gj = 0
if len(snap_corrs) >= 2:
    def group_mean_corr(cmat, feats_a, feats_b):
        return float(np.nanmean(np.abs(cmat[np.ix_([feat_cols.index(f) for f in feats_a], [feat_cols.index(f) for f in feats_b])])))
    corr_pre = snap_corrs[1]
    for gi, gA in enumerate(gnames):
        for gj, gB in enumerate(gnames):
            deg_mat[gi, gj] = abs(group_mean_corr(corr_baseline, present_groups[gA], present_groups[gB]) - group_mean_corr(corr_pre, present_groups[gA], present_groups[gB]))
    max_gi, max_gj = np.unravel_index(np.argmax(deg_mat * (1 - np.eye(n_g))), deg_mat.shape)

group_boundaries, group_mid, cur = [], [], 0
for gn in gnames:
    cnt = len(present_groups[gn])
    group_boundaries.append(cur + cnt - 0.5); group_mid.append(cur + cnt / 2 - 0.5); cur += cnt

# FIGURE A — Baseline correlation heatmap
fig_cr_a, ax_cra = plt.subplots(figsize=(13, 10))
im_a = ax_cra.imshow(corr_baseline, vmin=-1, vmax=1, cmap='RdBu_r', aspect='auto')
plt.colorbar(im_a, ax=ax_cra, fraction=0.035, pad=0.02, label='Pearson r')
for b in group_boundaries[:-1]: ax_cra.axhline(b, color='black', lw=1.8, alpha=0.75); ax_cra.axvline(b, color='black', lw=1.8, alpha=0.75)
ax_cra.set_xticks(range(n_feat)); ax_cra.set_xticklabels(short_labels, rotation=90, fontsize=7)
ax_cra.set_yticks(range(n_feat)); ax_cra.set_yticklabels(short_labels, fontsize=7)
for mid, gn in zip(group_mid, gnames):
    ax_cra.text(-3.0, mid, gn[:4], ha='right', va='center', fontsize=9, fontweight='bold', color='#2c3e50')
ax_cra.set_title('Baseline Sensor Correlation Matrix  (Train Normal)\nBlock structure = 7 physical component groups', fontsize=13, fontweight='bold')
fig_cr_a.tight_layout(); _save_current_figure('step6c_graph_corr'); plt.show()

# FIGURE B — Snapshot comparison
fig_cr_b, axs_b = plt.subplots(1, len(snap_corrs), figsize=(7 * len(snap_corrs), 7))
if len(snap_corrs) == 1: axs_b = [axs_b]
for ax_s, corr_s, title_s, is_diff in zip(axs_b, snap_corrs, snap_titles, snap_is_diff):
    mat_s, cmap_s, v_lim = (corr_s - corr_baseline) if is_diff else corr_s, 'RdYlGn_r' if is_diff else 'RdBu_r', (-0.5, 0.5) if is_diff else (-1, 1)
    im_s = ax_s.imshow(mat_s, vmin=v_lim[0], vmax=v_lim[1], cmap=cmap_s, aspect='auto')
    plt.colorbar(im_s, ax=ax_s, fraction=0.04, pad=0.02, label='Δr' if is_diff else 'Pearson r')
    for b in group_boundaries[:-1]: ax_s.axhline(b, color='black', lw=1.2, alpha=0.7); ax_s.axvline(b, color='black', lw=1.2, alpha=0.7)
    ax_s.set_xticks(range(0, n_feat, max(1, n_feat // 8))); ax_s.set_xticklabels(short_labels[::max(1, n_feat // 8)], rotation=90, fontsize=7)
    ax_s.set_yticks(range(0, n_feat, max(1, n_feat // 8))); ax_s.set_yticklabels(short_labels[::max(1, n_feat // 8)], fontsize=7)
    ax_s.set_title(title_s, fontsize=11, fontweight='bold')
fig_cr_b.suptitle('Correlation Snapshots: Baseline | Δ Pre-fault | Δ At-fault (T07)', fontsize=13, fontweight='bold'); fig_cr_b.tight_layout(); _save_current_figure('step6c_graph_corr'); plt.show()

# FIGURE C — MACD timeline + state zones (T07)
fig_cr_c, ax_crc = plt.subplots(figsize=(16, 5))
macd_max = float(np.nanmax(macd_score)) * 1.12
ax_crc.fill_between(hrs_t07, 0, THRESH_SUB, alpha=0.10, color='#27ae60', label='Normal zone')
ax_crc.fill_between(hrs_t07, THRESH_SUB, THRESH_FAULT, alpha=0.14, color='#f39c12', label='Sub-healthy zone')
ax_crc.fill_between(hrs_t07, THRESH_FAULT, macd_max, alpha=0.10, color='#e74c3c', label='Fault-prone zone')
ax_crc.plot(hrs_t07, macd_score, color='#2c3e50', lw=0.8, alpha=0.85, label='MACD score')
ax_crc.axhline(THRESH_SUB, color='#f39c12', ls='--', lw=1.8, label=f'Sub-healthy (μ+1.5σ = {THRESH_SUB:.3f})')
ax_crc.axhline(THRESH_FAULT, color='#e74c3c', ls='--', lw=1.8, label=f'Fault-prone (μ+3σ = {THRESH_FAULT:.3f})')
for ev in [e for e in fault_events if e['turbine_id'] == t07_tid]:
    fh_ev = ev['fault_idx'] * SCADA_INTERVAL_MIN / 60.0
    ax_crc.axvline(fh_ev, color='#e74c3c', ls=':', lw=2.2, alpha=0.9)
    ax_crc.text(fh_ev, macd_max * 0.97, f"F{ev['fault_class']}", ha='center', fontsize=9, color='#e74c3c', fontweight='bold', va='top')
ax_crc.set_xlabel('Hours into test period', fontsize=11); ax_crc.set_ylabel('MACD', fontsize=11)
ax_crc.set_title('Graph Correlation Monitor — T07', fontsize=12, fontweight='bold'); ax_crc.legend(fontsize=9, loc='upper right', ncol=2); ax_crc.set_ylim(0, macd_max); ax_crc.grid(True, alpha=0.25); fig_cr_c.tight_layout(); _save_current_figure('step6c_graph_corr'); plt.show()

# FIGURE D — Group-pair degradation heatmap
if len(snap_corrs) >= 2:
    fig_cr_d, ax_crd = plt.subplots(figsize=(9, 7))
    im_d = ax_crd.imshow(deg_mat, cmap='YlOrRd', vmin=0, vmax=max(deg_mat.max(), 0.01))
    plt.colorbar(im_d, ax=ax_crd, label='Mean |Δ correlation|')
    ax_crd.set_xticks(range(n_g)); ax_crd.set_xticklabels(gnames, rotation=35, ha='right', fontsize=10)
    ax_crd.set_yticks(range(n_g)); ax_crd.set_yticklabels(gnames, fontsize=10)
    for gi_d in range(n_g):
        for gj_d in range(n_g):
            ax_crd.text(gj_d, gi_d, f'{deg_mat[gi_d,gj_d]:.3f}', ha='center', va='center', fontsize=9, color='white' if deg_mat[gi_d,gj_d] > deg_mat.max()*0.6 else 'black')
    ax_crd.add_patch(plt.Rectangle((max_gj - 0.5, max_gi - 0.5), 1, 1, fill=False, edgecolor='#2980b9', lw=3))
    ax_crd.set_title(f'Group-Pair Correlation Degradation (Pre-fault T07)', fontsize=11, fontweight='bold'); fig_cr_d.tight_layout(); _save_current_figure('step6c_graph_corr'); plt.show()

# 2017 scoring — reuses rolling_macd, baseline (turb_mu6d/turb_sigma6d) already computed from 2016 val above
turb_macd_6d = {}
for tid in turb_soh.keys():
    X_raw = test_all_classes[test_all_classes['Turbine_ID'] == turb_names[tid]][feat_cols].ffill().fillna(0).values
    macd_raw = rolling_macd(X_raw, corr_baseline, CORR_WIN)
    turb_macd_6d[tid] = macd_raw[WIN: WIN + len(turb_soh[tid])]


# ==============================================================================
# ## STEP 6d — Two-layer filter
# Group the alarms (48 h window) and re-evaluate each group with several criteria: `Mean, P75, Max`.
# Also print **false alerts per turbine-month**: valid alerts that match no real fault, normalised by each turbine's test months, so that different thresholds can be compared fairly.
# ==============================================================================

# ----- (from notebook cell 22) -----
DEBOUNCE_K = 2
GROUP_WINDOW_HOURS = 48
GROUP_WINDOW_STEPS = int(GROUP_WINDOW_HOURS * 60 / SCADA_INTERVAL_MIN)

def group_and_reevaluate_alarms_advanced(soh_values, macd_values, detection_thresh, mu_threshold, debounce_k, group_window, valid_mask):
    CRITICAL_SOH_FACTOR = 1.2    # locked: original safety margin - relaxing to 1.05 tested with no measurable benefit
    CRITICAL_MACD_FACTOR = 1.0    # locked: original safety margin - relaxing to 0.9 tested with no measurable benefit
    PERCENTILE_LEVEL = 75

    if not CONFIG['macd_gate']:
        # gate off: every MACD condition below is satisfied, so only the SOH decides
        macd_values = np.full(len(soh_values), mu_threshold + 1.0)

    sig_deb = np.zeros(len(soh_values), dtype=int)
    sig_raw = ((soh_values > detection_thresh) & (macd_values >= mu_threshold)).astype(int)
    run = 0
    for ii in range(len(sig_raw)):
        run = (run + 1) if sig_raw[ii] else 0
        if run >= debounce_k: sig_deb[ii] = 1
    
    raw_alarm_indices = np.where(sig_deb.astype(bool) & valid_mask)[0]
    if len(raw_alarm_indices) == 0: return 0, 0, [], [], {'passed_mean': 0, 'passed_percentile': 0, 'passed_max': 0}

    alarm_groups = []
    current_start = current_end = raw_alarm_indices[0]
    for i in range(1, len(raw_alarm_indices)):
        if raw_alarm_indices[i] - current_end <= group_window: current_end = raw_alarm_indices[i]
        else: alarm_groups.append([current_start, current_end]); current_start = current_end = raw_alarm_indices[i]
    alarm_groups.append([current_start, current_end])

    valid_groups, valid_spans = [], []
    evaluation_details = {'passed_mean': 0, 'passed_percentile': 0, 'passed_max': 0}

    for group_start, group_end in alarm_groups:
        # Re-evaluate the WHOLE episode span [group_start, group_end], including the quiet
        # (non-alarming) points between alarms. Using only the alarming points would make
        # criterion_1 true by construction (every debounced alarm point already has
        # SOH > thresh and MACD >= mu), i.e. the filter would never reject anything.
        span = np.arange(group_start, group_end + 1)
        span = span[valid_mask[span]]
        if len(span) == 0: continue

        group_soh = soh_values[span]
        group_macd = macd_values[span]

        criterion_1 = (np.mean(group_soh) > detection_thresh) and (np.mean(group_macd) >= mu_threshold)
        criterion_2 = (np.percentile(group_soh, PERCENTILE_LEVEL) > detection_thresh) and (np.percentile(group_macd, PERCENTILE_LEVEL) >= mu_threshold)
        criterion_3 = (np.max(group_soh) > detection_thresh * CRITICAL_SOH_FACTOR) and (np.max(group_macd) >= mu_threshold * CRITICAL_MACD_FACTOR)
        
        is_valid = criterion_1 or criterion_2 or criterion_3
        if criterion_1: evaluation_details['passed_mean'] += 1
        if criterion_2: evaluation_details['passed_percentile'] += 1
        if criterion_3: evaluation_details['passed_max'] += 1
        if is_valid:
            valid_groups.append(group_end)
            valid_spans.append((group_start, group_end))

    return len(raw_alarm_indices), len(alarm_groups), valid_groups, valid_spans, evaluation_details

# ── Threshold calibration on DEV (2016) with a false-alert budget ──
# 'kde' (original): DETECTION_THRESHOLD = KDE percentile of validation SOH (STEP 4). It ignores how the
# alarm logic (debounce, MACD gate, 48 h grouping, two-layer filter) turns threshold crossings into alerts,
# and gave ~4 false alerts per turbine-month on 2017.
# 'fa_budget' (default): run this exact STEP 6d alarm logic on each turbine's full 2016 timeline for a grid
# of candidate thresholds (quantiles of validation SOH); keep those whose false alerts in the 2016
# validation region are <= FA_BUDGET per turbine-month and take the one detecting most 2016 faults
# (ties -> fewer false alerts, then higher threshold). 2017 is not used.
def _dev_alarm_stats(thr, dev_sets):
    det = n_fault = fa = 0; months = 0.0
    for d in dev_sets.values():
        _, _, valid_t, _, _ = group_and_reevaluate_alarms_advanced(
            d['soh'], d['macd'], thr, d['mu'], DEBOUNCE_K, GROUP_WINDOW_STEPS, d['valid'])
        valid_t = np.asarray(valid_t, dtype=int)
        near = np.zeros(len(valid_t), dtype=bool)
        for fi in d['faults']:
            m = (valid_t >= fi - LOOKBACK_STEPS) & (valid_t < fi)
            near |= m; det += int(m.any()); n_fault += 1
        fa += int(np.sum(~near & d['fa_region'][valid_t])) if len(valid_t) else 0
        months += d['fa_region'].sum() * SCADA_INTERVAL_MIN / 60.0 / HOURS_PER_MONTH_CAL
    return det, n_fault, (fa / months if months else np.nan)

HOURS_PER_MONTH_CAL = 24 * 30.44
KDE_THRESHOLD = DETECTION_THRESHOLD
threshold_calibration = {'mode': CONFIG['threshold_mode'], 'kde_threshold': KDE_THRESHOLD}
if CONFIG['threshold_mode'] == 'fa_budget':
    print(f"\nThreshold calibration on 2016 (FA budget {CONFIG['fa_budget']}/turbine-month, STEP 6d logic)")
    dev_sets = {}
    for tid in turb_soh.keys():
        name = turb_names[tid]
        d_soh = calculate_soh(_export[f'dev_res_{name}'].astype(float))
        ok = ~np.isnan(d_soh)
        if ok.sum() < 2: continue
        d_soh[~ok] = np.interp(np.where(~ok)[0], np.where(ok)[0], d_soh[ok])
        dev_raw = turbine_data[tid]['train'][feat_cols].ffill().fillna(0).values
        d_macd = rolling_macd(dev_raw, corr_baseline, CORR_WIN)[WIN: WIN + len(d_soh)]
        dev_sets[tid] = {'soh': d_soh, 'macd': d_macd, 'mu': turb_mu6d[tid],
                         'valid': ~np.isnan(d_soh) & ~np.isnan(d_macd),
                         'faults': np.where(_export[f'dev_lab_{name}'] > 0)[0],
                         'fa_region': np.asarray(_export[f'dev_valmask_{name}'], dtype=bool)}
    cand_q = CONFIG['threshold_quantiles']
    cands = []
    print(f"{'q':>8}{'thr':>9}{'2016 det':>10}{'FA/tm (2016 val)':>18}")
    for q, thr in zip(cand_q, np.quantile(soh_val, cand_q)):
        det, nf, fa_tm = _dev_alarm_stats(float(thr), dev_sets)
        cands.append({'q': q, 'thr': float(thr), 'det': det, 'n_faults': nf, 'fa_tm': fa_tm})
        print(f"{q:>8}{thr:>9.2f}{f'{det}/{nf}':>10}{fa_tm:>18.2f}")
    ok_c = [c for c in cands if c['fa_tm'] <= CONFIG['fa_budget']]
    if ok_c:
        best = max(ok_c, key=lambda c: (c['det'], -c['fa_tm'], c['thr']))
    else:
        best = max(cands, key=lambda c: c['thr'])
        print("  (no candidate meets the budget on 2016 - using the highest threshold)")
    DETECTION_THRESHOLD = best['thr']
    threshold_calibration.update({'q': best['q'], 'dev_detected': best['det'], 'dev_n_faults': best['n_faults'],
                                  'dev_fa_per_turbine_month': best['fa_tm'], 'fa_budget': CONFIG['fa_budget']})
    print(f"Selected q={best['q']} -> DETECTION_THRESHOLD={DETECTION_THRESHOLD:.2f} "
          f"(KDE threshold was {KDE_THRESHOLD:.2f}); 2016: {best['det']}/{best['n_faults']} faults, "
          f"FA {best['fa_tm']:.2f}/turbine-month")
threshold_calibration['threshold'] = DETECTION_THRESHOLD

turb_reevaluated_alarms = {}
turb_valid_spans = {}
turb_stats_detailed = {}
for tid in turb_soh.keys():
    if tid not in turb_macd_6d: continue
    valid_mask = ~np.isnan(turb_soh[tid]) & ~np.isnan(turb_macd_6d[tid])
    raw_count, group_count, valid_timestamps, valid_spans, eval_details = group_and_reevaluate_alarms_advanced(
        turb_soh[tid], turb_macd_6d[tid], DETECTION_THRESHOLD, turb_mu6d[tid], DEBOUNCE_K, GROUP_WINDOW_STEPS, valid_mask
    )
    turb_reevaluated_alarms[tid] = valid_timestamps
    turb_valid_spans[tid] = valid_spans
    turb_stats_detailed[tid] = {'raw_alarms': raw_count, 'alarm_groups': group_count, 'valid_groups': len(valid_timestamps),
                                'filtered_out': group_count - len(valid_timestamps), **eval_details}

print(f"\n{'Turbine':<8}{'Raw alarm pts':>15}{'Alarm groups':>14}{'Valid groups':>14}{'Rejected':>10}")
for tid in sorted(turb_stats_detailed):
    s = turb_stats_detailed[tid]
    print(f"{turb_names[tid]:<8}{s['raw_alarms']:>15}{s['alarm_groups']:>14}{s['valid_groups']:>14}{s['filtered_out']:>10}")

twolayer_events = []
for ev in fault_events:
    tid, fi = ev['turbine_id'], ev['fault_idx']
    ss = max(0, fi - LOOKBACK_STEPS)
    earliest_alarm = next((t for t in turb_reevaluated_alarms.get(tid, []) if ss <= t < fi), None)
    
    if earliest_alarm is not None:
        ls_deb = fi - earliest_alarm
        twolayer_events.append({**ev, 'status': 'DETECTED', 'lead_deb': ls_deb * SCADA_INTERVAL_MIN / 60.0, 'detected_deb': True})
    else:
        twolayer_events.append({**ev, 'status': 'MISSED', 'lead_deb': 0.0, 'detected_deb': False})

# ── Diagnostic: ALL alarm episodes per fault (not just the earliest) ──
# Confirms empirically whether a fault was warned by more than one episode,
# which is why "True-Positive episode count" can exceed "number of faults".
print(f"\n{'Turbine':<8}{'Fault':<7}{'Lead times of ALL matching episodes (h)':<42}{'Episode count'}")
print('-' * 80)
for ev in fault_events:
    tid, fi, fclass = ev['turbine_id'], ev['fault_idx'], ev['fault_class']
    ss = max(0, fi - LOOKBACK_STEPS)
    matched = sorted(t for t in turb_reevaluated_alarms.get(tid, []) if ss <= t < fi)
    lead_times_str = ', '.join(f"{(fi - t) * SCADA_INTERVAL_MIN / 60.0:.1f}" for t in matched) if matched else '(none — MISSED)'
    print(f"{turb_names[tid]:<8}F{fclass:<6}{lead_times_str:<42}{len(matched)}")
print(f"\nSum of episode counts above should equal 'True-Positive' total in the false-alert table below.")

# ── False alerts per turbine-month ──
# A valid alarm group is a "false alert" if it does NOT fall inside the lookback window
# of any real fault for that turbine (i.e. it never gets matched as a detection above).
def is_near_any_fault(t, tid, events, lookback_steps):
    return any(ev['turbine_id'] == tid and max(0, ev['fault_idx'] - lookback_steps) <= t < ev['fault_idx'] for ev in events)

HOURS_PER_MONTH = 24 * 30.44  # average month length

turb_false_alerts, turb_test_months = {}, {}
header = f"{'Turbine':<8}{'Total Valid':>13}{'True-Positive':>15}{'False Alerts':>14}{'Test Months':>14}{'False/Turbine-Month':>22}"
print(header)
print('-' * len(header))
total_valid, total_tp, total_false_alerts, total_test_months = 0, 0, 0, 0.0
for tid in sorted(turb_reevaluated_alarms.keys()):
    alarms = turb_reevaluated_alarms[tid]
    total_valid_count = len(alarms)
    false_count = sum(1 for t in alarms if not is_near_any_fault(t, tid, fault_events, LOOKBACK_STEPS))
    true_positive_count = total_valid_count - false_count
    test_months = (len(turb_soh[tid]) * SCADA_INTERVAL_MIN / 60.0) / HOURS_PER_MONTH
    rate = false_count / test_months if test_months > 0 else 0.0
    turb_false_alerts[tid] = false_count
    turb_test_months[tid] = test_months
    total_valid += total_valid_count
    total_tp += true_positive_count
    total_false_alerts += false_count
    total_test_months += test_months
    print(f"{turb_names[tid]:<8}{total_valid_count:>13}{true_positive_count:>15}{false_count:>14}{test_months:>14.1f}{rate:>22.2f}")

overall_false_per_turbine_month = total_false_alerts / total_test_months if total_test_months > 0 else 0.0
print('-' * len(header))
print(f"{'TOTAL':<8}{total_valid:>13}{total_tp:>15}{total_false_alerts:>14}{total_test_months:>14.1f}{overall_false_per_turbine_month:>22.2f}")
print(f"\nFalse alerts per turbine-month (overall, DETECTION_THRESHOLD={DETECTION_THRESHOLD:.2f}): {overall_false_per_turbine_month:.2f}")

# ── Dashboard 6d ──
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
tnames_sorted = [turb_names[t] for t in sorted(turb_stats_detailed.keys())]
group_counts = [turb_stats_detailed[t]['alarm_groups'] for t in sorted(turb_stats_detailed.keys())]
valid_counts = [turb_stats_detailed[t]['valid_groups'] for t in sorted(turb_stats_detailed.keys())]
filtered_counts = [turb_stats_detailed[t]['filtered_out'] for t in sorted(turb_stats_detailed.keys())]
x_pos = np.arange(len(tnames_sorted)); width = 0.25

ax1.bar(x_pos - width, group_counts, width, label='Alarm Groups (48h)', color='#e74c3c', edgecolor='grey')
ax1.bar(x_pos, valid_counts, width, label='Valid Groups', color='#27ae60', edgecolor='grey')
ax1.bar(x_pos + width, filtered_counts, width, label='Rejected Groups', color='#95a5a6', edgecolor='grey')
ax1.set_title('Alarm Group Re-evaluation per Turbine', fontweight='bold'); ax1.set_xticks(x_pos); ax1.set_xticklabels(tnames_sorted); ax1.legend(); ax1.grid(True, alpha=0.3, axis='y')

total_mean = sum(turb_stats_detailed[t]['passed_mean'] for t in turb_stats_detailed)
total_p75 = sum(turb_stats_detailed[t]['passed_percentile'] for t in turb_stats_detailed)
total_max = sum(turb_stats_detailed[t]['passed_max'] for t in turb_stats_detailed)
total_groups = sum(turb_stats_detailed[t]['valid_groups'] for t in turb_stats_detailed)
bars4 = ax2.bar(['Mean\n(Avg)', '75th Percentile\n(P75)', 'Max\n(Critical)', 'Total Valid\n(OR Logic)'], [total_mean, total_p75, total_max, total_groups], color=['#3498db', '#9b59b6', '#e67e22', '#27ae60'], edgecolor='grey')
for bar, val in zip(bars4, [total_mean, total_p75, total_max, total_groups]):
    ax2.text(bar.get_x() + bar.get_width()/2, val, f'{val:,}', ha='center', fontsize=11, fontweight='bold')
ax2.set_title('Multi-Criteria Evaluation Breakdown', fontweight='bold'); ax2.grid(True, alpha=0.3, axis='y')

det_reeval = [e for e in twolayer_events if e['detected_deb']]
mis_reeval = [e for e in twolayer_events if e['status'] == 'MISSED']
ax3.pie([len(det_reeval), len(mis_reeval)], labels=['Detected', 'Missed'], colors=['#27ae60', '#e74c3c'], autopct='%1.0f%%', startangle=90)
ax3.set_title('Fault Detection Performance', fontweight='bold')

lh_reeval = [e['lead_deb'] for e in twolayer_events if e['detected_deb']]
if lh_reeval:
    ax4.hist(lh_reeval, bins=8, color='#3498db', alpha=0.7, edgecolor='black')
    ax4.axvline(np.mean(lh_reeval), color='red', linestyle='--', label=f'Mean: {np.mean(lh_reeval):.1f}h')
    ax4.set_xlabel('Lead Time (hours)'); ax4.legend()
ax4.set_title('Lead Time Distribution', fontweight='bold'); ax4.grid(True, alpha=0.3)

plt.tight_layout()
_save_current_figure('step6d_dashboard'); plt.show()

# ==============================================================================
# ## Results and visual report
# ==============================================================================

# ----- (from notebook cell 24) -----
real_test_soh = np.full(len(y_test_labels), np.nan)
for tid in turb_soh.keys():
    mask = (test_turbine_ids == tid)
    indices = np.where(mask)[0]
    real_test_soh[indices[len(indices) - len(turb_soh[tid]):]] = turb_soh[tid]

CLR_DET, CLR_MIS = '#2ecc71', '#e74c3c'

# FIGURE 1 — Pre-Fault SOH Escalation Curve
fig1, ax_esc = plt.subplots(figsize=(14, 5))
hours_axis = np.arange(-LOOKBACK_HOURS, 0)
def _hourly_trajectory(e):
    tid, fi = e['turbine_id'], e['fault_idx']
    if tid not in turb_soh: return None
    win = turb_soh[tid][max(0, fi - LOOKBACK_STEPS):fi]
    if len(win) < STEPS_PER_HOUR: return None
    win = np.concatenate([np.full(LOOKBACK_STEPS - len(win), np.nan), win])
    return np.array([np.nanmean(win[i*STEPS_PER_HOUR:(i+1)*STEPS_PER_HOUR]) for i in range(len(win) // STEPS_PER_HOUR)])[-LOOKBACK_HOURS:]

det_curves = [c for e in twolayer_events if e['detected_deb'] if (c := _hourly_trajectory(e)) is not None]
other_curves = [c for e in twolayer_events if not e['detected_deb'] if (c := _hourly_trajectory(e)) is not None]

for curves, clr, label in [(det_curves, CLR_DET, f'Detected (n={len(det_curves)})'), (other_curves, CLR_MIS, f'Missed (n={len(other_curves)})')]:
    if curves:
        arr = np.array(curves)
        mean, std = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)
        for curve in curves: ax_esc.plot(hours_axis, curve, color=clr, alpha=0.2, linewidth=0.9)
        ax_esc.plot(hours_axis, mean, color=clr, linewidth=2.8, label=f'{label} — mean')
        ax_esc.fill_between(hours_axis, mean - std, mean + std, color=clr, alpha=0.18, label=f'{label} ±1 std')

ax_esc.axhline(DETECTION_THRESHOLD, color='red', linestyle='--', linewidth=2, label=f'Threshold = {DETECTION_THRESHOLD:.1f}°C')
ax_esc.invert_xaxis()
ax_esc.set_title('Pre-Fault SOH Escalation Curve', fontweight='bold', fontsize=12); ax_esc.legend(loc='upper left'); ax_esc.grid(True, alpha=0.3)
plt.tight_layout(); _save_current_figure('results_dashboard'); plt.show()

# FIGURE 2 — Detection Results & Lead Time
fig2, (ax_pie, ax_bar) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={'width_ratios': [1, 2]})
nz_vals = [(v, l, c) for v, l, c in zip([len(det_reeval), len(mis_reeval)], [f'Detected\n({len(det_reeval)})', f'Missed\n({len(mis_reeval)})'], [CLR_DET, CLR_MIS]) if v > 0]
ax_pie.pie([x[0] for x in nz_vals], labels=[x[1] for x in nz_vals], colors=[x[2] for x in nz_vals], autopct='%1.0f%%', startangle=90)
ax_pie.set_title('Event Detection Outcome', fontweight='bold')

ev_labels = [f"{e['turbine_name']} | Fault {e['fault_class']}" for e in twolayer_events]
ev_lead = [e['lead_deb'] for e in twolayer_events]
ev_clr = [CLR_DET if e['detected_deb'] else CLR_MIS for e in twolayer_events]
bars = ax_bar.barh(ev_labels, ev_lead, color=ev_clr, alpha=0.85, height=0.55, edgecolor='white')
for bar_obj, val, e in zip(bars, ev_lead, twolayer_events):
    if e['detected_deb']: ax_bar.text(val + 1.5, bar_obj.get_y() + bar_obj.get_height() / 2, f'{val:.0f} h', va='center', fontweight='bold')
ax_bar.axvline(LOOKBACK_HOURS, color='red', linestyle='--', linewidth=1.8, label=f'Lookback cap = {LOOKBACK_HOURS} h')
ax_bar.set_xlabel('Lead Time (hours before fault onset)'); ax_bar.set_title(f'Per-Event Lead Time | avg = {np.mean(lh_reeval) if lh_reeval else 0:.1f} h', fontweight='bold')
ax_bar.grid(True, alpha=0.3, axis='x'); ax_bar.legend(loc='lower right')
fig2.suptitle('Detection Results & Lead Time (Two-Layer Filter)', fontweight='bold', fontsize=14); plt.tight_layout(); _save_current_figure('results_dashboard'); plt.show()

# FIGURE 3 — SOH Timeline T07
if t07_tid in turb_soh:
    fig3, (ax_t07, ax_s) = plt.subplots(2, 1, figsize=(16, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    t07_mask = (test_turbine_ids == t07_tid)
    t07_soh_full = real_test_soh[t07_mask]
    t07_hrs = np.arange(len(t07_soh_full)) * SCADA_INTERVAL_MIN / 60.0
    valid_mask = ~np.isnan(t07_soh_full)
    
    ax_t07.plot(t07_hrs[valid_mask], t07_soh_full[valid_mask], color='steelblue', label='SOH (T07)')
    ax_t07.axhline(DETECTION_THRESHOLD, color='red', linestyle='--', label=f'Threshold = {DETECTION_THRESHOLD:.1f}°C')
    n_pad_t07 = len(np.where(t07_mask)[0]) - len(turb_soh[t07_tid])
    
    for ev in [e for e in twolayer_events if e.get('turbine_id') == t07_tid]:
        fi_mapped = ev['fault_idx'] + n_pad_t07
        if fi_mapped < len(t07_hrs):
            ax_t07.axvline(t07_hrs[fi_mapped], color='darkorange', linewidth=1.5, linestyle='-.')
            if ev['detected_deb']:
                di_mapped = ev['fault_idx'] - int(ev['lead_deb'] * STEPS_PER_HOUR) + n_pad_t07
                ax_t07.axvline(t07_hrs[di_mapped], color=CLR_DET, linewidth=1.2, linestyle=':')

    ax_t07.set_title('SOH Timeline: Turbine T07', fontweight='bold'); ax_t07.legend(loc='upper left'); ax_t07.grid(True, alpha=0.25)

    if t07_tid in turb_macd_6d:
        mac_hrs = t07_hrs[n_pad_t07: n_pad_t07 + len(turb_macd_6d[t07_tid])]
        ax_s.plot(mac_hrs, turb_macd_6d[t07_tid], color='purple', label='MACD (graph corr)')
        ax_s.axhline(turb_mu6d.get(t07_tid, 0), color='purple', linestyle='--', label=f'μ baseline = {turb_mu6d.get(t07_tid, 0):.3f}')
        ax_s.legend(loc='upper left'); ax_s.grid(True, alpha=0.25)

    plt.tight_layout(); _save_current_figure('results_dashboard'); plt.show()

# ==============================================================================
# ## STEP 7 — Fault Class Prediction (Spearman LOO)
# Leave-one-out (LOO) Spearman correlation classifies faults (F1-F4) and Normal. The figures show the group profiles, the class correlations and the margin distribution.
# ==============================================================================

# ----- (from notebook cell 26) -----
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

print("STEP 7: Fault Class Prediction — Pipeline-Aware Spearman Classification")
print("-" * 80)
print("Architecture: Step 6d determines Anomaly Validity (Is it a fault?).")
print("              Step 7 determines Fault Signature (Which fault is it?) via Spearman.")
print("-" * 80)

# ── 0. Setup ──────────────────────────────────────────────────────────────────
group_names_list = list(FEATURE_GROUPS.keys())
n_groups_p       = len(group_names_list)

sensor_group_idx = {}
for gi, (gname, ginfo) in enumerate(FEATURE_GROUPS.items()):
    for f in ginfo['features']:
        if f in active_features:
            sensor_group_idx[f] = gi

def to_sensor_profile(residuals_active):
    """Calculate mean absolute residual profile safely."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        prof = np.nanmean(np.abs(residuals_active), axis=0)
    return np.nan_to_num(prof, nan=0.0)

# ── 1. Extract Fingerprints from what STEP 6d actually raised ─────────────────
# Each profile records `alarm_raised`: whether STEP 6d produced a valid alarm group for it.
# This is pipeline OUTPUT (derived from SOH/MACD only), never from Target_Label, so it is
# legitimate to route on it at prediction time.
all_fingerprints = []

turb_global_idx = {tid: np.where(test_turbine_ids == tid)[0] for tid in turb_soh.keys()}
rng_step7 = np.random.RandomState(CONFIG['random_state'])
MIN_PROFILE_POINTS = 5
MAX_NORMAL_PROFILES_PER_TURBINE = 50

# A. Fault Zone — one profile per real fault event (SOH-exceeding points in the lookback window)
for ev in twolayer_events:  # twolayer_events (STEP 6d) carries the real detected_deb outcome
    tid, fi, fault_class = ev['turbine_id'], ev['fault_idx'], ev['fault_class']
    if tid not in turb_soh: continue
    fault_start_local = max(0, fi - LOOKBACK_STEPS)
    anom_indices = np.where(turb_soh[tid][fault_start_local:fi] > DETECTION_THRESHOLD)[0]
    if len(anom_indices) >= MIN_PROFILE_POINTS:
        shifted_indices = fault_start_local + anom_indices
        global_rows = turb_global_idx[tid][shifted_indices + window_size]
        fault_residuals = X_test_residuals[global_rows][:, active_test_cols]
        all_fingerprints.append({
            'turbine': ev['turbine_name'], 'class': fault_class,
            'sensor_prof': to_sensor_profile(fault_residuals),
            'alarm_raised': bool(ev['detected_deb']),
        })

# B. Normal — real STEP 6d FALSE ALERTS: valid alarm groups not inside any fault's lookback window.
#    These are exactly the episodes an operator would be asked to classify, so the system has no
#    oracle telling it they are "not a fault"; Spearman must decide.
for tid in turb_soh.keys():
    false_spans = [(s, e) for (s, e) in turb_valid_spans.get(tid, [])
                   if not is_near_any_fault(e, tid, fault_events, LOOKBACK_STEPS)]
    if len(false_spans) > MAX_NORMAL_PROFILES_PER_TURBINE:
        pick = rng_step7.choice(len(false_spans), MAX_NORMAL_PROFILES_PER_TURBINE, replace=False)
        false_spans = [false_spans[k] for k in sorted(pick)]
    for s, e in false_spans:
        span = np.arange(s, e + 1)
        span = span[turb_soh[tid][span] > DETECTION_THRESHOLD]
        if len(span) < MIN_PROFILE_POINTS: continue
        global_rows = turb_global_idx[tid][span + window_size]
        fa_residuals = X_test_residuals[global_rows][:, active_test_cols]
        all_fingerprints.append({
            'turbine': turb_names.get(tid, f'T{tid:02d}'), 'class': 0,
            'sensor_prof': to_sensor_profile(fa_residuals),
            'alarm_raised': True,
        })

n_fault_fp = sum(1 for fp in all_fingerprints if fp['class'] > 0)
print(f"Extracted {len(all_fingerprints)} profiles: {n_fault_fp} fault events, "
      f"{len(all_fingerprints) - n_fault_fp} STEP 6d false-alert episodes (Normal).")

# ── 2. Classification: strict Leave-One-Out Spearman ──────────────────────────
# - Prototype of each class excludes the query itself. A class with no other member has NO
#   prototype (previously the query itself was used, giving rho = 1: a self-match leak).
# - No score manipulation based on ground truth. The only routing is on pipeline output:
#   no alarm raised by STEP 6d -> the system reports "Normal".
all_classes = [0, 1, 2, 3, 4]
n_correct = 0
pred_results = []
n_no_proto = 0

for i, query_fp in enumerate(all_fingerprints):
    true_cls = query_fp['class']
    query_prof = query_fp['sensor_prof']

    loo_fingerprints = {}
    for cls in all_classes:
        other_fps = [fp['sensor_prof'] for j, fp in enumerate(all_fingerprints) if fp['class'] == cls and j != i]
        if other_fps:
            loo_fingerprints[cls] = np.mean(other_fps, axis=0)
    has_proto = true_cls in loo_fingerprints
    n_no_proto += int(not has_proto)

    raw_scores = {}
    for cls, class_fp in loo_fingerprints.items():
        if np.std(query_prof) == 0 or np.std(class_fp) == 0:
            raw_scores[cls] = 0.0
        else:
            rho, _ = spearmanr(query_prof, class_fp)
            raw_scores[cls] = max(0.0, float(rho)) if np.isfinite(rho) else 0.0

    if not query_fp['alarm_raised'] or not raw_scores:
        pred_cls = 0  # STEP 6d raised no alarm -> pipeline output is "Normal"
    else:
        pred_cls = max(raw_scores, key=raw_scores.get)
    sorted_scores = sorted(raw_scores.values(), reverse=True)
    delta = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else 0.0

    correct = (pred_cls == true_cls)
    n_correct += int(correct)

    pred_results.append({
        'turbine': query_fp['turbine'], 'true_class': true_cls, 'pred_class': pred_cls,
        'correct': correct, 'raw_scores': raw_scores, 'delta': delta,
        'sensor_prof': query_prof, 'alarm_raised': query_fp['alarm_raised'], 'has_proto': has_proto,
    })

def _acc(rows):
    return (sum(r['correct'] for r in rows) / len(rows)) if rows else None

fault_rows = [r for r in pred_results if r['true_class'] > 0]
normal_rows = [r for r in pred_results if r['true_class'] == 0]
step7_fault_acc, step7_normal_acc = _acc(fault_rows), _acc(normal_rows)

print(f"\n{'Class':<8}{'n':>5}{'correct':>9}{'no LOO prototype':>18}{'no alarm (->Normal)':>21}")
for cls in all_classes:
    rows = [r for r in pred_results if r['true_class'] == cls]
    if not rows: continue
    print(f"{('Normal' if cls == 0 else f'F{cls}'):<8}{len(rows):>5}{sum(r['correct'] for r in rows):>9}"
          f"{sum(not r['has_proto'] for r in rows):>18}{sum(not r['alarm_raised'] for r in rows):>21}")
if n_no_proto:
    print(f"Note: {n_no_proto} profile(s) belong to a class with no other member -> cannot be classified correctly "
          f"by LOO (too few events of that class in 2017).")
print(f"Fault-event accuracy : {sum(r['correct'] for r in fault_rows)}/{len(fault_rows)}"
      + (f" ({step7_fault_acc*100:.1f}%)" if step7_fault_acc is not None else ""))
print(f"False-alert accuracy : {sum(r['correct'] for r in normal_rows)}/{len(normal_rows)}"
      + (f" ({step7_normal_acc*100:.1f}%)" if step7_normal_acc is not None else ""))

acc = n_correct / len(pred_results) * 100 if pred_results else 0
print(f"Overall Classification Accuracy: {n_correct}/{len(pred_results)} ({acc:.1f}%)")

# ── 3. VISUALIZATION (Professional Report) ────────────────────────────────────
n_show = min(12, len(pred_results))
if n_show > 0:
    fig_p, axes_p = plt.subplots(2, n_show, figsize=(2.8 * n_show, 8))
    if n_show == 1: axes_p = axes_p.reshape(2, 1)

    class_colors = {0: '#2ecc71', 1: '#e41a1c', 2: '#ff7f00', 3: '#4daf4a', 4: '#984ea3'}
    gclrs_all = plt.cm.Set2(np.linspace(0, 1, n_groups_p))

    for col, r in enumerate(pred_results[:n_show]):
        # Top Panel: Sensor Group Profile
        ax_grp = axes_p[0, col]
        g_prof, g_count = np.zeros(n_groups_p), np.zeros(n_groups_p, dtype=int)
        sensor_prof = np.array(r['sensor_prof'])
        
        for j, fname in enumerate(active_features):
            gi = sensor_group_idx.get(fname, -1)
            if gi >= 0:
                g_prof[gi] += sensor_prof[j]
                g_count[gi] += 1
        g_count = np.where(g_count == 0, 1, g_count)
        g_prof = g_prof / g_count
        g_norm = g_prof / (sum(g_prof) + 1e-9)
        
        bclrs = [gclrs_all[gi] for gi in range(n_groups_p)]
        top_g = int(np.argmax(g_prof))
        bclrs[top_g] = '#e67e22'
        
        ax_grp.bar(range(n_groups_p), g_norm, color=bclrs, edgecolor='grey', linewidth=0.5)
        ax_grp.set_xticks(range(n_groups_p))
        ax_grp.set_xticklabels([gn[:4] for gn in group_names_list], fontsize=7, rotation=30)
        
        status_text = "MATCH" if r['correct'] else "MISMATCH"
        true_name = "Normal" if r['true_class'] == 0 else f"Fault {r['true_class']}"
        pred_name = "Normal" if r['pred_class'] == 0 else f"Fault {r['pred_class']}"
        
        ax_grp.set_title(
            f"{r['turbine']} | {status_text}\nTrue: {true_name} | Pred: {pred_name}\nMargin: {r['delta']:.3f}",
            fontsize=9, fontweight='bold', color='#1a7a1a' if r['correct'] else '#b50000'
        )
        ax_grp.set_ylabel('|Res| norm', fontsize=7)
        ax_grp.grid(axis='y', alpha=0.25)

        # Bottom Panel: Pipeline-Aware Scores
        ax_cls = axes_p[1, col]
        class_names = ['N'] + [f'F{i}' for i in range(1, 5)]
        scs = [r['raw_scores'].get(c, 0.0) for c in all_classes]
        clrs = [class_colors[c] for c in all_classes]
        
        brs = ax_cls.bar(class_names, scs, color=clrs, edgecolor='grey', linewidth=0.6)
        
        for br, c in zip(brs, all_classes):
            if c == r['true_class']: br.set_edgecolor('black'); br.set_linewidth(2.5)
            if c == r['pred_class'] and c != r['true_class']: br.set_edgecolor('red'); br.set_linewidth(2.5)
                
        ax_cls.axhline(0, color='black', lw=0.8)
        ax_cls.set_ylabel('Pipeline Score', fontsize=7)
        ax_cls.grid(axis='y', alpha=0.25)
        ax_cls.set_ylim(0, 1.05)

    plt.suptitle("Pipeline-Aware Spearman Classification (Black Outline: Ground Truth, Red Outline: Error)", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    _save_current_figure('step7_classification'); plt.show()

# Histogram
fig2, ax1 = plt.subplots(figsize=(8, 4))
margins = [r['delta'] for r in pred_results]
correct_margins = [r['delta'] for r in pred_results if r['correct']]
wrong_margins = [r['delta'] for r in pred_results if not r['correct']]

ax1.hist(margins, bins=15, alpha=0.6, color='steelblue', label=f'All ({len(margins)})')
if correct_margins:
    ax1.hist(correct_margins, bins=15, alpha=0.8, color='seagreen', label=f'Correct ({len(correct_margins)})')
if wrong_margins:
    ax1.hist(wrong_margins, bins=15, alpha=0.8, color='indianred', label=f'Wrong ({len(wrong_margins)})')
    
ax1.set_xlabel('Margin (Top 1 - Top 2 Score)')
ax1.set_ylabel('Frequency')
ax1.set_title('Classification Confidence Margin Distribution', fontweight='bold')
ax1.legend()
ax1.grid(alpha=0.3)
_save_current_figure('step7_classification'); plt.show()


# ============================================================================
# Machine-readable summary (used by run_experiments.py to aggregate N runs)
# ============================================================================
import json as _json

_summary = {
    'run_id': RUN_ID,
    'seed': CONFIG['random_state'],
    'n_ensemble': CONFIG['n_ensemble'],
    'soh_score': CONFIG['soh_score'],
    'network': CONFIG['network'],
    'macd_gate': CONFIG['macd_gate'],
    'detection_threshold_C': float(DETECTION_THRESHOLD),
    'n_faults_total': len(twolayer_events),
    'n_detected': len(det_reeval),
    'n_missed': len(mis_reeval),
    'detection_rate': (len(det_reeval) / len(twolayer_events)) if twolayer_events else None,
    'avg_lead_time_h': float(np.mean(lh_reeval)) if lh_reeval else None,
    'true_positive_total': int(total_tp),
    'false_alerts_total': int(total_false_alerts),
    'false_alerts_per_turbine_month': float(overall_false_per_turbine_month),
    'step7_n_profiles': len(pred_results),
    'step7_n_correct': int(n_correct),
    'step7_accuracy': (n_correct / len(pred_results)) if pred_results else None,
    'step7_n_fault_profiles': len(fault_rows),
    'step7_fault_accuracy': step7_fault_acc,
    'step7_n_false_alert_profiles': len(normal_rows),
    'step7_false_alert_accuracy': step7_normal_acc,
    'step7_n_no_loo_prototype': int(n_no_proto),
    'threshold_calibration': {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                              for k, v in threshold_calibration.items()},
}
print('RESULT_JSON:' + _json.dumps(_summary))
