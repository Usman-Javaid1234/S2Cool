import pandas as pd
import numpy as np
import joblib
import socket
import json
import time
import subprocess
import os

# ══════════════════════════════════════════════════════════════
#  BASE DIR — all paths relative to this file
# ══════════════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ══════════════════════════════════════════════════════════════
#  CONFIG — only change SYSTEM_PYTHON and INTERVAL
# ══════════════════════════════════════════════════════════════
SYSTEM_PYTHON  = r"C:\Users\usman\AppData\Local\Programs\Python\Python313\python.exe"
INTERVAL       = 0.2    # seconds per row (0.2 = presentation speed; 1.0 = real-time feel)
LAUNCH_GRAPHS  = True   # False = don't open the graph windows (feed Omniverse only)

M_DOT_SA       = 0.006362127   # kg/s  supply (product) air   — template cell C6
M_DOT_WA       = 0.006203074   # kg/s  working air            — template cell C7
CP             = 1.02          # kJ/kg·K
H_FG           = 2450.0        # kJ/kg latent heat of vaporisation (2400–2600 depending on temperature)
M_EVAP         = None          # kg/s water evaporated in the wet channel.
                               #   None   -> latent part of Q2 from the energy balance (Q1 − Q2_sensible)
                               #   number -> Q2 = Q2_sensible + M_EVAP·h_fg   (e.g. 5.8e-5)
P_ATM          = 101.325

OMNI_HOST      = "localhost"
OMNI_PORT      = 9997
HUM_PORT       = 9998
HX_PORT        = 9999
WET_PORT       = 9996

# ── All paths relative to BASE_DIR ────────────────────────────
EXCEL_PATH     = os.path.join(BASE_DIR, "model_inputs", "real_s1_fast.xlsx")
SHEET_NAME     = "ModelInputs"

# Models. A .joblib bundle (dict with model + scaler(s) + features) needs nothing else.
# A bare model file (no bundle) uses the *_FALLBACK scalers / feature names.
HUM_MODEL_PATH = os.path.join(BASE_DIR, "models", "humidifier_linear_colI.joblib")
HUM_FALLBACK   = {"x_scaler": os.path.join(BASE_DIR, "models", "scaler_X.pkl"),
                  "y_scaler": os.path.join(BASE_DIR, "models", "scaler_y.pkl"),
                  "features": ["T_WA_in", "T_wb"]}
DRY_MODEL_PATH = os.path.join(BASE_DIR, "models", "s2cool_dry_channel_model_colI.joblib")
WET_MODEL_PATH = os.path.join(BASE_DIR, "models", "s2cool_wet_channel_model.joblib")

HUM_GRAPH      = os.path.join(BASE_DIR, "humidifier_graph.py")
HX_GRAPH       = os.path.join(BASE_DIR, "hx_graph.py")
WET_GRAPH      = os.path.join(BASE_DIR, "wet_graph.py")

print(f"📁 Base dir : {BASE_DIR}")
print(f"📊 Excel    : {EXCEL_PATH}")
print(f"🤖 Hum model: {HUM_MODEL_PATH}")
print(f"🤖 Dry model: {DRY_MODEL_PATH}")
print(f"🤖 Wet model: {WET_MODEL_PATH}")

# ══════════════════════════════════════════════════════════════
#  LOAD EXCEL
# ══════════════════════════════════════════════════════════════
print("\nLoading Excel...")
df = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_NAME, engine='openpyxl')
df = df.sort_values('Time').reset_index(drop=True)
df = df.dropna(subset=['T_WA_in', 'T_wb', 'T_SA_in']).reset_index(drop=True)   # truth columns may be blank

# Optional ground truth for the wet channel (Excel col I = TWA_in, col K = TWA_out).
# Add them with add_wet_columns.py; without them the wet graph shows predictions only.
HAS_WET_TRUTH = {'TWA_in_true', 'TWA_out_true'} <= set(df.columns)

def _opt(row, col):
    v = row[col] if col in row.index else np.nan
    return None if pd.isna(v) else float(v)

rows = []
for _, row in df.iterrows():
    rows.append((
        row['Time'],
        float(row['T_WA_in']),
        float(row['T_wb']),
        float(row['T_SA_in']),
        _opt(row, 'T_SA_out'),
        _opt(row, 'TWA_in_true'),
        _opt(row, 'TWA_out_true'),
    ))

print(f"✅ Loaded {len(rows)} rows.")
print(f"   First: T_WA_in={rows[0][1]:.3f}  T_wb={rows[0][2]:.3f}  T_SA_in={rows[0][3]:.3f}")
print(f"   Rows with measured truth: {sum(r[4] is not None for r in rows)}/{len(rows)}")
print(f"   Wet-channel ground truth: {'yes (TWA_in_true, TWA_out_true)' if HAS_WET_TRUTH else 'no — predictions only'}")

# ══════════════════════════════════════════════════════════════
#  LOAD MODELS — bundles or bare model + scalers
# ══════════════════════════════════════════════════════════════
def load_model(path, label, fallback=None):
    obj = joblib.load(path)
    fallback = fallback or {}
    if isinstance(obj, dict):
        model    = obj['model']
        x_scaler = obj.get('scaler_X', obj.get('scaler'))
        y_scaler = obj.get('scaler_y')
        features = obj.get('features')
        mode     = obj.get('mode') or 'direct'
    else:
        model    = obj
        x_scaler = joblib.load(fallback['x_scaler']) if fallback.get('x_scaler') else None
        y_scaler = joblib.load(fallback['y_scaler']) if fallback.get('y_scaler') else None
        features = None
        mode     = 'direct'
    if features is None:
        features = fallback.get('features')
    if features is None and x_scaler is not None and hasattr(x_scaler, 'feature_names_in_'):
        features = [str(f) for f in x_scaler.feature_names_in_]
    if features is None:
        raise ValueError(f"{label}: no feature names in {os.path.basename(path)}; add them to its fallback config.")
    m = {'label': label, 'model': model, 'x_scaler': x_scaler, 'y_scaler': y_scaler,
         'features': list(features), 'mode': mode}
    print(f"✅ {label} model loaded  inputs={m['features']}  mode={mode}"
          f"{'' if x_scaler is not None else '  (no input scaler)'}")
    return m

def predict(m, available):
    """available: dict of every value this model might need, keyed by feature name."""
    X = pd.DataFrame([[available[f] for f in m['features']]], columns=m['features'])
    Xin = X
    if m['x_scaler'] is not None:
        sc = m['x_scaler']
        Xin = sc.transform(X if hasattr(sc, 'feature_names_in_') else X.values)
    y = np.asarray(m['model'].predict(np.asarray(Xin, dtype=float)), dtype=float).reshape(-1, 1)
    if m['y_scaler'] is not None:
        y = m['y_scaler'].inverse_transform(y)
    return float(y[0, 0])

print("\nLoading models...")
hum = load_model(HUM_MODEL_PATH, "Humidifier", HUM_FALLBACK)
dry = load_model(DRY_MODEL_PATH, "Dry channel")
wet = load_model(WET_MODEL_PATH, "Wet channel")

def predict_humidifier(T_WA_in, T_wb):
    return predict(hum, {'T_WA_in': T_WA_in, 'T_wb': T_wb})

def predict_dry(T_SA_in, T_WA_ch_in):
    # dry model's working-air input is called T_WA_in (col J version) or T_WA_in_db (col I version)
    p = predict(dry, {'T_SA_in': T_SA_in, 'T_WA_in': T_WA_ch_in, 'T_WA_in_db': T_WA_ch_in})
    if dry['mode'] == 'eta':                           # effectiveness model -> temperature
        p = T_SA_in - p * (T_SA_in - T_WA_ch_in)
    return p

def predict_wet(T_WA_ch_in, T_SA_in):
    p = predict(wet, {'TWA_in': T_WA_ch_in, 'T_SA_in': T_SA_in})
    if wet['mode'] == 'delta':                         # rise model -> temperature
        p = T_WA_ch_in + p
    return p

# one test prediction so a wiring problem shows up here, not mid-feed
_t = rows[0]
_h = predict_humidifier(_t[1], _t[2])
print(f"   Test row -> humidifier {_h:.3f} °C | dry {predict_dry(_t[3], _h):.3f} °C | wet {predict_wet(_h, _t[3]):.3f} °C")

# ══════════════════════════════════════════════════════════════
#  PSYCHROMETRIC + HEAT HELPERS
# ══════════════════════════════════════════════════════════════
def psat(T):
    return 0.611 * np.exp(17.27 * T / (T + 237.3))

def compute_omega_out(T_WA_out):
    Ps = psat(T_WA_out)
    return 0.622 * Ps / (P_ATM - Ps)

def rh_from_db_wb(T, Twb):
    """Relative humidity (%) from dry-bulb and wet-bulb (same psychrometric relation as the template)."""
    ws = 0.622 * psat(Twb) / (P_ATM - psat(Twb))
    w = ((2501 - 2.326 * Twb) * ws - 1.006 * (T - Twb)) / (2501 + 1.86 * T - 4.186 * Twb)
    pv = w * P_ATM / (0.622 + w)
    return 100 * pv / psat(T)

def effectiveness(T_in, T_out, T_ref):
    """(T_in − T_out) / (T_in − T_ref): wet-bulb effectiveness (T_ref = T_wb) or dry channel ε (T_ref = working air in)."""
    d = T_in - T_ref
    return (T_in - T_out) / d if abs(d) > 1e-6 else None

def cooling_capacity(T_SA_in, T_SA_out):
    """Q1 (W): heat removed from the product air = m_sa·cp·(T_SA,i − T_SA,o)."""
    return M_DOT_SA * CP * (T_SA_in - T_SA_out) * 1000

def wet_channel_heat(T_WA_in, T_WA_out, Q1):
    """Q2 (W) = m_wa·cp·(T_WA,o − T_WA,i)  +  m_evap·h_fg.
    Returns (Q2_sensible, Q2_latent, Q2_total, m_evap in g/h)."""
    q_sens = M_DOT_WA * CP * (T_WA_out - T_WA_in) * 1000
    if M_EVAP is None:                                   # energy balance: all heat from the product air
        q_lat = Q1 - q_sens                              # that isn't sensible went into evaporation
        m_evap = q_lat / (H_FG * 1000)                   # kg/s
    else:
        m_evap = M_EVAP
        q_lat = M_EVAP * H_FG * 1000
    return q_sens, q_lat, q_sens + q_lat, m_evap * 3600 * 1000

# ══════════════════════════════════════════════════════════════
#  CONNECT TO OMNIVERSE (retry loop)
# ══════════════════════════════════════════════════════════════
print(f"\n⏳ Connecting to Omniverse on port {OMNI_PORT}...")
omni_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
connected = False
for attempt in range(30):
    try:
        omni_sock.connect((OMNI_HOST, OMNI_PORT))
        print(f"✅ Omniverse connected on port {OMNI_PORT}")
        connected = True
        break
    except ConnectionRefusedError:
        print(f"   Attempt {attempt+1}/30 — waiting for Omniverse...")
        time.sleep(1)

if not connected:
    print("❌ Could not connect to Omniverse after 30 attempts.")
    print("   Make sure main_connector.py is running in Omniverse first.")
    input("\nPress Enter to close...")
    exit(1)

# ══════════════════════════════════════════════════════════════
#  LAUNCH GRAPH WINDOWS
# ══════════════════════════════════════════════════════════════
if LAUNCH_GRAPHS:
    print("\n⏳ Launching graph windows...")
    subprocess.Popen([SYSTEM_PYTHON, HUM_GRAPH])
    subprocess.Popen([SYSTEM_PYTHON, HX_GRAPH])
    subprocess.Popen([SYSTEM_PYTHON, WET_GRAPH])
    time.sleep(3)

# ══════════════════════════════════════════════════════════════
#  CONNECT TO GRAPH SOCKETS (retry loop; a graph that never connects is skipped)
# ══════════════════════════════════════════════════════════════
def connect_graph(port, label, attempts=15):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    for attempt in range(attempts):
        try:
            s.connect((OMNI_HOST, port))
            print(f"✅ {label} graph connected on port {port}")
            return s
        except ConnectionRefusedError:
            print(f"   {label} attempt {attempt+1}/{attempts}...")
            time.sleep(1)
    print(f"⚠️  {label} graph not reachable on port {port} — continuing without it.")
    s.close()
    return None

hum_sock = connect_graph(HUM_PORT, "Humidifier")
hx_sock  = connect_graph(HX_PORT,  "HX (dry channel)")
wet_sock = connect_graph(WET_PORT, "Wet channel")

def send(sock, payload):
    if sock is not None:
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))

# ══════════════════════════════════════════════════════════════
#  MAIN FEED LOOP
# ══════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"  Feeding {len(rows)} rows at {INTERVAL}s interval")
print(f"{'='*60}\n")

for i, (time_val, T_WA_in, T_wb, T_SA_in, T_SA_out_true, TWA_in_true, TWA_out_true) in enumerate(rows):
    try:
        # Step 1: Humidifier prediction (working air entering the channel, col I)
        T_WA_out_pred = predict_humidifier(T_WA_in, T_wb)
        omega_out     = compute_omega_out(T_WA_out_pred)

        # Step 2: Dry channel prediction + Q1
        T_SA_out_pred = predict_dry(T_SA_in, T_WA_out_pred)
        Q1            = cooling_capacity(T_SA_in, T_SA_out_pred)

        # Step 3: Wet channel prediction + Q2
        TWA_out_pred  = predict_wet(T_WA_out_pred, T_SA_in)
        Q2_sens, Q2_lat, Q2, evap_gph = wet_channel_heat(T_WA_out_pred, TWA_out_pred, Q1)

        # Step 4: Send to Omniverse
        send(omni_sock, {
            "T_WA_in":       T_WA_in,
            "T_wb":          T_wb,
            "T_WA_out_pred": T_WA_out_pred,
            "omega_out":     omega_out,
            "T_SA_in":       T_SA_in,
            "T_SA_out_pred": T_SA_out_pred,
            "TWA_out_pred":  TWA_out_pred,
            "Q":             Q1,
            "Q1":            Q1,
            "Q2":            Q2,
            "Q2_sens":       Q2_sens,
        })

        # Step 5: Send to humidifier graph
        send(hum_sock, {
            "i":         i,
            "time":      str(time_val),
            "T_WA_in":   T_WA_in,
            "T_WA_out":  T_WA_out_pred,
            "T_WA_out_true": TWA_in_true,          # Excel col I (measured), None if not in the Excel
            "T_wb":      T_wb,
            "RH_in":     rh_from_db_wb(T_WA_in, T_wb),
            "dT":        T_WA_in - T_WA_out_pred,
            "omega_out": omega_out,
        })

        # Step 6: Send to HX (dry channel) graph
        send(hx_sock, {
            "i":             i,
            "time":          str(time_val),
            "T_SA_in":       T_SA_in,
            "T_WA_out_pred": T_WA_out_pred,
            "T_SA_out_pred": T_SA_out_pred,
            "T_SA_out_true": T_SA_out_true,
            "Q":             Q1,
            "eff":           effectiveness(T_SA_in, T_SA_out_pred, T_WA_out_pred),
        })

        # Step 7: Send to wet channel graph
        send(wet_sock, {
            "i":             i,
            "time":          str(time_val),
            "T_SA_in":       T_SA_in,
            "TWA_in_pred":   T_WA_out_pred,        # humidifier output = wet channel inlet
            "TWA_out_pred":  TWA_out_pred,
            "TWA_in_true":   TWA_in_true,          # None if not in the Excel
            "TWA_out_true":  TWA_out_true,
            "Q1":            Q1,
            "Q2_sens":       Q2_sens,
            "Q2_lat":        Q2_lat,
            "Q2":            Q2,
            "evap_gph":      evap_gph,
            "latent_source": "energy balance" if M_EVAP is None else f"m_evap = {M_EVAP:g} kg/s",
        })

        print(f"Row {i+1:>4}/{len(rows)} | "
              f"T_WA_in={T_WA_in:.3f}  "
              f"T_WA_out={T_WA_out_pred:.3f}  "
              f"T_SA_in={T_SA_in:.3f}  "
              f"SA_pred={T_SA_out_pred:.3f}  "
              + (f"SA_true={T_SA_out_true:.3f}  " if T_SA_out_true is not None else "") +
              f"WA_out_pred={TWA_out_pred:.3f}"
              + (f"  WA_out_true={TWA_out_true:.3f}" if TWA_out_true is not None else "") +
              f"  Q1={Q1:.2f}W  Q2_sens={Q2_sens:.2f}W")

        time.sleep(INTERVAL)

    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        print("⚠️  Socket disconnected — stopping feed.")
        break
    except Exception as e:
        print(f"⚠️  Row {i+1} error: {e}")
        continue

# ── Cleanup ───────────────────────────────────────────────────
for s in (hum_sock, hx_sock, wet_sock, omni_sock):
    if s is not None:
        s.close()
print("\n✅ Feed complete. All sockets closed.")
input("Press Enter to close...")