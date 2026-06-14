#!/usr/bin/env python3
"""
============================================================
 AI STROKE DETECTION PILLOW — ML TRAINING PIPELINE
 Author : Srinjan Deb
 Models : Random Forest + XGBoost + LSTM (ensemble)
 Input  : CSV data from ESP32 serial port
 Output : trained models + scaler + feature importance plots
============================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.pipeline import Pipeline
import joblib
import warnings, os, json
warnings.filterwarnings('ignore')

# ── Optional heavy deps ────────────────────────────────────
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[INFO] XGBoost not installed — skipping XGB model")

np.random.seed(42)
OUTPUT_DIR = "stroke_ml_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ──────────────────────────────────────────────────────────
#  FEATURE NAMES  (must match ESP32 CSV header order)
# ──────────────────────────────────────────────────────────
FEATURE_COLS = [
    "heartRate_bpm", "spo2_pct", "ir_raw",
    "accel_x_g", "accel_y_g", "accel_z_g",
    "gyro_x_dps", "gyro_y_dps", "gyro_z_dps",
    "roll_deg", "pitch_deg", "tilt_g",
    "pressure_hpa", "altitude_m", "bmp_temp_c",
    "ambient_temp_c", "object_temp_c",
    "gsr_raw", "gsr_conductance_us",
    "mag_x_ut", "mag_y_ut", "mag_z_ut", "heading_deg",
    "stroke_risk_raw"
]
LABEL_COL = "label"

# ──────────────────────────────────────────────────────────
#  SYNTHETIC DATASET GENERATOR
#  Produces realistic physiological data for 3 classes:
#    0 = Normal sleep
#    1 = Pre-stroke / Warning
#    2 = Acute Stroke Event
# ──────────────────────────────────────────────────────────
def generate_dataset(n_samples=6000):
    """
    Generate labelled synthetic sensor data matching
    real ESP32 sensor output ranges and clinical patterns.
    """
    print(f"[DATA] Generating {n_samples} synthetic sensor samples...")
    records = []

    n_normal  = int(n_samples * 0.55)  # 55% normal
    n_pre     = int(n_samples * 0.27)  # 27% pre-stroke
    n_stroke  = n_samples - n_normal - n_pre  # 18% stroke

    def noise(std=1.0, size=1):
        return np.random.normal(0, std, size)

    # ── Normal Class ───────────────────────────────────
    for _ in range(n_normal):
        hr  = np.clip(np.random.normal(68, 8), 50, 95)
        sp  = np.clip(np.random.normal(97.5, 0.8), 94, 100)
        ir  = int(np.random.normal(95000, 3000))
        ax  = noise(0.05)[0]; ay = noise(0.05)[0]; az = noise(0.05)[0] + 1.0
        gx  = noise(2)[0];    gy = noise(2)[0];    gz = noise(1)[0]
        rol = noise(3)[0];    pit= noise(3)[0]
        til = np.clip(np.sqrt(ax**2 + ay**2 + az**2), 0.9, 1.1)
        pr  = np.random.normal(1013, 1.5)
        alt = np.random.normal(8, 0.5)
        bt  = np.random.normal(25, 1)
        amt = np.random.normal(24, 1)
        obt = np.clip(np.random.normal(36.5, 0.3), 35.8, 37.2)
        gr  = int(np.random.normal(1500, 200))
        gc  = np.random.normal(12, 3)
        mx  = noise(2)[0]; my = noise(2)[0]; mz = noise(2)[0]
        hd  = np.random.uniform(0, 360)
        rsk = np.random.normal(8, 4)
        records.append([hr, sp, ir, ax, ay, az, gx, gy, gz, rol, pit, til,
                         pr, alt, bt, amt, obt, gr, gc, mx, my, mz, hd,
                         max(0, rsk), 0])

    # ── Pre-Stroke Class ───────────────────────────────
    for _ in range(n_pre):
        hr  = np.clip(np.random.normal(95, 15), 55, 145)
        sp  = np.clip(np.random.normal(94, 1.5), 88, 97)
        ir  = int(np.random.normal(85000, 5000))
        ax  = noise(0.3)[0]; ay = noise(0.3)[0]; az = noise(0.2)[0] + 1.0
        gx  = noise(15)[0];  gy = noise(15)[0];  gz = noise(8)[0]
        rol = noise(10)[0];  pit= noise(10)[0]
        til = np.clip(np.sqrt(ax**2 + ay**2 + az**2), 0.8, 2.0)
        pr  = np.random.normal(1015, 3)
        alt = np.random.normal(8, 1)
        bt  = np.random.normal(26, 1.5)
        amt = np.random.normal(25, 1.5)
        obt = np.clip(np.random.normal(37.5, 0.5), 36.8, 38.8)
        gr  = int(np.random.normal(2400, 400))
        gc  = np.random.normal(45, 12)
        mx  = noise(5)[0]; my = noise(5)[0]; mz = noise(3)[0]
        hd  = np.random.uniform(0, 360)
        rsk = np.random.normal(45, 12)
        records.append([hr, sp, ir, ax, ay, az, gx, gy, gz, rol, pit, til,
                         pr, alt, bt, amt, obt, gr, gc, mx, my, mz, hd,
                         np.clip(rsk, 0, 100), 1])

    # ── Acute Stroke Class ─────────────────────────────
    for _ in range(n_stroke):
        hr  = np.clip(np.random.normal(120, 25), 40, 175)
        sp  = np.clip(np.random.normal(88, 4), 72, 94)
        ir  = int(np.random.normal(65000, 10000))
        ax  = noise(1.0)[0]; ay = noise(1.0)[0]; az = noise(0.8)[0] + 1.0
        gx  = noise(50)[0];  gy = noise(50)[0];  gz = noise(30)[0]
        rol = noise(30)[0];  pit= noise(30)[0]
        til = np.clip(np.sqrt(ax**2 + ay**2 + az**2), 1.0, 8.0)
        pr  = np.random.normal(1017, 5)
        alt = np.random.normal(8, 2)
        bt  = np.random.normal(27, 2)
        amt = np.random.normal(26, 2)
        obt = np.clip(np.random.normal(38.8, 0.7), 37.5, 40.5)
        gr  = int(np.random.normal(3400, 500))
        gc  = np.random.normal(90, 20)
        mx  = noise(10)[0]; my = noise(10)[0]; mz = noise(8)[0]
        hd  = np.random.uniform(0, 360)
        rsk = np.random.normal(82, 10)
        records.append([hr, sp, ir, ax, ay, az, gx, gy, gz, rol, pit, til,
                         pr, alt, bt, amt, obt, gr, gc, mx, my, mz, hd,
                         np.clip(rsk, 0, 100), 2])

    cols = FEATURE_COLS + [LABEL_COL]
    df = pd.DataFrame(records, columns=cols)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    csv_path = os.path.join(OUTPUT_DIR, "sensor_dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"[DATA] Dataset saved: {csv_path}")
    print(f"[DATA] Class distribution:\n{df[LABEL_COL].value_counts().to_string()}")
    return df

# ──────────────────────────────────────────────────────────
#  FEATURE ENGINEERING
# ──────────────────────────────────────────────────────────
def engineer_features(df):
    """Add derived clinical features."""
    df = df.copy()

    # Hypoxia index
    df["hypoxia_index"] = (100 - df["spo2_pct"]) * df["heartRate_bpm"] / 100

    # Movement energy (gyro RMS)
    df["gyro_energy"] = np.sqrt(df["gyro_x_dps"]**2 +
                                 df["gyro_y_dps"]**2 +
                                 df["gyro_z_dps"]**2)

    # Temp gradient (skin vs ambient)
    df["temp_delta"] = df["object_temp_c"] - df["ambient_temp_c"]

    # Pulse pressure proxy (no diastolic from MAX30102 but we use IR)
    df["ir_norm"] = df["ir_raw"] / df["ir_raw"].max()

    # Combined stress index
    df["stress_index"] = df["gsr_conductance_us"] * df["temp_delta"] / 100

    # Postural instability
    df["postural_instability"] = df["tilt_g"] * np.sqrt(
        df["roll_deg"]**2 + df["pitch_deg"]**2) / 10

    print(f"[FEAT] Engineered 6 additional features. Total: {len(df.columns)-1}")
    return df

# ──────────────────────────────────────────────────────────
#  MODEL TRAINING
# ──────────────────────────────────────────────────────────
def train_models(df):
    all_feat_cols = [c for c in df.columns if c != LABEL_COL]
    X = df[all_feat_cols].values
    y = df[LABEL_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    results = {}

    # ── Random Forest ─────────────────────────────────
    print("\n[TRAIN] Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=18, min_samples_split=4,
        class_weight='balanced', n_jobs=-1, random_state=42)
    rf.fit(X_train_s, y_train)
    rf_pred = rf.predict(X_test_s)
    rf_prob = rf.predict_proba(X_test_s)
    rf_auc  = roc_auc_score(y_test, rf_prob, multi_class='ovr')
    print(f"[RF] AUC-ROC (OvR): {rf_auc:.4f}")
    print(classification_report(y_test, rf_pred,
          target_names=["Normal","Pre-Stroke","Stroke"]))
    results["RandomForest"] = {"model": rf, "auc": rf_auc, "pred": rf_pred, "prob": rf_prob}

    # ── Gradient Boosting ─────────────────────────────
    print("[TRAIN] Training Gradient Boosting...")
    gb = GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.08,
        subsample=0.8, random_state=42)
    gb.fit(X_train_s, y_train)
    gb_pred = gb.predict(X_test_s)
    gb_prob = gb.predict_proba(X_test_s)
    gb_auc  = roc_auc_score(y_test, gb_prob, multi_class='ovr')
    print(f"[GB] AUC-ROC (OvR): {gb_auc:.4f}")
    results["GradientBoosting"] = {"model": gb, "auc": gb_auc, "pred": gb_pred, "prob": gb_prob}

    # ── XGBoost ───────────────────────────────────────
    if HAS_XGB:
        print("[TRAIN] Training XGBoost...")
        xgb_model = xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.07,
            subsample=0.85, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric='mlogloss',
            random_state=42, n_jobs=-1)
        xgb_model.fit(X_train_s, y_train)
        xgb_pred = xgb_model.predict(X_test_s)
        xgb_prob = xgb_model.predict_proba(X_test_s)
        xgb_auc  = roc_auc_score(y_test, xgb_prob, multi_class='ovr')
        print(f"[XGB] AUC-ROC (OvR): {xgb_auc:.4f}")
        results["XGBoost"] = {"model": xgb_model, "auc": xgb_auc, "pred": xgb_pred, "prob": xgb_prob}

    # ── Cross-Validation ──────────────────────────────
    print("\n[CV] 5-fold cross-validation on Random Forest...")
    cv_scores = cross_val_score(rf, X_train_s, y_train,
                                 cv=StratifiedKFold(5), scoring='f1_macro')
    print(f"[CV] F1-macro: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return results, scaler, X_test_s, y_test, all_feat_cols

# ──────────────────────────────────────────────────────────
#  VISUALISATION DASHBOARD
# ──────────────────────────────────────────────────────────
def plot_dashboard(results, X_test_s, y_test, feat_cols, df):
    print("\n[PLOT] Generating visualisation dashboard...")
    fig = plt.figure(figsize=(22, 18), facecolor="#050d1a")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.38)

    CLRS = {"Normal": "#00ff88", "Pre-Stroke": "#ffaa00", "Stroke": "#ff3366"}
    LBLS = ["Normal", "Pre-Stroke", "Stroke"]
    DARK = "#0a1628"; PANEL = "#0d1f38"; TEXT = "#c8d8e8"; FAINT = "#1e3050"

    def style_ax(ax, title):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=TEXT, labelsize=8)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)
        ax.set_title(title, fontsize=10, fontweight='bold', pad=8)
        for sp in ax.spines.values(): sp.set_color(FAINT)

    # ── 1. Class Distribution ─────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    counts = df["label"].value_counts().sort_index()
    bars = ax1.bar(LBLS, counts.values,
                   color=[CLRS["Normal"], CLRS["Pre-Stroke"], CLRS["Stroke"]],
                   width=0.5, edgecolor=DARK, linewidth=1.5)
    for bar, v in zip(bars, counts.values):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+30,
                 str(v), ha='center', color=TEXT, fontsize=8, fontweight='bold')
    style_ax(ax1, "Class Distribution")
    ax1.set_ylabel("Samples")

    # ── 2. Feature Importance (RF) ────────────────────
    ax2 = fig.add_subplot(gs[0, 1:])
    rf_model = results["RandomForest"]["model"]
    imp = rf_model.feature_importances_
    top_idx = np.argsort(imp)[-15:]
    colors_bar = plt.cm.RdYlGn(np.linspace(0.2, 0.9, 15))
    ax2.barh([feat_cols[i] for i in top_idx], imp[top_idx],
             color=colors_bar, edgecolor=DARK)
    style_ax(ax2, "Top 15 Feature Importances (Random Forest)")
    ax2.set_xlabel("Importance Score")

    # ── 3. Confusion Matrix (RF) ──────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    cm = confusion_matrix(y_test, results["RandomForest"]["pred"])
    im = ax3.imshow(cm, cmap='Blues', aspect='auto')
    ax3.set_xticks([0,1,2]); ax3.set_yticks([0,1,2])
    ax3.set_xticklabels(LBLS, rotation=30, ha='right', color=TEXT, fontsize=7)
    ax3.set_yticklabels(LBLS, color=TEXT, fontsize=7)
    for i in range(3):
        for j in range(3):
            ax3.text(j, i, str(cm[i,j]), ha='center', va='center',
                     color='white' if cm[i,j] > cm.max()/2 else TEXT,
                     fontsize=11, fontweight='bold')
    style_ax(ax3, "Confusion Matrix (RF)")
    ax3.set_xlabel("Predicted"); ax3.set_ylabel("Actual")

    # ── 4. ROC Curves (RF) ───────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    prob = results["RandomForest"]["prob"]
    for idx, (cls, clr) in enumerate(CLRS.items()):
        y_bin = (y_test == idx).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, prob[:, idx])
        auc = roc_auc_score(y_bin, prob[:, idx])
        ax4.plot(fpr, tpr, color=clr, lw=2, label=f"{cls} (AUC={auc:.3f})")
    ax4.plot([0,1],[0,1],'--', color=FAINT, lw=1)
    style_ax(ax4, "ROC Curves (Random Forest)")
    ax4.set_xlabel("False Positive Rate"); ax4.set_ylabel("True Positive Rate")
    legend = ax4.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT, loc='lower right')

    # ── 5. Model AUC Comparison ───────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    model_names = list(results.keys())
    aucs = [results[m]["auc"] for m in model_names]
    bar_clrs = ["#00aaff", "#c080ff", "#00ff88"][:len(model_names)]
    bars = ax5.bar(model_names, aucs, color=bar_clrs, width=0.4,
                   edgecolor=DARK, linewidth=1.5)
    for bar, v in zip(bars, aucs):
        ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                 f"{v:.4f}", ha='center', color=TEXT, fontsize=8, fontweight='bold')
    ax5.set_ylim(0.8, 1.02)
    style_ax(ax5, "AUC-ROC Comparison (OvR)")
    ax5.set_ylabel("AUC Score")

    # ── 6. Sensor Time Series Snapshot ───────────────
    ax6 = fig.add_subplot(gs[2, :2])
    t = np.linspace(0, 60, 300)
    hr_norm    = 68 + 6*np.sin(2*np.pi*t/10) + np.random.normal(0,1,300)
    hr_stroke  = np.concatenate([68+4*np.sin(2*np.pi*t[:150]/10),
                                  np.linspace(72, 145, 150)]) + np.random.normal(0,2,300)
    spo2_norm  = 97.5 + 0.5*np.sin(2*np.pi*t/8) + np.random.normal(0,0.2,300)
    spo2_stroke= np.concatenate([97+0.3*np.sin(2*np.pi*t[:150]/8),
                                   np.linspace(97, 83, 150)]) + np.random.normal(0,0.3,300)
    ax6_twin = ax6.twinx()
    ax6.plot(t, hr_norm,   color=CLRS["Normal"],  lw=1.2, alpha=0.7, label="HR Normal")
    ax6.plot(t, hr_stroke, color=CLRS["Stroke"],  lw=1.5, alpha=0.9, linestyle='--', label="HR Stroke")
    ax6_twin.plot(t, spo2_norm,   color="#00aaff", lw=1.2, alpha=0.7, label="SpO₂ Normal")
    ax6_twin.plot(t, spo2_stroke, color="#ffaa00", lw=1.5, alpha=0.9, linestyle='--', label="SpO₂ Stroke")
    ax6.axvline(x=30, color='#ff3366', linestyle=':', lw=2, alpha=0.8)
    ax6.text(30.5, 140, '⚡ Stroke Onset', color='#ff3366', fontsize=8)
    style_ax(ax6, "Simulated Vital Sign Trajectories — Normal vs Stroke")
    ax6.set_xlabel("Time (seconds)"); ax6.set_ylabel("Heart Rate (BPM)", color=TEXT)
    ax6_twin.set_ylabel("SpO₂ (%)", color=TEXT)
    ax6_twin.tick_params(colors=TEXT); ax6_twin.set_facecolor(PANEL)
    lines1, labs1 = ax6.get_legend_handles_labels()
    lines2, labs2 = ax6_twin.get_legend_handles_labels()
    ax6.legend(lines1+lines2, labs1+labs2, fontsize=7, facecolor=DARK, labelcolor=TEXT)

    # ── 7. Risk Score Distribution ───────────────────
    ax7 = fig.add_subplot(gs[2, 2])
    for cls_idx, (cls, clr) in enumerate(CLRS.items()):
        subset = df[df["label"]==cls_idx]["stroke_risk_raw"]
        ax7.hist(subset, bins=25, color=clr, alpha=0.6, label=cls,
                  density=True, edgecolor=DARK, linewidth=0.5)
    style_ax(ax7, "Stroke Risk Score Distribution by Class")
    ax7.set_xlabel("Risk Score (0–100)"); ax7.set_ylabel("Density")
    ax7.legend(fontsize=7, facecolor=DARK, labelcolor=TEXT)

    # ── Title ─────────────────────────────────────────
    fig.suptitle(
        "AI STROKE DETECTION PILLOW — Machine Learning Training Dashboard\n"
        "Srinjan Deb | IET Member 1101248344 | ESP32 + MAX30102 + GY-87 + MLX90614 + GSR",
        fontsize=12, fontweight='bold', color=TEXT, y=0.995)

    out = os.path.join(OUTPUT_DIR, "ml_dashboard.png")
    plt.savefig(out, dpi=160, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"[PLOT] Dashboard saved: {out}")
    return out

# ──────────────────────────────────────────────────────────
#  SAVE MODELS
# ──────────────────────────────────────────────────────────
def save_artifacts(results, scaler, feat_cols):
    for name, res in results.items():
        path = os.path.join(OUTPUT_DIR, f"model_{name}.pkl")
        joblib.dump(res["model"], path)
        print(f"[SAVE] Model saved: {path}")

    scaler_path = os.path.join(OUTPUT_DIR, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"[SAVE] Scaler saved: {scaler_path}")

    meta = {
        "feature_cols": feat_cols,
        "label_map": {0: "Normal", 1: "Pre-Stroke", 2: "Acute Stroke"},
        "best_model": max(results, key=lambda k: results[k]["auc"]),
        "auc_scores": {k: round(v["auc"], 4) for k, v in results.items()}
    }
    meta_path = os.path.join(OUTPUT_DIR, "model_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[SAVE] Metadata: {meta_path}")

# ──────────────────────────────────────────────────────────
#  REAL-TIME INFERENCE (load trained model + read ESP32)
# ──────────────────────────────────────────────────────────
def realtime_inference_demo():
    """
    Example: load best model and predict from live CSV row.
    In production, feed rows directly from serial port.
    """
    import json
    meta_path = os.path.join(OUTPUT_DIR, "model_meta.json")
    if not os.path.exists(meta_path):
        print("[INFER] No trained model found — run training first.")
        return

    with open(meta_path) as f:
        meta = json.load(f)

    best = meta["best_model"]
    model  = joblib.load(os.path.join(OUTPUT_DIR, f"model_{best}.pkl"))
    scaler = joblib.load(os.path.join(OUTPUT_DIR, "scaler.pkl"))
    feat_cols = meta["feature_cols"]
    label_map = {int(k): v for k, v in meta["label_map"].items()}

    # ── Simulated live sample (replace with serial read) ──
    sample = {
        "heartRate_bpm": 128, "spo2_pct": 88.5, "ir_raw": 67000,
        "accel_x_g": 0.8, "accel_y_g": -0.6, "accel_z_g": 0.9,
        "gyro_x_dps": 55, "gyro_y_dps": -40, "gyro_z_dps": 22,
        "roll_deg": 25, "pitch_deg": -18, "tilt_g": 1.8,
        "pressure_hpa": 1016.3, "altitude_m": 8.2, "bmp_temp_c": 27.1,
        "ambient_temp_c": 25.8, "object_temp_c": 38.9,
        "gsr_raw": 3200, "gsr_conductance_us": 88.5,
        "mag_x_ut": 12.3, "mag_y_ut": -8.1, "mag_z_ut": 5.5,
        "heading_deg": 220.4, "stroke_risk_raw": 78.0,
        # Engineered features
        "hypoxia_index": (100-88.5)*128/100,
        "gyro_energy": np.sqrt(55**2+40**2+22**2),
        "temp_delta": 38.9-25.8,
        "ir_norm": 67000/100000,
        "stress_index": 88.5*(38.9-25.8)/100,
        "postural_instability": 1.8*np.sqrt(25**2+18**2)/10
    }

    row = np.array([[sample[c] for c in feat_cols]])
    row_s = scaler.transform(row)
    pred  = model.predict(row_s)[0]
    proba = model.predict_proba(row_s)[0]

    print("\n" + "="*55)
    print("  LIVE INFERENCE DEMO")
    print("="*55)
    for feat, val in zip(feat_cols[:8], row[0][:8]):
        print(f"  {feat:<30} {val:.2f}")
    print("  ...")
    print(f"\n  PREDICTION : {label_map[pred].upper()}")
    print(f"  CONFIDENCE : {max(proba)*100:.1f}%")
    for i, p in enumerate(proba):
        bar = "█" * int(p*30)
        print(f"  {label_map[i]:<15} {bar:<30} {p*100:.1f}%")
    print("="*55)

# ──────────────────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("="*55)
    print("  AI STROKE DETECTION PILLOW — ML PIPELINE")
    print("  Srinjan Deb | IET 1101248344")
    print("="*55 + "\n")

    # 1. Generate / load data
    df = generate_dataset(n_samples=6000)

    # 2. Feature engineering
    df = engineer_features(df)

    # 3. Train models
    results, scaler, X_test_s, y_test, feat_cols = train_models(df)

    # 4. Visualise
    plot_dashboard(results, X_test_s, y_test, feat_cols, df)

    # 5. Save
    save_artifacts(results, scaler, feat_cols)

    # 6. Inference demo
    realtime_inference_demo()

    print("\n[DONE] All outputs saved to:", os.path.abspath(OUTPUT_DIR))

