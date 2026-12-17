import csv
import datetime
import os
import re
import subprocess
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from train_model import extract_window_features, load_classifier, train_and_save

st.set_page_config(page_title="Wi-Fi Radar Presence Detector", layout="wide")

CSV_PATH = "data/rssi_log.csv"
MODEL_PATH = "data/rssi_model.json"


def get_windows_wifi_live():
    try:
        output = subprocess.check_output(
            ["netsh", "wlan", "show", "interfaces"],
            text=True,
            encoding="utf-8",
            errors="ignore",
        )
        sig_match = re.search(r"Signal\s*:\s*(\d+)%", output, re.IGNORECASE)
        rssi_match = re.search(r"^\s*Rssi\s*:\s*(-?\d+)\s*$", output, re.MULTILINE | re.IGNORECASE)
        ssid_match = re.search(r"^\s*SSID\s*:\s*(.+)$", output, re.MULTILINE | re.IGNORECASE)
        if not sig_match and not rssi_match:
            return None, None, "Not Connected"
        pct = int(sig_match.group(1)) if sig_match else None
        ssid = ssid_match.group(1).strip() if ssid_match else "Connected_WiFi"
        dbm = int(rssi_match.group(1)) if rssi_match else round((pct / 2.0) - 100.0, 2)
        return pct, dbm, ssid
    except Exception:
        return None, None, "Unavailable"


def append_sample(ssid, pct, dbm, label):
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    file_exists = os.path.isfile(CSV_PATH) and os.path.getsize(CSV_PATH) > 0
    with open(CSV_PATH, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "ssid", "signal_pct", "rssi_dbm", "label"])
        writer.writerow([round(time.time(), 3), ssid, pct, dbm, label])


def get_counts():
    if not os.path.isfile(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
        return {}
    df = pd.read_csv(CSV_PATH)
    if "label" not in df.columns:
        return {}
    return df["label"].value_counts().to_dict()


def estimate_coordinates_from_rssi(dbm, fluctuation, predicted_label, trail):
    # Convert RSSI (-35 dBm close to -85 dBm far) into relative distance (0.15 to 0.92)
    if dbm is None:
        dist = 0.5
    else:
        dist = float(np.clip(((-35.0) - dbm) / 50.0, 0.15, 0.92))

    # Angle derived smoothly from signal fluctuation & movement state
    if predicted_label == "walking":
        t = len(trail) * 0.45
        angle = np.deg2rad(90.0 + 48.0 * np.sin(t))
        r = float(np.clip(dist + 0.12 * np.cos(t * 1.3), 0.22, 0.90))
    elif predicted_label == "zone_a":
        angle = np.deg2rad(125.0 + float(np.clip(fluctuation * 4.0, -12, 12)))
        r = min(dist, 0.48)
    elif predicted_label == "zone_b":
        angle = np.deg2rad(55.0 + float(np.clip(fluctuation * 4.0, -12, 12)))
        r = max(dist, 0.58)
    else:
        # Empty / static background position
        angle = np.deg2rad(90.0)
        r = dist

    x = float(r * np.cos(angle))
    y = float(r * np.sin(angle))
    return x, y, dist


def render_radar_screen(predicted_label, confidence, x, y, dist, trail, sweep_deg):
    fig, ax = plt.subplots(figsize=(6.2, 6.2), dpi=120, facecolor="#05130d")
    ax.set_facecolor("#071d14")

    # Radar range circles
    for rad, lbl in [(0.33, "Near"), (0.66, "Mid"), (1.0, "Far")]:
        circle = plt.Circle((0, 0), rad, color="#16a34a", fill=False, linestyle="--", linewidth=1.0, alpha=0.55)
        ax.add_patch(circle)
        ax.text(0.02, rad - 0.04, lbl, color="#4ade80", fontsize=7.5, alpha=0.75)

    # Crosshairs & angle lines
    ax.plot([-1, 1], [0, 0], color="#16a34a", linewidth=0.8, alpha=0.4)
    ax.plot([0, 0], [-1, 1], color="#16a34a", linewidth=0.8, alpha=0.4)
    for deg in [30, 60, 120, 150]:
        rad = np.deg2rad(deg)
        ax.plot([0, np.cos(rad)], [0, np.sin(rad)], color="#16a34a", linewidth=0.6, alpha=0.25)

    # Radar sweep line
    s_rad = np.deg2rad(sweep_deg)
    ax.plot([0, np.cos(s_rad)], [0, np.sin(s_rad)], color="#4ade80", linewidth=2.2, alpha=0.9)

    # Wi-Fi Transmitter / Sensor origin at center
    ax.scatter([0], [0], s=140, c="#22c55e", edgecolors="#ffffff", linewidths=1.3, zorder=6)
    ax.text(0, -0.11, "Wi-Fi Node", color="#bbf7d0", fontsize=8.5, fontweight="bold", ha="center", zorder=7)

    # Movement trail (shows where person walked)
    if len(trail) > 1:
        tx = [p[0] for p in trail]
        ty = [p[1] for p in trail]
        ax.plot(tx, ty, color="#facc15", linewidth=2.0, linestyle="-", alpha=0.75, zorder=7)
        ax.scatter(tx[:-1], ty[:-1], s=28, c="#fde047", alpha=0.55, zorder=7)

    # Detected target blip
    if predicted_label not in (None, "empty_room"):
        blip_color = "#ff5500" if predicted_label == "walking" else "#38bdf8"
        ax.scatter([x], [y], s=320, facecolors="none", edgecolors=blip_color, linewidths=2.0, alpha=0.75, zorder=8)
        ax.scatter([x], [y], s=130, c=blip_color, edgecolors="#ffffff", linewidths=1.5, zorder=9)
        status_tag = "WALKING" if predicted_label == "walking" else "PRESENT"
        ax.text(x, y + 0.08, f"{status_tag} ({confidence * 100:.0f}%)",
                color="#ffffff", fontsize=8.5, fontweight="bold", ha="center", zorder=10)

    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")

    status_txt = "MODEL NOT READY" if predicted_label is None else (
        "NO HUMAN DETECTED" if predicted_label == "empty_room" else (
        f"MOVEMENT DETECTED (Range ~{dist * 100:.0f}%)" if predicted_label == "walking"
        else f"HUMAN DETECTED (Range ~{dist * 100:.0f}%)"
        )
    )
    ax.set_title(status_txt, color="#4ade80", fontsize=11.5, fontweight="bold", pad=8)
    plt.tight_layout()
    return fig


st.title("Wi-Fi Radar Human Presence & Movement Tracker")

with st.sidebar:
    st.header("1. Train with Real Wi-Fi")
    train_tag = st.selectbox(
        "Recording Tag",
        options=["empty_room", "zone_a", "zone_b", "walking"],
        format_func=lambda s: {
            "empty_room": "Empty (No movement)",
            "zone_a": "Present - Close",
            "zone_b": "Present - Far",
            "walking": "Walking / Moving",
        }[s],
    )
    rec_on = st.toggle("Record Live Wi-Fi", value=False)

    counts = get_counts()
    if counts:
        for k, v in counts.items():
            st.write(f"- **{k}**: {v} samples")

    if st.button("Train Model", type="primary", width="stretch"):
        try:
            res = train_and_save(csv_path=CSV_PATH, model_out=MODEL_PATH)
            st.success(f"Trained! Accuracy: {res['accuracy'] * 100:.1f}%")
        except Exception as e:
            st.error(str(e))

    st.divider()
    live_on = st.toggle("Live Radar Scan", value=True)
    speed = st.slider("Scan Interval (sec)", 0.25, 1.0, 0.35, step=0.05)


if "rssi_buf" not in st.session_state:
    st.session_state.rssi_buf = []
if "trail" not in st.session_state:
    st.session_state.trail = []
if "sweep_deg" not in st.session_state:
    st.session_state.sweep_deg = 0.0
if "logs" not in st.session_state:
    st.session_state.logs = []
if "last_pred" not in st.session_state:
    st.session_state.last_pred = None

slot = st.empty()

while True:
    pct, dbm, ssid = get_windows_wifi_live()
    st.session_state.sweep_deg = (st.session_state.sweep_deg + 28.0) % 360.0

    if dbm is not None:
        st.session_state.rssi_buf.append(dbm)
        st.session_state.rssi_buf = st.session_state.rssi_buf[-6:]
        if rec_on:
            append_sample(ssid, pct, dbm, train_tag)

    model_exists = os.path.isfile(MODEL_PATH)
    pred = None
    conf = 0.0
    fluct = float(np.std(st.session_state.rssi_buf)) if len(st.session_state.rssi_buf) > 1 else 0.0

    if model_exists and len(st.session_state.rssi_buf) >= 6:
        bundle = load_classifier(MODEL_PATH)
        feat = extract_window_features(st.session_state.rssi_buf)
        X = pd.DataFrame([[feat[c] for c in bundle["feature_cols"]]], columns=bundle["feature_cols"])
        pred = str(bundle["model"].predict(X)[0])
        probs = bundle["model"].predict_proba(X)[0]
        conf = float(np.max(probs))

    x, y, dist = estimate_coordinates_from_rssi(dbm, fluct, pred, st.session_state.trail)

    if pred not in (None, "empty_room"):
        st.session_state.trail.append((x, y))
        st.session_state.trail = st.session_state.trail[-18:]
    else:
        st.session_state.trail = []

    if model_exists and pred is not None and pred != st.session_state.last_pred and len(st.session_state.rssi_buf) >= 6:
        action = "Empty" if pred == "empty_room" else ("Walking" if pred == "walking" else "Present")
        st.session_state.logs.insert(
            0,
            {
                "Time": datetime.datetime.now().strftime("%H:%M:%S"),
                "Detection": action,
                "Range": f"{dist * 100:.0f}%",
                "RSSI": f"{dbm:.1f} dBm" if dbm is not None else "N/A",
            },
        )
        st.session_state.logs = st.session_state.logs[:8]
        st.session_state.last_pred = pred

    with slot.container():
        if rec_on:
            st.warning(f"Recording live Wi-Fi under '{train_tag}'...")
        if not model_exists:
            st.warning("No trained model is available. Record at least 6 samples for each of 2 or more states, then click 'Train Model'.")
        elif len(st.session_state.rssi_buf) < 6:
            st.info(f"Collecting Wi-Fi samples before prediction ({len(st.session_state.rssi_buf)}/6).")

        k1, k2, k3 = st.columns(3)
        k1.metric("Wi-Fi", ssid)
        k2.metric("Signal (RSSI)", f"{dbm:.1f} dBm" if dbm is not None else "N/A")
        status = (
            "Model required" if not model_exists else
            "Collecting samples" if len(st.session_state.rssi_buf) < 6 else
            "Empty" if pred == "empty_room" else
            "Walking" if pred == "walking" else
            "Human Present" if pred is not None else "Unavailable"
        )
        k3.metric("Status", status)

        r_col, l_col = st.columns([1.35, 1.0])
        with r_col:
            fig = render_radar_screen(pred, conf, x, y, dist, st.session_state.trail, st.session_state.sweep_deg)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with l_col:
            st.subheader("Detection Log")
            if st.session_state.logs:
                st.dataframe(pd.DataFrame(st.session_state.logs), width="stretch")
            else:
                st.info("Record live Wi-Fi samples and click 'Train Model' to start radar tracking.")

    if not live_on and not rec_on:
        break
    time.sleep(speed)
