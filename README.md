Wi-Fi Radar — Human Presence & Movement Tracker

A real-time Machine Learning web application that detects human presence, proximity, and movement inside a room using only a laptop's built-in Wi-Fi adapter (RSSI signals) — without requiring any camera or external sensors.

Overview

Wi-Fi radio waves are absorbed, reflected, and scattered by the human body. By continuously reading the Received Signal Strength Indicator (RSSI) via Windows' netsh command and extracting statistical features over a sliding window, a custom Gaussian Naive Bayes model classifies the room state in real time and visualizes it on an interactive radar screen.

Detected States (Classes)

• Empty Room (empty_room) — Steady signal with minimal fluctuation.
• Present - Close (zone_a) — Slight shift in average RSSI with minor variance.
• Present - Far (zone_b) — Noticeable shift in average RSSI with moderate fluctuation.
• Walking (walking) — Rapid signal fluctuations with high standard deviation and peak-to-peak values.

Project Structure

• app.py — Streamlit web interface for live Wi-Fi signal capture, data recording, model training, live prediction, and radar visualization.
• train_model.py — Sliding window feature extraction (8 statistical features over 6 samples), custom NumPy Gaussian Naive Bayes classifier, and model serialization.
• requirements.txt — Required Python dependencies (numpy, pandas, matplotlib, streamlit).
• data/ — Automatically generated directory storing recorded samples (rssi_log.csv) and trained model parameters (rssi_model.json).

Tech Stack

• Language: Python
• Machine Learning: Custom Gaussian Naive Bayes (built from scratch using NumPy)
• Data Processing: Pandas
• UI & Visualization: Streamlit, Matplotlib
• System Interface: Windows netsh wlan show interfaces

How to Run (Windows Only)

1. Install dependencies:bash
pip install -r requirements.txt
Use code with caution.
2. Launch the Streamlit app:bash
streamlit run app.py
Use code with caution.
3. Record & Train:
	• Select a Recording Tag (empty_room, zone_a, zone_b, walking) from the sidebar and toggle Record Live Wi-Fi to collect samples for each state.
	• Click Train Model to train the classifier and start live radar detection.