import streamlit as st
import cv2
from ultralytics import YOLO
import pandas as pd
import plotly.express as px
import time

# -------------------------------
# CONFIGURATION
# -------------------------------
st.set_page_config(page_title="AI Traffic Management", layout="wide")

# Load YOLO model
model = YOLO("yolov8n.pt")  # lightweight pre-trained model

# Video inputs (✅ 4 separate feeds now)
cap_n = cv2.VideoCapture("NORTHNEW.mp4")
cap_s = cv2.VideoCapture("SOUTHNEW.mp4")
cap_e = cv2.VideoCapture("EASTNEW.mp4")
cap_w = cv2.VideoCapture("WESTNEW.mp4")

# -------------------------------
# SIDEBAR CONTROLS
# -------------------------------
st.sidebar.title("⚙️ Controls")
run_button = st.sidebar.button("▶️ Start Simulation")
stop_button = st.sidebar.button("⏹ Stop")

force_lane = st.sidebar.selectbox(
    "Force Signal",
    ["None", "North", "South", "East", "West", "All Red"]
)

# -------------------------------
# MAIN DASHBOARD
# -------------------------------
st.title("🚦 AI-Based Traffic Management Dashboard")
st.markdown("### Real-time Vehicle Detection & Smart Signal Allocation")

# ✅ Current signal status at top
signal_status_placeholder = st.empty()

# Counters + Lights row
lane_cols = st.columns(4)
lane_placeholders = [col.empty() for col in lane_cols]

# ✅ 4 video placeholders
col1, col2 = st.columns(2)
col3, col4 = st.columns(2)

video_n_placeholder = col1.empty()
video_s_placeholder = col2.empty()
video_e_placeholder = col3.empty()
video_w_placeholder = col4.empty()

# Chart at bottom
chart_placeholder = st.empty()

# -------------------------------
# FUNCTIONS
# -------------------------------
def get_green_time(vehicle_count):
    return min(10 + vehicle_count * 2, 60)

def draw_counters_and_lights(lane_counts, current_lane):
    """Draw vehicle counters and traffic light status together in fixed placeholders."""
    for i, lane in enumerate(["North", "South", "East", "West"]):
        if current_lane == "All Red":
            light = "🔴"
        elif lane == current_lane:
            light = "🟢"
        else:
            light = "🔴"
        lane_placeholders[i].metric(f"{lane} {light}", lane_counts[lane])

def count_vehicles(frame, lane_name):
    """Detect vehicles in a single lane feed."""
    results = model(frame)
    count = 0
    for r in results[0].boxes:
        label = model.names[int(r.cls[0])]
        if label in ["car", "bus", "truck", "motorbike"]:
            x1, y1, x2, y2 = map(int, r.xyxy[0])
            count += 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, lane_name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame, count

# -------------------------------
# SIMULATION
# -------------------------------
if run_button:
    t = 0
    last_force = None

    # reset traffic history when simulation starts
    traffic_data = {"Time": [], "North": [], "South": [], "East": [], "West": []}

    while cap_n.isOpened() and cap_s.isOpened() and cap_e.isOpened() and cap_w.isOpened():
        ret_n, frame_n = cap_n.read()
        ret_s, frame_s = cap_s.read()
        ret_e, frame_e = cap_e.read()
        ret_w, frame_w = cap_w.read()

        if not ret_n or not ret_s or not ret_e or not ret_w:
            break

        # --- Detect vehicles per feed ---
        annotated_n, count_north = count_vehicles(frame_n, "North")
        annotated_s, count_south = count_vehicles(frame_s, "South")
        annotated_e, count_east = count_vehicles(frame_e, "East")
        annotated_w, count_west = count_vehicles(frame_w, "West")

        lane_counts = {
            "North": count_north,
            "South": count_south,
            "East": count_east,
            "West": count_west
        }

        # --- Determine active green lane ---
        if force_lane != "None" and force_lane != last_force:
            # reset simulation on force change
            t = 0
            traffic_data = {"Time": [], "North": [], "South": [], "East": [], "West": []}
            last_force = force_lane

        if force_lane == "All Red":
            current_lane = "All Red"
        elif force_lane != "None":
            current_lane = force_lane
        else:
            # choose lane with max vehicles
            current_lane = max(lane_counts, key=lane_counts.get)

        green_time = get_green_time(sum(lane_counts.values()))

        # --- Show current signal status at top ---
        if current_lane == "All Red":
            signal_status_placeholder.markdown("## 🚦 Current Signal: **All Red 🔴**")
        else:
            signal_status_placeholder.markdown(f"## 🚦 Current Signal: **{current_lane} 🟢**")

        # --- Show counters + lights ---
        draw_counters_and_lights(lane_counts, current_lane)

        # --- Show video feeds ---
        video_n_placeholder.image(annotated_n, channels="BGR", use_column_width=True, caption="North Feed")
        video_s_placeholder.image(annotated_s, channels="BGR", use_column_width=True, caption="South Feed")
        video_e_placeholder.image(annotated_e, channels="BGR", use_column_width=True, caption="East Feed")
        video_w_placeholder.image(annotated_w, channels="BGR", use_column_width=True, caption="West Feed")

        # --- Update chart ---
        traffic_data["Time"].append(t)
        for lane in ["North", "South", "East", "West"]:
            if current_lane == lane:
                traffic_data[lane].append(lane_counts[lane])
            else:
                traffic_data[lane].append(0)

        df = pd.DataFrame(traffic_data)
        fig = px.line(df, x="Time", y=["North", "South", "East", "West"],
                      title="Vehicle Count per Lane Over Time")
        chart_placeholder.plotly_chart(fig, use_container_width=True)

        # --- Time simulation (✅ real-time 1s step) ---
        time.sleep(.1)
        t += 3   # increment by 1 second each loop

        if stop_button:
            break

    cap_n.release()
    cap_s.release()
    cap_e.release()
    cap_w.release()
