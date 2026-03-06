import sys
import serial
import serial.tools.list_ports
import json
import time
import numpy as np
from collections import deque
from scipy.integrate import cumulative_trapezoid
from scipy.signal import butter, lfilter, detrend, iirnotch

from pyqtgraph.Qt import QtCore, QtWidgets, QtGui
import pyqtgraph as pg

# ======================================================
# 1. GLOBAL CONFIGURATION
# ======================================================
pg.setConfigOptions(background='w', foreground='k', antialias=True)

COLOR_X = "#007acc"
COLOR_Y = "#009933"
COLOR_Z = "#ff6600"

CARD_STYLE = """
QFrame {
    background-color: #f9f9f9;
    border-radius: 8px;
    border: 1px solid #dcdcdc;
}
QLabel {
    color: #333;
    font-family: Segoe UI, sans-serif;
}
"""

FS = 800
BAUD_RATE = 921600
TIME_BUF_SEC = 2.0
ANALYSIS_SEC = 5.0
UPDATE_INTERVAL = 5.0

ISO_LIMITS = {
    "I": [0.71, 1.80, 4.50],
    "II": [1.12, 2.80, 7.10],
    "III": [1.80, 4.50, 11.2]
}


class MotorConfig:
    rpm = 1410
    kw = 1.1
    mounting = "Rigid"
    iso_class = "I"


motor = MotorConfig()


# ======================================================
# 2. DSP & MATH FUNCTIONS
# ======================================================
def highpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    y = lfilter(b, a, data)
    return y


def vel_rms_iso(acc_g):
    if len(acc_g) < FS: return 0.0
    acc_centered = acc_g - np.mean(acc_g)
    acc_clean = highpass_filter(acc_centered, 10.0, FS, order=5)
    vel = cumulative_trapezoid(acc_clean, dx=1 / FS, initial=0)
    vel = detrend(vel, type='linear')
    vel_mm_s = vel * 9806.65
    return np.sqrt(np.mean(vel_mm_s ** 2))


def fft_calc(sig):
    sig = sig - np.mean(sig)
    win = np.hanning(len(sig))
    fft = np.fft.rfft(sig * win)
    freq = np.fft.rfftfreq(len(sig), 1 / FS)
    amp = np.abs(fft) / len(sig) * 2
    return freq, amp


def rms(sig):
    return np.sqrt(np.mean(sig ** 2))


def crest(sig):
    r = rms(sig)
    return np.max(np.abs(sig)) / r if r > 0 else 0


def iso_eval(v):
    A, B, C = ISO_LIMITS[motor.iso_class]
    if v < A: return "Zone A (Good)", "#ccffcc"
    if v < B: return "Zone B (Acceptable)", "#ffffcc"
    if v < C: return "Zone C (Unsatisfactory)", "#ffebcc"
    return "Zone D (Unacceptable)", "#ffcccc"


# ======================================================
# 3. ADVANCED FAULT DIAGNOSIS LOGIC
# ======================================================
def get_order_amp(freq, amp, rpm, order, tol=0.1):
    f_target = (rpm / 60.0) * order
    mask = (freq >= f_target * (1 - tol)) & (freq <= f_target * (1 + tol))
    if np.any(mask):
        return np.max(amp[mask])
    return 0.0


def analyze_faults(freq, amp, crest_val, axis, rpm):
    faults = []
    a_1x = get_order_amp(freq, amp, rpm, 1.0)
    a_2x = get_order_amp(freq, amp, rpm, 2.0)
    a_3x = get_order_amp(freq, amp, rpm, 3.0)
    a_0_5x = get_order_amp(freq, amp, rpm, 0.5)
    noise_floor = np.mean(amp) + 1e-6

    THRESHOLD_LOW = 0.05
    THRESHOLD_MED = 0.15
    THRESHOLD_HIGH = 0.30

    if axis in ["X", "Y"] and a_1x > THRESHOLD_MED and a_1x > 3 * a_2x:
        faults.append("Static/Couple Unbalance (มวลไม่สมดุล)")
    if axis == "Z" and a_1x > THRESHOLD_MED:
        faults.append("Bent Shaft (เพลาคด)")
    if axis == "Z" and a_1x > THRESHOLD_LOW and a_2x > (0.5 * a_1x):
        faults.append("Angular Misalignment (เยื้องศูนย์เชิงมุม)")
    if axis in ["X", "Y"] and a_2x > THRESHOLD_LOW and a_2x > (0.5 * a_1x):
        faults.append("Parallel Misalignment (เยื้องศูนย์แนวระดับ)")
    if axis == "Z" and a_2x > THRESHOLD_LOW and a_1x > THRESHOLD_LOW:
        faults.append("Cocked Bearing (แบริ่งเอียง/เยื้องศูนย์)")

    high_freq_energy = np.mean(amp[freq > (rpm / 60) * 10])
    if high_freq_energy > noise_floor * 5:
        faults.append("Gear Mesh/Tooth Issue (ปัญหาฟันเฟือง)")

    if axis in ["X", "Y"] and a_1x > THRESHOLD_HIGH and a_2x > THRESHOLD_LOW:
        faults.append("Loose Foot/Soft Foot (ขาตั้งหลวม)")

    harmonics_count = sum(1 for o in range(2, 9) if get_order_amp(freq, amp, rpm, float(o)) > noise_floor * 3)
    if harmonics_count >= 4:
        faults.append("Mechanical Looseness (ความหลวม/บูชสึกหรอ)")
    if a_0_5x > noise_floor * 5:
        faults.append("Rotor Rub (โรเตอร์เสียดสี)")
    if crest_val > 4.5:
        faults.append("Bearing Wear/Defect (แบริ่งเสียหาย)")

    return list(set(faults))


# ======================================================
# 4. GUI & STABLE SERIAL IMPLEMENTATION
# ======================================================
def get_serial_port():
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        if any(x in p.description for x in ["USB", "CP210", "CH340", "Serial"]):
            return p.device
    return None


class MotorDialog(QtWidgets.QDialog):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Motor Configuration")
        self.setFixedSize(300, 200)
        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.rpm = QtWidgets.QSpinBox();
        self.rpm.setRange(0, 10000);
        self.rpm.setValue(motor.rpm)
        self.kw = QtWidgets.QDoubleSpinBox();
        self.kw.setValue(motor.kw)
        self.iso = QtWidgets.QComboBox();
        self.iso.addItems(["I", "II", "III"]);
        self.iso.setCurrentText(motor.iso_class)
        form.addRow("RPM:", self.rpm);
        form.addRow("Power (kW):", self.kw);
        form.addRow("ISO Class:", self.iso)
        layout.addLayout(form)
        btn = QtWidgets.QPushButton("Start Analysis")
        btn.setStyleSheet("background-color: #007acc; color: white; padding: 5px;")
        btn.clicked.connect(self.accept)
        layout.addWidget(btn)

    def accept(self):
        motor.rpm, motor.kw, motor.iso_class = self.rpm.value(), self.kw.value(), self.iso.currentText()
        super().accept()


class Dashboard(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vibration Analyst AI (Left: Graphs | Right: Diagnosis)")
        self.resize(1800, 1000)

        if MotorDialog().exec_() != QtWidgets.QDialog.Accepted:
            sys.exit()

        # --- STABLE SERIAL INIT ---
        self.ser = None
        port = get_serial_port()
        if port:
            try:
                self.ser = serial.Serial(port, BAUD_RATE, timeout=0.05)
                time.sleep(1.5)  # Wait for MCU reboot
                self.ser.reset_input_buffer()
                self.ser.flush()
                print(f"Connected to {port}")
            except Exception as e:
                print(f"Serial Connection Error: {e}")

        self.view_buf = {axis: deque(maxlen=int(TIME_BUF_SEC * FS)) for axis in "XYZ"}
        self.calc_buf = {axis: deque(maxlen=int(ANALYSIS_SEC * FS)) for axis in "XYZ"}
        self.last_analysis_time = time.time()

        self.setup_ui()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_loop)
        self.timer.start(20)  # 50Hz Update

    def setup_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QHBoxLayout(central)

        # LEFT PANEL
        left_scroll = QtWidgets.QScrollArea();
        left_scroll.setWidgetResizable(True)
        left_widget = QtWidgets.QWidget();
        left_layout = QtWidgets.QVBoxLayout(left_widget)
        self.plots_t, self.plots_f = {}, {}

        for axis, col in zip("XYZ", [COLOR_X, COLOR_Y, COLOR_Z]):
            group = QtWidgets.QGroupBox(f"{axis}-Axis Data")
            group.setStyleSheet("font-weight: bold; font-size: 14px;")
            lay = QtWidgets.QVBoxLayout(group)

            pt = pg.PlotWidget(title=f"Time Waveform ({axis})")
            pt.setYRange(-2, 2);
            pt.setFixedHeight(180)
            self.plots_t[axis] = pt.plot(pen=pg.mkPen(col, width=1))
            lay.addWidget(pt)

            pf = pg.PlotWidget(title=f"FFT Spectrum ({axis})")
            pf.setXRange(0, 400);
            pf.setFixedHeight(180)
            self.plots_f[axis] = pf.plot(pen=pg.mkPen(col, width=1.5), fillLevel=0, brush=(col + "50"))
            lay.addWidget(pf)
            left_layout.addWidget(group)

        left_scroll.setWidget(left_widget)

        # RIGHT PANEL
        right_widget = QtWidgets.QWidget();
        right_layout = QtWidgets.QVBoxLayout(right_widget)
        right_widget.setFixedWidth(450)

        self.iso_card = QtWidgets.QFrame();
        self.iso_card.setStyleSheet(CARD_STYLE)
        iso_lay = QtWidgets.QVBoxLayout(self.iso_card)
        iso_lay.addWidget(QtWidgets.QLabel("ISO 10816 Status"))
        self.iso_val_lbl = QtWidgets.QLabel("Waiting for data...");
        self.iso_val_lbl.setStyleSheet("font-size: 18px; font-weight: bold;")
        iso_lay.addWidget(self.iso_val_lbl)
        right_layout.addWidget(self.iso_card)

        self.metric_labels = {}
        for axis in "XYZ":
            card = QtWidgets.QFrame();
            card.setStyleSheet(CARD_STYLE)
            lay = QtWidgets.QVBoxLayout(card);
            lay.addWidget(QtWidgets.QLabel(f"{axis}-Axis Metrics"))
            lbl = QtWidgets.QLabel("-");
            lay.addWidget(lbl)
            self.metric_labels[axis] = lbl
            right_layout.addWidget(card)

        diag_group = QtWidgets.QGroupBox("AI Fault Diagnosis")
        diag_group.setStyleSheet(
            "QGroupBox { font-weight: bold; font-size: 16px; border: 2px solid #007acc; margin-top: 10px;}")
        diag_lay = QtWidgets.QVBoxLayout(diag_group)
        self.diag_list = QtWidgets.QListWidget()
        diag_lay.addWidget(self.diag_list)
        right_layout.addWidget(diag_group)
        right_layout.addStretch()

        main_layout.addWidget(left_scroll, 3);
        main_layout.addWidget(right_widget, 1)

    def update_loop(self):
        # 1. Robust Serial Reading
        if self.ser and self.ser.is_open:
            try:
                for _ in range(40):  # Process batch of lines
                    if self.ser.in_waiting > 20:
                        line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                        if line.startswith('{') and line.endswith('}'):
                            d = json.loads(line)
                            for a in "XYZ":
                                k = "a" + a.lower()
                                if k in d:
                                    self.view_buf[a].append(d[k])
                                    self.calc_buf[a].append(d[k])
                    else:
                        break
            except Exception as e:
                print(f"Serial Error: {e}")

        # 2. Update Graphs
        for a in "XYZ":
            if len(self.view_buf[a]) > 10:
                self.plots_t[a].setData(np.array(self.view_buf[a])[::2])

        # 3. Scheduled Analysis
        if time.time() - self.last_analysis_time > UPDATE_INTERVAL:
            self.run_analysis()
            self.last_analysis_time = time.time()

    def run_analysis(self):
        max_vel = 0;
        all_faults = set();
        self.diag_list.clear()
        for axis in "XYZ":
            if len(self.calc_buf[axis]) < FS: continue
            sig = np.array(self.calc_buf[axis])
            r, v, c = rms(sig), vel_rms_iso(sig), crest(sig)
            freq, amp = fft_calc(sig)
            max_vel = max(max_vel, v)
            self.plots_f[axis].setData(freq, amp)
            self.metric_labels[axis].setText(f"RMS Acc: {r:.3f} g | Vel: {v:.2f} mm/s | Crest: {c:.2f}")
            for f in analyze_faults(freq, amp, c, axis, motor.rpm):
                all_faults.add(f"[{axis}] {f}")

        status, color = iso_eval(max_vel)
        self.iso_val_lbl.setText(f"{status}\nMax: {max_vel:.2f} mm/s")
        self.iso_card.setStyleSheet(f"background-color: {color}; border-radius: 8px; border: 1px solid #dcdcdc;")

        if not all_faults:
            item = QtWidgets.QListWidgetItem("System Healthy (ปกติ)")
            item.setForeground(QtGui.QColor("green"));
            self.diag_list.addItem(item)
        else:
            for f in sorted(list(all_faults)):
                item = QtWidgets.QListWidgetItem(f)
                item.setForeground(QtGui.QColor("#cc0000" if "Unbalance" in f or "Misalignment" in f else "#e65100"))
                self.diag_list.addItem(item)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    win = Dashboard();
    win.show();
    sys.exit(app.exec_()) ื   ื