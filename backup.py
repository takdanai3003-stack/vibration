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

# สีของกราฟ
COLOR_X = "#007acc"  # ฟ้า
COLOR_Y = "#009933"  # เขียว
COLOR_Z = "#ff6600"  # ส้ม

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

FAULT_STYLE_NORMAL = "color: green; font-weight: bold;"
FAULT_STYLE_WARN = "color: #ff9900; font-weight: bold;"
FAULT_STYLE_CRITICAL = "color: red; font-weight: bold;"

# พารามิเตอร์ระบบ
FS = 800
BAUD_RATE = 921600
TIME_BUF_SEC = 2.0
ANALYSIS_SEC = 5.0  # ลดเวลาวิเคราะห์ลงเหลือ 5 วิ เพื่อให้ตรวจจับได้เร็วขึ้น
UPDATE_INTERVAL = 5.0

# ISO 10816 LIMITS (mm/s RMS)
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

def apply_notch(data, freq_to_remove, fs, quality_factor=30.0):
    b, a = iirnotch(freq_to_remove, quality_factor, fs)
    y = lfilter(b, a, data)
    return y


def highpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    y = lfilter(b, a, data)
    return y


def vel_rms_iso(acc_g):
    if len(acc_g) < FS: return 0.0
    acc_centered = acc_g - np.mean(acc_g)
    # acc_notched = apply_notch(acc_centered, 100.0, FS) # เปิดใช้ถ้าวัดความถี่ต่ำกว่า 100Hz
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
    return "Zone D (Unacceptable)" , "#ffcccc"


# ======================================================
# 3. ADVANCED FAULT DIAGNOSIS LOGIC
# ======================================================
def get_order_amp(freq, amp, rpm, order, tol=0.1):
    """ หาขนาด Amplitude ที่ Order นั้นๆ (เช่น 1X, 2X) """
    f_target = (rpm / 60.0) * order
    # หาช่วงความถี่ +/- tolerance (เช่น 10%)
    mask = (freq >= f_target * (1 - tol)) & (freq <= f_target * (1 + tol))
    if np.any(mask):
        return np.max(amp[mask])
    return 0.0


def analyze_faults(freq, amp, crest_val, axis, rpm):
    """
    วิเคราะห์ความผิดปกติ 14 กรณี ตาม Spectrum Signature
    """
    faults = []

    # 1. เตรียมค่า Amplitude ที่ Order ต่างๆ
    # 1X = Fundamental (Running Speed)
    a_1x = get_order_amp(freq, amp, rpm, 1.0)
    a_2x = get_order_amp(freq, amp, rpm, 2.0)
    a_3x = get_order_amp(freq, amp, rpm, 3.0)
    a_4x = get_order_amp(freq, amp, rpm, 4.0)
    a_0_5x = get_order_amp(freq, amp, rpm, 0.5)  # Sub-harmonic

    # Noise Floor (ค่าเฉลี่ย)
    noise_floor = np.mean(amp) + 1e-6

    # กำหนด Threshold เบื้องต้น (เทียบเท่า g)
    # *หมายเหตุ: ในการใช้งานจริง ควรเทียบสัดส่วนระหว่างแกนด้วย แต่นี่คือ Logic พื้นฐาน*
    THRESHOLD_LOW = 0.05  # g
    THRESHOLD_MED = 0.15  # g
    THRESHOLD_HIGH = 0.30  # g

    # --- RULES ENGINE ---

    # 1. Unbalance (การไม่สมดุล)
    # ลักษณะ: 1X สูงโดดเด่น ในแนว Radial (X, Y)
    if axis in ["X", "Y"] and a_1x > THRESHOLD_MED and a_1x > 3 * a_2x:
        faults.append("Static/Couple Unbalance (มวลไม่สมดุล)")

    # 2. Bent Shaft (เพลาคด)
    # ลักษณะ: 1X สูง ในแนว Axial (Z) และ Radial (X,Y) มักจะมีเฟสต่างกัน (เช็คเฟสไม่ได้ในที่นี้)
    if axis == "Z" and a_1x > THRESHOLD_MED:
        faults.append("Bent Shaft (เพลาคด)")

    # 3. Angular Misalignment (การเยื้องศูนย์เชิงมุม)
    # ลักษณะ: 1X สูง และ 2X สูง (บางครั้ง 3X) ในแนว Axial (Z)
    if axis == "Z" and a_1x > THRESHOLD_LOW and a_2x > (0.5 * a_1x):
        faults.append("Angular Misalignment (เยื้องศูนย์เชิงมุม)")

    # 4. Parallel Misalignment (การเยื้องศูนย์ในแนวระดับ/ขนาน)
    # ลักษณะ: 2X สูง ในแนว Radial (X, Y) บางทีสูงกว่า 1X
    if axis in ["X", "Y"] and a_2x > THRESHOLD_LOW and a_2x > (0.5 * a_1x):
        faults.append("Parallel Misalignment (เยื้องศูนย์แนวระดับ)")

    # 5. Combined Misalignment (เยื้องศูนย์ทั้งสองแนว)
    # ตรวจสอบโดยรวม (Logic นี้จะแสดงถ้าเข้าข่ายทั้งคู่)
    if axis in ["X", "Y", "Z"] and a_1x > THRESHOLD_LOW and a_2x > THRESHOLD_LOW:
        # ข้อความนี้อาจซ้อนทับ แต่บ่งบอกสภาพรวม
        pass

        # 6. Bearing Misalignment / Cocked Bearing (การเยื้องศูนย์ของแบริ่ง)
    # ลักษณะ: 1X, 2X สูงในแนว Axial + อาจมี 1X, 2X, 3X
    if axis == "Z" and a_2x > THRESHOLD_LOW and a_1x > THRESHOLD_LOW:
        faults.append("Cocked Bearing (แบริ่งเอียง/เยื้องศูนย์)")

    # 7. Impeller/Vane Misalignment (เยื้องศูนย์ใบพัด/Vane Pass)
    # ลักษณะ: ความถี่ VPF (Vane Pass Frequency = จำนวนใบ * RPM)
    # สมมติไม่รู้จำนวนใบ แต่มักเกิดที่ความถี่สูงและไม่ใช่ Harmonics ปกติ
    # (ในที่นี้ข้ามการตรวจ VPF เฉพาะเจาะจง แต่ใช้เกณฑ์ Unbalance แทนได้)

    # 8. Gear Misalignment (เยื้องศูนย์ฟันเฟือง)
    # ลักษณะ: Gear Mesh Frequency (GMF) + Sidebands
    # ตรวจจับพลังงานความถี่สูง (> 10X RPM)
    high_freq_energy = np.mean(amp[freq > (rpm / 60) * 10])
    if high_freq_energy > noise_floor * 5:
        faults.append("Gear Mesh/Tooth Issue (ปัญหาฟันเฟือง)")

    # 9. Loose Foot / Soft Foot (ขาตั้งหลวม)
    # ลักษณะ: 1X สูงในแนว Radial, เฟสเปลี่ยน (ดูยากด้วยตาเปล่าใน FFT)
    # มักคล้าย Unbalance แต่ถ้า 2X เริ่มมาด้วย อาจเป็น Soft foot
    if axis in ["X", "Y"] and a_1x > THRESHOLD_HIGH and a_2x > THRESHOLD_LOW:
        faults.append("Loose Foot/Soft Foot (ขาตั้ง/จุดยึดหลวม)")

    # 10. Loose Bearing Cap/Housing (จุดจับยึดชุดแบริ่งหลวม - Type A/B)
    # ลักษณะ: Harmonics ต่ำๆ ชัดเจน (1X, 2X, 3X) พื้นยกสูง
    if a_1x > THRESHOLD_LOW and a_2x > THRESHOLD_LOW and a_3x > THRESHOLD_LOW:
        faults.append("Loose Bearing Housing (เสื้อแบริ่งหลวม)")

    # 11. Loose Bearing Fit on Shaft (ความหลวมระหว่างแบริ่งกับเพลา - Type C)
    # ลักษณะ: มี Harmonics จำนวนมาก (Comb effect) 1X, 2X ... 10X อาจมี .5X
    harmonics_count = 0
    for order in range(2, 9):
        if get_order_amp(freq, amp, rpm, float(order)) > noise_floor * 3:
            harmonics_count += 1
    if harmonics_count >= 4:
        faults.append("Mechanical Looseness (ความหลวม/บูชสึกหรอ)")

    # 12. Worn Bushing (ปลอกบูชหลวม/สึกหรอ)
    # คล้าย Looseness Type C + อาจมี Sub-harmonic
    if harmonics_count >= 3 and axis in ["X", "Y"]:
        faults.append("Worn Bushing (บูชสึกหรอ)")

    # 13. Rotor Rub (โรเตอร์เสียดสี)
    # ลักษณะ: เกิด Sub-harmonics (0.5X, 1.5X, 2.5X) และยอดคลื่น Time Domain หัวตัด
    if a_0_5x > noise_floor * 5 or get_order_amp(freq, amp, rpm, 1.5) > noise_floor * 5:
        faults.append("Rotor Rub (โรเตอร์เสียดสี)")

    # 14. Bearing Defects (ทั่วไป)
    # ลักษณะ: Crest Factor สูง + High Frequency Noise ("Haystack")
    if crest_val > 4.5:
        faults.append("Bearing Wear/Defect (แบริ่งเสียหาย)")

    return list(set(faults))  # ลบตัวซ้ำ


# ======================================================
# 4. GUI IMPLEMENTATION
# ======================================================
def get_serial_port():
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        if "USB" in p.description or "CP210" in p.description or "CH340" in p.description:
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

        form.addRow("RPM:", self.rpm)
        form.addRow("Power (kW):", self.kw)
        form.addRow("ISO Class:", self.iso)
        layout.addLayout(form)

        btn = QtWidgets.QPushButton("Start Analysis");
        btn.setStyleSheet("background-color: #007acc; color: white; padding: 5px;")
        btn.clicked.connect(self.accept)
        layout.addWidget(btn)

    def accept(self):
        motor.rpm = self.rpm.value()
        motor.kw = self.kw.value()
        motor.iso_class = self.iso.currentText()
        super().accept()


class Dashboard(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vibration Analyst AI (Left: Graphs | Right: Diagnosis)")
        self.resize(1800, 1000)

        if MotorDialog().exec_() != QtWidgets.QDialog.Accepted:
            sys.exit()

        self.ser = None
        port = get_serial_port()
        if port:
            try:
                self.ser = serial.Serial(port, BAUD_RATE, timeout=0.01)
                self.ser.reset_input_buffer()
            except:
                pass

        # Buffers
        self.view_buf = {axis: deque(maxlen=int(TIME_BUF_SEC * FS)) for axis in "XYZ"}
        self.calc_buf = {axis: deque(maxlen=int(ANALYSIS_SEC * FS)) for axis in "XYZ"}
        self.last_analysis_time = time.time()

        # UI Setup
        self.setup_ui()

        # Timer
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_loop)
        self.timer.start(30)

    def setup_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)

        # Main Layout: Horizontal Split (ซ้ายกราฟ ขวาผลลัพธ์)
        main_layout = QtWidgets.QHBoxLayout(central)

        # --- LEFT PANEL: GRAPHS (Scrollable) ---
        left_scroll = QtWidgets.QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_widget = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_widget)

        self.plots_t = {}
        self.plots_f = {}

        # สร้างกราฟ 3 แกน
        for axis, col in zip("XYZ", [COLOR_X, COLOR_Y, COLOR_Z]):
            # Container for Axis
            axis_group = QtWidgets.QGroupBox(f"{axis}-Axis Data")
            axis_group.setStyleSheet("font-weight: bold; font-size: 14px;")
            ag_layout = QtWidgets.QVBoxLayout(axis_group)

            # Time Domain
            pt = pg.PlotWidget(title=f"Time Waveform ({axis})")
            pt.setMouseEnabled(x=False, y=False)
            pt.setYRange(-2, 2)
            pt.showGrid(x=False, y=True)
            pt.setFixedHeight(180)
            self.plots_t[axis] = pt.plot(pen=pg.mkPen(col, width=1))
            ag_layout.addWidget(pt)

            # Freq Domain
            pf = pg.PlotWidget(title=f"FFT Spectrum ({axis})")
            pf.setLabel('bottom', 'Hz')
            pf.setXRange(0, 400)
            pf.showGrid(x=True, y=True)
            pf.setFixedHeight(180)
            self.plots_f[axis] = pf.plot(pen=pg.mkPen(col, width=1.5), fillLevel=0, brush=(col + "50"))
            ag_layout.addWidget(pf)

            left_layout.addWidget(axis_group)

        left_scroll.setWidget(left_widget)

        # --- RIGHT PANEL: DASHBOARD & DIAGNOSIS ---
        right_widget = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_widget)
        right_widget.setFixedWidth(450)  # Fix width for readability

        # 1. ISO Status Card
        self.iso_card = QtWidgets.QFrame()
        self.iso_card.setStyleSheet(CARD_STYLE)
        iso_lay = QtWidgets.QVBoxLayout(self.iso_card)
        iso_lay.addWidget(QtWidgets.QLabel("ISO 10816 Status"))
        self.iso_val_lbl = QtWidgets.QLabel("Initializing...")
        self.iso_val_lbl.setStyleSheet("font-size: 18px; font-weight: bold;")
        iso_lay.addWidget(self.iso_val_lbl)
        right_layout.addWidget(self.iso_card)

        # 2. Metrics Cards (X, Y, Z)
        self.metric_labels = {}
        for axis in "XYZ":
            card = QtWidgets.QFrame()
            card.setStyleSheet(CARD_STYLE)
            lay = QtWidgets.QVBoxLayout(card)
            lay.addWidget(QtWidgets.QLabel(f"{axis}-Axis Metrics"))
            lbl = QtWidgets.QLabel("-")
            lay.addWidget(lbl)
            self.metric_labels[axis] = lbl
            right_layout.addWidget(card)

        # 3. FAULT DIAGNOSIS (Moved here & Expanded)
        diag_group = QtWidgets.QGroupBox("AI Fault Diagnosis")
        diag_group.setStyleSheet("""
            QGroupBox { 
                font-weight: bold; 
                font-size: 16px; 
                border: 2px solid #007acc; 
                border-radius: 6px; 
                margin-top: 10px;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
        """)
        diag_lay = QtWidgets.QVBoxLayout(diag_group)

        self.diag_list = QtWidgets.QListWidget()
        self.diag_list.setStyleSheet("font-size: 13px; border: none; background: transparent;")
        diag_lay.addWidget(self.diag_list)
        right_layout.addWidget(diag_group)

        # Add Stretch to push everything up
        right_layout.addStretch()

        # Add Panels to Main Split
        main_layout.addWidget(left_scroll, 3)  # Ratio 3
        main_layout.addWidget(right_widget, 1)  # Ratio 1

    def update_loop(self):
        # 1. Read Data
        if self.ser and self.ser.in_waiting:
            try:
                while self.ser.in_waiting:
                    # อ่านข้อมูลจาก Serial 1 บรรทัด
                    line = self.ser.readline().decode('utf-8', errors='ignore').strip()

                    # ตรวจสอบว่าข้อมูลเริ่มต้นด้วย { และจบด้วย } (รูปแบบ JSON)
                    if line.startswith('{') and line.endswith('}'):
                        d = json.loads(line)

                        # --- ส่วน Debug ที่เพิ่มเข้าไป ---
                        # ดึงค่าออกมาเก็บในตัวแปรเพื่อความง่ายในการ Debug
                        val_x = d.get("ax", 0.0)
                        val_y = d.get("ay", 0.0)
                        val_z = d.get("az", 0.0)

                        # พิมพ์ค่าออกทาง Terminal (ใช้ \r เพื่อพิมพ์ทับบรรทัดเดิม ไม่ให้รก)
                        # :.3f คือแสดงทศนิยม 3 ตำแหน่ง
                        sys.stdout.write(f"\r[DEBUG] AX: {val_x:+.3f} | AY: {val_y:+.3f} | AZ: {val_z:+.3f} ")
                        sys.stdout.flush()
                        # ------------------------------

                        for a in "XYZ":
                            # ดึงค่าตามชื่อ Key (ax, ay, az) แล้วใส่ลงใน Buffer
                            val = d.get("a" + a.lower(), 0)
                            self.view_buf[a].append(val)
                            self.calc_buf[a].append(val)
            except Exception as e:
                # พิมพ์ข้อผิดพลาดถ้ามี (เช่น สายหลุด หรือ JSON ผิดรูปแบบ)
                print(f"\n[ERROR] Serial Read Error: {e}")

        # 2. Update Graphs (Fast)
        for a in "XYZ":
            if len(self.view_buf[a]) > 10:
                self.plots_t[a].setData(np.array(self.view_buf[a])[::2])

        # 3. Analysis (Slow)
        if time.time() - self.last_analysis_time > UPDATE_INTERVAL:
            self.run_analysis()
            self.last_analysis_time = time.time()

    def run_analysis(self):
        max_vel = 0
        all_faults = set()

        self.diag_list.clear()

        for axis in "XYZ":
            if len(self.calc_buf[axis]) < FS: continue
            sig = np.array(self.calc_buf[axis])

            # Calculate
            r = rms(sig)
            v = vel_rms_iso(sig)
            c = crest(sig)
            freq, amp = fft_calc(sig)

            max_vel = max(max_vel, v)

            # Update Graph
            self.plots_f[axis].setData(freq, amp)

            # Update Metrics Text
            self.metric_labels[axis].setText(
                f"RMS Acc: {r:.3f} g\n"
                f"Vel RMS: {v:.2f} mm/s\n"
                f"Crest: {c:.2f}"
            )

            # Diagnosis
            axis_faults = analyze_faults(freq, amp, c, axis, motor.rpm)
            for f in axis_faults:
                all_faults.add(f"[{axis}] {f}")

        # ISO Check
        status, color = iso_eval(max_vel)
        self.iso_val_lbl.setText(f"{status}\nMax: {max_vel:.2f} mm/s")
        self.iso_card.setStyleSheet(f"background-color: {color}; border-radius: 8px;")

        # Update Diagnosis List
        if not all_faults:
            item = QtWidgets.QListWidgetItem("System Healthy (ปกติ)")
            item.setForeground(QtGui.QColor("green"))
            self.diag_list.addItem(item)
        else:
            for f in sorted(list(all_faults)):
                item = QtWidgets.QListWidgetItem(f)
                if "Unbalance" in f or "Misalignment" in f:
                    item.setForeground(QtGui.QColor("#cc0000"))  # Red
                else:
                    item.setForeground(QtGui.QColor("#e65100"))  # Orange
                self.diag_list.addItem(item)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    win = Dashboard()
    win.show()
    sys.exit(app.exec_())