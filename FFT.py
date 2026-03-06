import serial
import serial.tools.list_ports
import json
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
from collections import deque

# =====================================================
# Auto Detect ESP32 COM Port
# =====================================================
def auto_detect_port():
    for p in serial.tools.list_ports.comports():
        desc = p.description.lower()
        hwid = p.hwid.lower()
        if ('cp210' in desc or 'ch340' in desc or 'usb serial' in desc
            or '10c4' in hwid or '1a86' in hwid or '0403' in hwid):
            return p.device
    return None

# =====================================================
# ISO 10816 – Class I Threshold
# =====================================================
ISO10816 = {
    "GOOD": (0.0, 0.71),
    "SATISFACTORY": (0.71, 1.8),
    "UNSATISFACTORY": (1.8, 4.5),
    "UNACCEPTABLE": (4.5, 999)
}

def iso10816_status(v):
    for k, (lo, hi) in ISO10816.items():
        if lo <= v < hi:
            return k
    return "UNKNOWN"

def iso_color(status):
    return {
        "GOOD": "#00ff00",
        "SATISFACTORY": "#ffff00",
        "UNSATISFACTORY": "#ffa500",
        "UNACCEPTABLE": "#ff0000"
    }.get(status, "#ffffff")

# =====================================================
# Serial Config
# =====================================================
BAUD = 115200
PORT = auto_detect_port()
if PORT is None:
    raise RuntimeError("❌ ESP32 not found. Check port connection.")
ser = serial.Serial(PORT, BAUD, timeout=0.05)

# =====================================================
# Sampling Config
# =====================================================
Fs = 1000
N = 1024
RPM_SMOOTH = 5

# =====================================================
# Qt App
# =====================================================
app = QtWidgets.QApplication([])
win = pg.GraphicsLayoutWidget(
    title="Vibration Monitoring (ISO 10816 Class I) - FFT Amplitude"
)
win.resize(1400, 950)
win.show()

# =====================================================
# Buffers
# =====================================================
data_buffer = {'x': [], 'y': [], 'z': []}
rpm_data = deque(maxlen=N)
rpm_smooth_buffer = deque(maxlen=RPM_SMOOTH)

fft_cache = {'x': None, 'y': None, 'z': None}
freq_cache = None

# =====================================================
# Info Label
# =====================================================
info_label = pg.LabelItem(justify='left')
win.addItem(info_label, row=0, col=0, colspan=2)

# =====================================================
# Plots
# =====================================================
axes = ['x', 'y', 'z']
plots = []
curves_time = []
curves_fft = []
harmonic_lines = []

for i, axis in enumerate(axes):
    # Time domain
    p_time = win.addPlot(row=i+1, col=0, title=f"{axis.upper()}-axis Time Domain")
    p_time.showGrid(x=True, y=True, alpha=0.3)
    curve_t = p_time.plot(pen=pg.mkPen('c', width=2))

    # FFT
    p_fft = win.addPlot(
        row=i+1, col=1,
        title=f"{axis.upper()}-axis FFT Amplitude (mm/s)"
    )
    p_fft.showGrid(x=True, y=True, alpha=0.3)
    curve_f = p_fft.plot(pen=pg.mkPen('y', width=2))

    # Crosshair
    vline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('w'))
    text = pg.TextItem(color='w', anchor=(0, 1))
    p_fft.addItem(vline)
    p_fft.addItem(text)

    # Harmonics (1X–3X)
    h_lines = []
    for _ in range(3):
        line = pg.InfiniteLine(angle=90, pen=pg.mkPen('r', style=QtCore.Qt.DashLine))
        p_fft.addItem(line)
        h_lines.append(line)

    plots.append((p_fft, vline, text))
    harmonic_lines.append(h_lines)
    curves_time.append(curve_t)
    curves_fft.append(curve_f)

# =====================================================
# RPM Plot
# =====================================================
p_rpm = win.addPlot(row=4, col=0, colspan=2, title="Motor Speed (RPM)")
p_rpm.showGrid(x=True, y=True, alpha=0.3)
curve_rpm = p_rpm.plot(pen=pg.mkPen('m', width=3))

# =====================================================
# Update Function
# =====================================================
def update():
    global freq_cache
    try:
        line = ser.readline().decode().strip()
        if not line:
            return

        data = json.loads(line)
        x, y, z = data.get('x', 0), data.get('y', 0), data.get('z', 0)
        rpm = data.get('rpm', 0)

        # RPM smoothing
        rpm_smooth_buffer.append(rpm)
        rpm_avg = sum(rpm_smooth_buffer) / len(rpm_smooth_buffer)
        rpm_data.append(rpm_avg)
        curve_rpm.setData(list(rpm_data))

        # Buffer vibration
        for k, v in zip(['x', 'y', 'z'], [x, y, z]):
            data_buffer[k].append(v)
            if len(data_buffer[k]) > N:
                data_buffer[k] = data_buffer[k][-N:]

        freq = np.fft.rfftfreq(N, d=1/Fs)
        freq_cache = freq

        rms_values = []
        info_text = f"<span style='font-size:16pt; color:yellow'>RPM: {rpm_avg:.1f}</span><br>"

        for i, k in enumerate(['x', 'y', 'z']):
            buf = np.array(data_buffer[k])
            if len(buf) < N:
                continue

            curves_time[i].setData(buf)

            # RMS
            rms = np.sqrt(np.mean(buf**2))
            rms_values.append(rms)

            # FFT
            fft_val = np.abs(np.fft.rfft(buf - np.mean(buf)))
            curves_fft[i].setData(freq, fft_val)
            fft_cache[k] = fft_val

            # === Auto scale FFT Y-axis ===
            max_amp = np.max(fft_val)
            if max_amp > 0:
                plots[i][0].setYRange(0, max_amp * 1.2)

            # Peak
            pk = np.argmax(fft_val)
            info_text += (
                f"{k.upper()} → RMS: {rms:.3f} mm/s | "
                f"Peak: {freq[pk]:.2f} Hz ({fft_val[pk]:.3f})<br>"
            )

            # Harmonics
            base_f = rpm_avg / 60.0
            for h, line in enumerate(harmonic_lines[i], start=1):
                line.setPos(base_f * h)

        # ISO 10816
        if rms_values:
            overall = max(rms_values)
            status = iso10816_status(overall)
            color = iso_color(status)
            info_text += (
                f"<br><span style='font-size:20pt; color:{color};'>"
                f"ISO 10816 Class I → {status} "
                f"(Overall RMS = {overall:.3f} mm/s)"
                f"</span>"
            )

        info_label.setText(info_text)

    except Exception:
        pass

# =====================================================
# Mouse FFT Readout
# =====================================================
def mouse_moved(evt):
    pos = evt[0]
    if freq_cache is None:
        return

    for i, k in enumerate(['x', 'y', 'z']):
        p_fft, vline, text = plots[i]
        if p_fft.sceneBoundingRect().contains(pos):
            mouse_point = p_fft.vb.mapSceneToView(pos)
            fx = mouse_point.x()
            fft_val = fft_cache[k]
            if fft_val is None:
                return
            idx = np.abs(freq_cache - fx).argmin()
            vline.setPos(freq_cache[idx])
            text.setText(f"{freq_cache[idx]:.2f} Hz\nAmp: {fft_val[idx]:.3f}")
            text.setPos(freq_cache[idx], fft_val[idx])

proxy = pg.SignalProxy(
    win.scene().sigMouseMoved,
    rateLimit=60,
    slot=mouse_moved
)

# =====================================================
# Timer
# =====================================================
timer = QtCore.QTimer()
timer.timeout.connect(update)
timer.start(30)

# =====================================================
# Run
# =====================================================
if __name__ == '__main__':
    QtWidgets.QApplication.instance().exec_()