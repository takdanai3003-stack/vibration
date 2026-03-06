# ==============================
# Vibration Measurement System
# ESP32 + ADXL345
# FFT + Velocity RMS (ISO 10816)
# ==============================

import serial
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.integrate import cumulative_trapezoid

# ==============================
# 1) USER SETTINGS
# ==============================

PORT = 'COM3'          # เปลี่ยนให้ตรงกับเครื่อง
BAUDRATE = 115200
FS = 1000              # Sampling frequency (Hz)
DURATION = 5           # ระยะเวลาวัด (วินาที)
N = FS * DURATION      # จำนวนข้อมูลทั้งหมด

# ==============================
# 2) READ DATA FROM ESP32
# ==============================

ser = serial.Serial(PORT, BAUDRATE, timeout=1)

ax, ay, az = [], [], []

print("Collecting vibration data...")

while len(ax) < N:
    line = ser.readline().decode(errors='ignore').strip()
    if line:
        try:
            x, y, z = map(float, line.split(','))
            ax.append(x)
            ay.append(y)
            az.append(z)
        except ValueError:
            pass  # ข้ามบรรทัดที่อ่านผิดพลาด

ser.close()
print("Data collection completed")

# แปลงเป็น numpy array
ax = np.array(ax)
ay = np.array(ay)
az = np.array(az)

# ==============================
# 3) FFT FUNCTION
# ==============================

def compute_fft(signal, fs):
    signal = signal - np.mean(signal)     # remove DC
    yf = np.abs(fft(signal)) / len(signal)
    xf = fftfreq(len(signal), 1/fs)
    return xf[:len(xf)//2], yf[:len(yf)//2]

fx, Ax = compute_fft(ax, FS)
fy, Ay = compute_fft(ay, FS)
fz, Az = compute_fft(az, FS)

# ==============================
# 4) PLOT FFT
# ==============================

plt.figure(figsize=(10, 6))
plt.plot(fx, Ax, label='X-axis')
plt.plot(fy, Ay, label='Y-axis')
plt.plot(fz, Az, label='Z-axis')

plt.xlim(0, 200)
plt.xlabel('Frequency (Hz)')
plt.ylabel('Amplitude')
plt.title('FFT Spectrum of Vibration Signal')
plt.legend()
plt.grid(True)
plt.show()

# ==============================
# 5) ACCELERATION → VELOCITY
# ==============================

def acceleration_to_velocity(acc, fs):
    acc = acc - np.mean(acc)  # remove DC
    velocity = cumulative_trapezoid(acc, dx=1/fs, initial=0)
    return velocity

vx = acceleration_to_velocity(ax, FS)
vy = acceleration_to_velocity(ay, FS)
vz = acceleration_to_velocity(az, FS)

# ==============================
# 6) RMS CALCULATION
# ==============================

def rms(signal):
    return np.sqrt(np.mean(signal**2))

vx_rms = rms(vx) * 1000   # mm/s
vy_rms = rms(vy) * 1000
vz_rms = rms(vz) * 1000

print(f"Velocity RMS X-axis: {vx_rms:.3f} mm/s")
print(f"Velocity RMS Y-axis: {vy_rms:.3f} mm/s")
print(f"Velocity RMS Z-axis: {vz_rms:.3f} mm/s")

# ==============================
# 7) ISO 10816 EVALUATION
# ==============================

velocity_iso = vy_rms   # ใช้แกน Radial (Y-axis)

if velocity_iso < 0.71:
    condition = "GOOD"
elif velocity_iso < 1.8:
    condition = "ACCEPTABLE"
elif velocity_iso < 4.5:
    condition = "UNSATISFACTORY"
else:
    condition = "UNACCEPTABLE"

print(f"\nISO 10816 Evaluation:")
print(f"Selected Velocity RMS: {velocity_iso:.3f} mm/s")
print(f"Condition: {condition}")
