import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

# ==============================
# Helper functions
# ==============================
def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut=0.75, highcut=3.0, fs=30, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    y = filtfilt(b, a, data)
    return y

def calculate_hrv(peaks, fps):
    if len(peaks) < 2:
        return None, None, None
    rr_intervals = np.diff(peaks) / fps * 1000  # ms
    sdnn = np.std(rr_intervals)
    rmssd = np.sqrt(np.mean(np.square(np.diff(rr_intervals))))
    pnn50 = np.sum(np.abs(np.diff(rr_intervals)) > 50) / len(rr_intervals) * 100
    return sdnn, rmssd, pnn50

def classify_stress(rmssd):
    if rmssd is None:
        return "Calculating..."
    if rmssd < 30:
        return "High Stress 😟"
    elif rmssd < 50:
        return "Moderate Stress 😐"
    else:
        return "Relaxed 😊"

# ==============================
# Camera and Face Detection
# ==============================
face_cascade = cv2.CascadeClassifier('haarcascades/haarcascade_frontalface_default.xml')
cam = cv2.VideoCapture(0)

data_buffer = []
buffer_size = 300  # ~10 sec at 30 FPS
fps = 30

# ROI lock variables
roi_locked = False
locked_coords = None  # left_x, right_x, roi_y, roi_w, roi_h

# Matplotlib setup for separate graph window
plt.ion()
fig, ax = plt.subplots(2,1, figsize=(8,6))
bpm_line, = ax[0].plot([], [], 'r-')
hrv_line, = ax[1].plot([], [], 'b-')
ax[0].set_title("Heart Rate (BPM)")
ax[1].set_title("Filtered Pulse Waveform")
ax[0].set_ylabel("BPM")
ax[1].set_ylabel("Amplitude")
ax[1].set_xlabel("Frames")
bpm_history = []

# Initialize variables
bpm = None
sdnn = None
rmssd = None
pnn50 = None
stress_state = "Calculating..."

print("Starting camera... Press 'S' to lock/unlock ROI below eyes. Stay still.")

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # =====================
    # ROI Detection / Lock
    # =====================
    if roi_locked and locked_coords is not None:
        left_eye_x, right_eye_x, roi_y, roi_w, roi_h = locked_coords
    else:
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) > 0:
            (x, y, w, h) = faces[0]
            
            # Move ROI to BELOW the eyes (cheek/upper face artery region)
            eye_y = int(y + h*0.35)          # eye region
            roi_y = int(y + h*0.55)          # ~20% below eyes (main correction)
            
            left_eye_x = int(x + w*0.25)
            right_eye_x = int(x + w*0.55)
            roi_w = int(w*0.15)
            roi_h = int(h*0.08)

        else:
            cv2.putText(frame, "No Face Detected", (30,50), cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,0,255),2)
            cv2.imshow("rPPG Heart Rate + Stress Detection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('s') and 'left_eye_x' in locals():
                roi_locked = True
                locked_coords = (left_eye_x, right_eye_x, roi_y, roi_w, roi_h)
            continue

    # =====================
    # Extract ROIs & Compute
    # =====================
    roi_left = frame[roi_y:roi_y+roi_h, left_eye_x:left_eye_x+roi_w]
    roi_right = frame[roi_y:roi_y+roi_h, right_eye_x:right_eye_x+roi_w]

    if roi_left.size > 0 and roi_right.size > 0:
        # Draw rectangles just below eyes
        cv2.rectangle(frame, (left_eye_x, roi_y), (left_eye_x+roi_w, roi_y+roi_h), (0,255,0),2)
        cv2.rectangle(frame, (right_eye_x, roi_y), (right_eye_x+roi_w, roi_y+roi_h), (0,255,0),2)

        green_avg = (np.mean(roi_left[:,:,1]) + np.mean(roi_right[:,:,1])) / 2.0
        data_buffer.append(green_avg)

        if len(data_buffer) > buffer_size:
            data_buffer.pop(0)

        if len(data_buffer) >= buffer_size:
            signal = np.array(data_buffer)
            filtered = bandpass_filter(signal)

            freqs = np.fft.rfftfreq(len(filtered), d=1.0/fps)
            fft_mag = np.abs(np.fft.rfft(filtered))
            valid = (freqs>=0.75) & (freqs<=3.0)
            if np.any(valid):
                freq_peak = freqs[valid][np.argmax(fft_mag[valid])]
                bpm = freq_peak * 60.0
                bpm_history.append(bpm)
                if len(bpm_history) > 300:
                    bpm_history.pop(0)

            peaks, _ = find_peaks(filtered, distance=fps/2)
            if len(peaks) >= 2:
                sdnn, rmssd, pnn50 = calculate_hrv(peaks, fps)
                stress_state = classify_stress(rmssd)

            # Update Matplotlib graph
            bpm_line.set_xdata(range(len(bpm_history)))
            bpm_line.set_ydata(bpm_history)
            ax[0].relim()
            ax[0].autoscale_view()

            hrv_line.set_xdata(range(len(filtered)))
            hrv_line.set_ydata(filtered)
            ax[1].relim()
            ax[1].autoscale_view()
            fig.canvas.draw()
            fig.canvas.flush_events()

    # =====================
    # Overlay Info
    # =====================
    if bpm is not None:
        cv2.putText(frame, f"BPM: {bpm:.1f}", (30,50), cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)
    if rmssd is not None:
        cv2.putText(frame, f"RMSSD: {rmssd:.1f} ms", (30,80), cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,0),2)
    if sdnn is not None:
        cv2.putText(frame, f"SDNN: {sdnn:.1f} ms", (30,110), cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,0),2)
    cv2.putText(frame, f"Stress: {stress_state}", (30,140), cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,255),2)

    cv2.imshow("rPPG Heart Rate + Stress Detection", frame)

    # =====================
    # Key controls
    # =====================
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('s'):
        roi_locked = not roi_locked
        if roi_locked:
            locked_coords = (left_eye_x, right_eye_x, roi_y, roi_w, roi_h)

cam.release()
cv2.destroyAllWindows()
plt.close(fig)
