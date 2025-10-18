import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

# Bandpass filter to isolate heart rate frequency (0.7-4 Hz)
def bandpass_filter(signal_data, fs=30, lowcut=0.7, highcut=4.0):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(3, [low, high], btype='band')
    return filtfilt(b, a, signal_data)

# Heart rate calculation from peaks
def get_heart_rate(filtered_signal, timestamps):
    peaks, _ = find_peaks(filtered_signal, distance=15)  # adjust distance based on FPS
    if len(peaks) > 1:
        rr_intervals = np.diff([timestamps[p] for p in peaks])
        hr = 60 / np.mean(rr_intervals)
        return hr, peaks
    return None, peaks
