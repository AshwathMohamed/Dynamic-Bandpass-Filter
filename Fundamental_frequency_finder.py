"""
Single-microphone fundamental frequency estimator using pYIN.

Captures audio for a fixed duration, runs pYIN on each block, and reports
the dominant f0 using a confidence-weighted histogram in log-frequency space.
"""

import queue
import threading
import time

import librosa
import numpy as np
import sounddevice as sd

SAMPLING_RATE     = 48000
BUFFER_SIZE       = 8192
MIC_CHANNEL       = 1
F0_MIN            = 60.0
F0_MAX            = 24000.0
CAPTURE_SECONDS   = 30
CONFIDENCE_THRESH = 0.15

audio_queue = queue.Queue(maxsize=8)
stop_event  = threading.Event()
f0_log      = []
f0_log_lock = threading.Lock()


def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"[stream] {status}")
    mono = indata[:, MIC_CHANNEL - 1].copy()
    if not audio_queue.full():
        audio_queue.put(mono)


def process_loop():
    while not stop_event.is_set():
        try:
            block = audio_queue.get(timeout=0.3)
        except queue.Empty:
            continue

        f0_frames, voiced_flag, voiced_prob = librosa.pyin(
            block,
            fmin=F0_MIN,
            fmax=F0_MAX,
            sr=SAMPLING_RATE,
            frame_length=BUFFER_SIZE,
            hop_length=BUFFER_SIZE,
            fill_na=None,
            max_transition_rate=15.0,
        )

        if len(f0_frames) == 0:
            continue

        f0_val = f0_frames[0]
        is_voiced = voiced_flag[0]
        prob = voiced_prob[0]

        elapsed = time.time() - start_time
        bar_done = int((elapsed / CAPTURE_SECONDS) * 30)
        bar = "█" * bar_done + "░" * (30 - bar_done)
        pct = min(elapsed / CAPTURE_SECONDS * 100, 100)

        if is_voiced and f0_val is not None and not np.isnan(f0_val) and prob >= CONFIDENCE_THRESH:
            with f0_log_lock:
                f0_log.append((float(f0_val), float(prob)))
            print(f"\r  [{bar}] {pct:5.1f}%   f0 = {f0_val:7.2f} Hz  conf={prob:.2f}   "
                  f"n={len(f0_log):<4}", end="", flush=True)
        else:
            print(f"\r  [{bar}] {pct:5.1f}%   f0 = ---.-- Hz  (unvoiced)            "
                  f"n={len(f0_log):<4}", end="", flush=True)


def find_dominant_f0(f0_values, confidences):
    # Log-frequency bins prevent octave-spaced harmonics from bleeding together.
    bins = np.linspace(np.log2(F0_MIN), np.log2(F0_MAX), 300)
    log_f0 = np.log2(f0_values)
    hist, edges = np.histogram(log_f0, bins=bins, weights=confidences)
    peak_bin = int(np.argmax(hist))
    dominant_log = (edges[peak_bin] + edges[peak_bin + 1]) / 2.0
    return float(2.0 ** dominant_log)


def print_summary(f0_data):
    print("\n\n" + "═" * 54)
    print("  pYIN CAPTURE — RESULTS")
    print("═" * 54)

    total_blocks = round(CAPTURE_SECONDS * SAMPLING_RATE / BUFFER_SIZE)
    voiced_blocks = len(f0_data)
    voiced_pct = voiced_blocks / total_blocks * 100 if total_blocks else 0

    print(f"  Capture duration : {CAPTURE_SECONDS} s")
    print(f"  Total blocks     : {total_blocks}")
    print(f"  Voiced frames    : {voiced_blocks}  ({voiced_pct:.1f}% of capture)")

    if voiced_blocks == 0:
        print("\n  No harmonic source detected above confidence threshold.")
        print(f"  (threshold = {CONFIDENCE_THRESH:.2f} — try lowering CONFIDENCE_THRESH)")
        print("═" * 54)
        return

    f0_arr   = np.array([x[0] for x in f0_data])
    conf_arr = np.array([x[1] for x in f0_data])

    dominant = find_dominant_f0(f0_arr, conf_arr)
    median   = float(np.median(f0_arr))
    mean     = float(np.average(f0_arr, weights=conf_arr))
    std      = float(np.std(f0_arr))
    f0_min   = float(np.min(f0_arr))
    f0_max   = float(np.max(f0_arr))
    avg_conf = float(np.mean(conf_arr))

    print(f"\n  ┌─────────────────────────────────────┐")
    print(f"  │  DOMINANT f0  :  {dominant:8.2f} Hz          │")
    print(f"  └─────────────────────────────────────┘")
    print(f"\n  Weighted mean   : {mean:8.2f} Hz")
    print(f"  Median          : {median:8.2f} Hz")
    print(f"  Std deviation   : {std:8.2f} Hz  ({'stable' if std < 5 else 'drifting'})")
    print(f"  Range           : {f0_min:.2f} – {f0_max:.2f} Hz")
    print(f"  Avg confidence  : {avg_conf:.3f}")

    half = dominant / 2.0
    third = dominant / 3.0
    if half >= F0_MIN:
        print(f"\n  Note: half-freq subharmonic would be {half:.2f} Hz")
    if third >= F0_MIN:
        print(f"        third-freq subharmonic would be {third:.2f} Hz")

    print(f"\n  f0 distribution (confidence-weighted):")
    bucket_edges = np.linspace(f0_min, f0_max, 11)
    hist, _ = np.histogram(f0_arr, bins=bucket_edges, weights=conf_arr)
    hist_norm = hist / hist.max() if hist.max() > 0 else hist
    for lo, hi, h in zip(bucket_edges[:-1], bucket_edges[1:], hist_norm):
        bar = "▓" * int(h * 30)
        print(f"  {lo:7.1f}–{hi:7.1f} Hz  {bar}")

    print("\n" + "═" * 54)


def main():
    global start_time

    print("\nAvailable input devices:")
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            print(f"  [{i}] {d['name']}  ({d['max_input_channels']} ch)")

    dev_info = sd.query_devices(kind="input")
    total_ch = dev_info["max_input_channels"]
    print(f"\nUsing: '{dev_info['name']}'  ({total_ch} ch)")

    if MIC_CHANNEL > total_ch:
        print(f"\n[ERROR] MIC_CHANNEL={MIC_CHANNEL} but device only has {total_ch} ch.")
        return

    print(f"Mic channel      : {MIC_CHANNEL}")
    print(f"Capture duration : {CAPTURE_SECONDS} s")
    print(f"f0 range         : {F0_MIN:.0f} – {F0_MAX:.0f} Hz")
    print(f"Confidence gate  : {CONFIDENCE_THRESH:.2f}\n")
    print("Starting in 3 seconds — place mic near source...")
    time.sleep(3)
    print("Recording...\n")

    start_time = time.time()

    worker = threading.Thread(target=process_loop, daemon=True)
    worker.start()

    try:
        with sd.InputStream(
            channels=total_ch,
            samplerate=SAMPLING_RATE,
            blocksize=BUFFER_SIZE,
            callback=audio_callback,
        ):
            while (time.time() - start_time) < CAPTURE_SECONDS:
                time.sleep(0.05)
    except KeyboardInterrupt:
        print("\n\n[interrupted early]")
    finally:
        stop_event.set()
        worker.join(timeout=2.0)

    with f0_log_lock:
        data_snapshot = list(f0_log)

    print_summary(data_snapshot)


if __name__ == "__main__":
    main()