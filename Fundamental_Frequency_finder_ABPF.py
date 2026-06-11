# -*- coding: utf-8 -*-
"""
4-Microphone Adaptive Harmonic Bandpass Filter
===============================================
Captures audio from 4 microphone channels on a single interface,
detects the fundamental frequency (f0) using pYIN (probabilistic YIN),
then applies an adaptive comb bandpass filter that passes only the
first N harmonics: f0, 2*f0, 3*f0 ... N*f0.

N is adjustable live from the GUI.

Dependencies:
    pip install sounddevice librosa numpy scipy PyQt5 pyqtgraph
"""

import sys
import queue
import threading
import time
import numpy as np
import sounddevice as sd
import librosa
from scipy.fft import rfft, irfft

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QGroupBox, QLabel, QComboBox, QPushButton,
    QSpinBox, QDoubleSpinBox, QSlider, QFrame, QSizePolicy,
    QMessageBox, QCheckBox
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt5.QtGui import QFont

try:
    import pyqtgraph as pg
    HAS_PG = True
except ImportError:
    HAS_PG = False
    print("[WARN] pyqtgraph not found — spectrum display disabled")

# ─────────────────────────── DEFAULTS ──────────────────────────
SR            = 48000
BLOCK         = 8192          # ~170 ms per block
F0_MIN        = 60.0
F0_MAX        = 400.0
N_HARMONICS   = 8             # default N — adjustable in GUI
TOOTH_HZ      = 25.0          # base Gaussian tooth width (Hz)
TOOTH_GROW    = 4.0           # extra Hz per harmonic (jitter compensation)
FLOOR         = 0.15          # energy floor between harmonics (preserves TDOA cues)
CONF_GATE     = 0.45          # pYIN confidence gate
# ───────────────────────────────────────────────────────────────


# =============================================================================
# THREAD-SAFE STATE
# =============================================================================

class FilterState:
    """Shared state between audio thread and GUI thread."""
    def __init__(self):
        self._lock         = threading.Lock()
        self.f0            = None        # Hz or None
        self.confidence    = 0.0
        self.n_harmonics   = N_HARMONICS
        self.tooth_hz      = TOOTH_HZ
        self.tooth_grow    = TOOTH_GROW
        self.floor         = FLOOR
        self.conf_gate     = CONF_GATE
        # Latest processed spectra for display (channel 0)
        self.raw_mag_db    = None        # (nfreq,) before filter
        self.filt_mag_db   = None        # (nfreq,) after filter
        self.mask          = None        # (nfreq,) current mask [0..1]
        self.freqs         = None        # (nfreq,) Hz axis
        self._updated      = False

    def write_audio(self, f0, conf, raw_db, filt_db, mask, freqs):
        with self._lock:
            self.f0         = f0
            self.confidence = conf
            self.raw_mag_db = raw_db
            self.filt_mag_db= filt_db
            self.mask       = mask
            self.freqs      = freqs
            self._updated   = True

    def read_and_clear(self):
        with self._lock:
            if not self._updated:
                return None
            self._updated = False
            return {
                'f0':         self.f0,
                'confidence': self.confidence,
                'raw_db':     self.raw_mag_db,
                'filt_db':    self.filt_mag_db,
                'mask':       self.mask,
                'freqs':      self.freqs,
            }

    def set_params(self, n_harmonics, tooth_hz, tooth_grow, floor, conf_gate):
        with self._lock:
            self.n_harmonics = n_harmonics
            self.tooth_hz    = tooth_hz
            self.tooth_grow  = tooth_grow
            self.floor       = floor
            self.conf_gate   = conf_gate

    def get_params(self):
        with self._lock:
            return (self.n_harmonics, self.tooth_hz,
                    self.tooth_grow, self.floor, self.conf_gate)


# =============================================================================
# ADAPTIVE HARMONIC FILTER ENGINE
# =============================================================================

class AdaptiveHarmonicFilter:
    """
    Per-block adaptive comb bandpass filter.

    Step 1 — f0 detection via pYIN (probabilistic YIN, librosa):
        pYIN runs on the channel-sum mono signal for maximum SNR.
        It returns a voiced probability per frame; we gate on conf_gate.
        An EMA smoother prevents f0 from jumping more than 20% per block.

    Step 2 — Comb mask construction:
        For each harmonic h = 1..N place a Gaussian window centred on h*f0.
        Tooth width grows with harmonic index (higher harmonics have more
        RPM-jitter spread in Hz).
        A broadband floor (default 15%) is kept between teeth so
        inter-harmonic broadband texture survives — this is critical for
        preserving the inter-channel phase that GCC-PHAT relies on.

    Step 3 — Apply mask identically to all 4 channels:
        Same mask → all channels → relative phase is preserved.
    """

    def __init__(self, sampling_rate=SR, buffer_size=BLOCK):
        self.fs    = sampling_rate
        self.n     = buffer_size
        self.nfreq = buffer_size // 2 + 1
        self.freqs = np.fft.rfftfreq(buffer_size, d=1.0 / sampling_rate)

        # Hann window — applied to each block before FFT
        self.window = np.hanning(buffer_size).astype(np.float32)

        # EMA state for f0 continuity across blocks
        self._f0_ema   = None
        self._conf_ema = 0.0

        # Prebuilt fallback band-pass (used when no confident f0)
        self._fallback_mask = self._make_bandpass(F0_MIN * 0.8, F0_MAX * 3.0)

        # Last computed mask (for GUI display)
        self.last_mask = self._fallback_mask.copy()

    # ── public ────────────────────────────────────────────────────────────

    def process(self, raw_block: np.ndarray, state: FilterState):
        """
        raw_block : (buffer_size, 4) float32 — raw audio from 4 mics
        state     : FilterState — read params, write display data
        returns   : (buffer_size, 4) float32 — filtered audio
        """
        # Read current GUI params
        n_harm, t_hz, t_grow, floor, conf_gate = state.get_params()

        # Window all 4 channels
        windowed = raw_block * self.window[:, np.newaxis]   # (N, 4)

        # FFT all channels
        spec = rfft(windowed, axis=0)                       # (nfreq, 4) complex

        # ── f0 detection on channel-sum mono ──────────────────────────────
        mono   = windowed.sum(axis=1)                       # sum → more SNR
        f0_raw, conf = self._detect_f0_pyin(mono)
        f0 = self._smooth_f0(f0_raw, conf, conf_gate)

        # ── build comb mask ───────────────────────────────────────────────
        if f0 is not None and self._conf_ema >= 0.25:
            mask = self._make_comb_mask(f0, n_harm, t_hz, t_grow, floor)
        else:
            mask = self._fallback_mask
        self.last_mask = mask

        # ── apply mask identically to all 4 channels ──────────────────────
        filtered_spec = spec * mask[:, np.newaxis]          # (nfreq, 4) complex
        out = irfft(filtered_spec, n=self.n, axis=0).astype(np.float32)

        # ── compute display spectra (channel 0 only, for GUI) ─────────────
        raw_mag_db  = self._to_db(np.abs(spec[:, 0]))
        filt_mag_db = self._to_db(np.abs(filtered_spec[:, 0]))

        state.write_audio(f0, self._conf_ema,
                          raw_mag_db, filt_mag_db, mask, self.freqs)
        return out

    # ── pYIN f0 detection ─────────────────────────────────────────────────

    def _detect_f0_pyin(self, mono_block: np.ndarray):
        """
        Run librosa.pyin on one block.
        Returns (f0_hz, confidence) or (None, 0.0).

        pYIN (probabilistic YIN) is more robust than plain HPS for
        fundamental detection:
          - Returns a voiced_probability so we know how confident it is
          - Less prone to octave errors than HPS alone
          - Works at drone RPM range (60–400 Hz)
        """
        try:
            f0_frames, voiced_flag, voiced_prob = librosa.pyin(
                mono_block.astype(np.float32),
                fmin=F0_MIN,
                fmax=F0_MAX,
                sr=self.fs,
                frame_length=self.n,
                hop_length=self.n,
                fill_na=None,
                max_transition_rate=15.0,
            )
        except Exception:
            return None, 0.0

        if len(f0_frames) == 0:
            return None, 0.0

        f0   = f0_frames[0]
        prob = float(voiced_prob[0]) if voiced_prob is not None else 0.0
        vflag = bool(voiced_flag[0]) if voiced_flag is not None else False

        if vflag and f0 is not None and not np.isnan(f0):
            return float(f0), prob
        return None, prob

    # ── EMA f0 smoother ───────────────────────────────────────────────────

    def _smooth_f0(self, f0_raw, conf, conf_gate, alpha=0.3):
        """
        Exponential moving average on f0 with:
          - confidence gating (below conf_gate → hold last value)
          - 20% max-jump clamp per block (prevents RPM glitches)
        """
        if f0_raw is None or conf < conf_gate:
            self._conf_ema *= 0.65
            if self._conf_ema < 0.1:
                self._f0_ema = None
            return self._f0_ema

        if self._f0_ema is None:
            self._f0_ema = f0_raw
        else:
            ratio = f0_raw / (self._f0_ema + 1e-9)
            if ratio > 1.20: f0_raw = self._f0_ema * 1.20
            if ratio < 0.80: f0_raw = self._f0_ema * 0.80
            self._f0_ema = alpha * f0_raw + (1.0 - alpha) * self._f0_ema

        self._conf_ema = 0.55 * self._conf_ema + 0.45 * conf
        return self._f0_ema

    # ── mask builders ─────────────────────────────────────────────────────

    def _make_comb_mask(self, f0, n_harm, tooth_hz, tooth_grow, floor):
        """
        Build a harmonic comb mask with Gaussian teeth at h*f0.

        Each tooth is a Gaussian window:
            tooth_h(f) = exp( -0.5 * ((f - h*f0) / width_h)^2 )
            width_h = tooth_hz + tooth_grow * (h-1)

        The combined mask is the element-wise maximum over all teeth,
        normalised, then floored at `floor * fallback_mask`.
        """
        mask = np.zeros(self.nfreq, dtype=np.float32)
        nyq  = self.fs / 2.0

        for h in range(1, n_harm + 1):
            fc = h * f0
            if fc >= nyq:
                break
            width = tooth_hz + tooth_grow * (h - 1)
            tooth = np.exp(-0.5 * ((self.freqs - fc) / max(width, 1.0)) ** 2)
            np.maximum(mask, tooth, out=mask)

        peak = mask.max()
        if peak > 1e-9:
            mask /= peak

        # Broadband floor — keeps inter-harmonic phase texture for TDOA
        np.maximum(mask, floor * self._fallback_mask, out=mask)
        return mask.astype(np.float32)

    def _make_bandpass(self, low_hz, high_hz, edge_hz=60.0):
        """Raised-cosine soft bandpass — used as fallback and floor reference."""
        mask = np.zeros(self.nfreq, dtype=np.float32)
        f    = self.freqs
        mask[(f >= low_hz) & (f <= high_hz)] = 1.0
        lo_e = (f >= low_hz - edge_hz) & (f < low_hz)
        mask[lo_e] = 0.5 * (1 - np.cos(np.pi * (f[lo_e] - (low_hz - edge_hz)) / edge_hz))
        hi_e = (f > high_hz) & (f <= high_hz + edge_hz)
        mask[hi_e] = 0.5 * (1 + np.cos(np.pi * (f[hi_e] - high_hz) / edge_hz))
        return mask.astype(np.float32)

    @staticmethod
    def _to_db(mag):
        return 20.0 * np.log10(np.maximum(mag, 1e-12))


# =============================================================================
# AUDIO ENGINE (runs in background thread)
# =============================================================================

class AudioEngine(QObject):
    started  = pyqtSignal()
    stopped  = pyqtSignal()
    error    = pyqtSignal(str)

    def __init__(self, state: FilterState):
        super().__init__()
        self.state        = state
        self._filter      = AdaptiveHarmonicFilter(SR, BLOCK)
        self._stream      = None
        self._is_running  = False
        self._dev_idx     = None
        self._ch_map      = [0, 1, 2, 3]       # device channel indices (0-based)
        self._total_ch    = 4
        self._audio_q     = queue.Queue(maxsize=4)
        self._worker_thr  = None
        self._stop_evt    = threading.Event()

    # ── public ────────────────────────────────────────────────────────────

    def set_device(self, dev_idx: int, ch_map: list):
        """Configure device and channel mapping before start."""
        self._dev_idx = dev_idx
        self._ch_map  = ch_map
        try:
            info = sd.query_devices()[dev_idx]
            self._total_ch = info['max_input_channels']
        except Exception:
            self._total_ch = max(ch_map) + 1

    def start(self):
        if self._is_running:
            return
        if self._dev_idx is None:
            self.error.emit("No device selected.")
            return

        self._stop_evt.clear()
        self._filter = AdaptiveHarmonicFilter(SR, BLOCK)   # fresh filter

        # Worker thread: processes blocks from the audio queue
        self._worker_thr = threading.Thread(
            target=self._process_loop, daemon=True, name="FilterWorker")
        self._worker_thr.start()

        try:
            self._stream = sd.InputStream(
                device=self._dev_idx,
                channels=self._total_ch,
                samplerate=SR,
                blocksize=BLOCK,
                dtype='float32',
                callback=self._audio_callback,
            )
            self._stream.start()
            self._is_running = True
            self.started.emit()
        except Exception as e:
            self._stop_evt.set()
            self.error.emit(str(e))

    def stop(self):
        if not self._is_running:
            return
        self._stop_evt.set()
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._worker_thr:
            self._worker_thr.join(timeout=2.0)
        self._is_running = False
        self.stopped.emit()

    @property
    def is_running(self):
        return self._is_running

    # ── internal ──────────────────────────────────────────────────────────

    def _audio_callback(self, indata, frames, time_info, status):
        """Called by sounddevice in its own thread. Must be non-blocking."""
        if status:
            pass  # ignore xruns silently
        # Extract the 4 mapped channels → (BLOCK, 4)
        try:
            block = indata[:, self._ch_map].copy()
            if not self._audio_q.full():
                self._audio_q.put_nowait(block)
        except Exception:
            pass

    def _process_loop(self):
        """Worker: dequeues blocks, runs pYIN + filter."""
        while not self._stop_evt.is_set():
            try:
                block = self._audio_q.get(timeout=0.3)
            except queue.Empty:
                continue
            try:
                self._filter.process(block, self.state)
            except Exception as e:
                print(f"[FilterWorker] {e}")


# =============================================================================
# SPECTRUM WIDGET
# =============================================================================

class SpectrumWidget(QWidget):
    """Dual-trace spectrum: raw (grey) + filtered (teal) + mask overlay (amber)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._setup()

    def _setup(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)

        if not HAS_PG:
            layout.addWidget(QLabel("pyqtgraph not installed — spectrum disabled"))
            self._has_plot = False
            return

        pg.setConfigOptions(antialias=True, useOpenGL=False)
        self._pw = pg.PlotWidget()
        self._pw.setLogMode(x=True, y=False)
        self._pw.showGrid(x=True, y=True, alpha=0.25)
        self._pw.setLabel('bottom', 'Frequency', units='Hz')
        self._pw.setLabel('left', 'Level', units='dBFS')
        self._pw.setYRange(-100, 0)
        self._pw.setXRange(np.log10(50), np.log10(5000))
        self._pw.setMinimumHeight(200)

        self._raw_curve  = self._pw.plot(pen=pg.mkPen('#888780', width=1),
                                          name='Raw')
        self._filt_curve = self._pw.plot(pen=pg.mkPen('#1D9E75', width=2),
                                          name='Filtered')
        self._mask_curve = self._pw.plot(pen=pg.mkPen('#EF9F27', width=1,
                                                       style=Qt.DashLine),
                                          name='Mask ×100 dB')
        layout.addWidget(self._pw)
        self._has_plot = True
        self._freqs = None

    def update(self, data: dict):
        if not self._has_plot or data is None:
            return
        freqs    = data['freqs']
        raw_db   = data['raw_db']
        filt_db  = data['filt_db']
        mask     = data['mask']

        if freqs is None or raw_db is None:
            return

        # Only show frequencies in the useful range
        idx = (freqs >= 40) & (freqs <= 6000)
        f   = freqs[idx]
        self._raw_curve.setData(f, raw_db[idx])
        self._filt_curve.setData(f, filt_db[idx])
        # Scale mask to dB range for overlay visibility
        mask_db = (mask[idx] - 1.0) * 80.0    # 1→0dB, 0→-80dB
        self._mask_curve.setData(f, mask_db)

    def set_theme(self, bg, fg):
        if not self._has_plot:
            return
        self._pw.setBackground(bg)
        self._pw.getAxis('bottom').setTextPen(fg)
        self._pw.getAxis('left').setTextPen(fg)


# =============================================================================
# MAIN WINDOW
# =============================================================================

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Adaptive Harmonic Bandpass Filter — 4-Mic")
        self.resize(920, 680)

        self._state  = FilterState()
        self._engine = AudioEngine(self._state)
        self._engine.started.connect(self._on_started)
        self._engine.stopped.connect(self._on_stopped)
        self._engine.error.connect(self._on_error)

        self._build_ui()
        self._populate_devices()

        # GUI refresh timer — 25 Hz
        self._refresh = QTimer(self)
        self._refresh.setInterval(40)
        self._refresh.timeout.connect(self._tick)
        self._refresh.start()

    # ── UI build ──────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)
        self.setCentralWidget(root)

        # ── DEVICE CONFIG ─────────────────────────────────────────────────
        dev_group  = QGroupBox("Device & Channel Mapping")
        dev_layout = QGridLayout(dev_group)
        dev_layout.setSpacing(8)

        dev_layout.addWidget(QLabel("Input device:"), 0, 0)
        self._dev_combo = QComboBox()
        self._dev_combo.setMinimumWidth(320)
        self._dev_combo.currentIndexChanged.connect(self._on_device_changed)
        dev_layout.addWidget(self._dev_combo, 0, 1, 1, 4)

        # 4 channel selectors
        self._ch_combos = []
        for i in range(4):
            dev_layout.addWidget(QLabel(f"Mic {i+1} channel:"), 1, i)
            cb = QComboBox()
            cb.setMinimumWidth(70)
            dev_layout.addWidget(cb, 2, i)
            self._ch_combos.append(cb)

        root_layout.addWidget(dev_group)

        # ── FILTER PARAMS ─────────────────────────────────────────────────
        filt_group  = QGroupBox("Filter Parameters")
        filt_layout = QGridLayout(filt_group)
        filt_layout.setSpacing(8)

        # N harmonics — the key control
        filt_layout.addWidget(QLabel("N harmonics (pass f0 × 1…N):"), 0, 0)
        self._n_spin = QSpinBox()
        self._n_spin.setRange(1, 24)
        self._n_spin.setValue(N_HARMONICS)
        self._n_spin.setFixedWidth(80)
        self._n_spin.setFont(QFont("Liberation Mono", 13, QFont.Bold))
        self._n_spin.valueChanged.connect(self._push_params)

        # Large slider for N — main GUI interaction
        self._n_slider = QSlider(Qt.Horizontal)
        self._n_slider.setRange(1, 24)
        self._n_slider.setValue(N_HARMONICS)
        self._n_slider.setTickInterval(1)
        self._n_slider.setTickPosition(QSlider.TicksBelow)
        self._n_slider.valueChanged.connect(self._n_spin.setValue)
        self._n_spin.valueChanged.connect(self._n_slider.setValue)

        self._n_label = QLabel(f"Passing:  f0, 2f0, … {N_HARMONICS}f0")
        self._n_label.setFont(QFont("Liberation Mono", 10))

        filt_layout.addWidget(self._n_spin,   0, 1)
        filt_layout.addWidget(self._n_slider, 0, 2, 1, 3)
        filt_layout.addWidget(self._n_label,  1, 0, 1, 5)

        # Tooth width
        filt_layout.addWidget(QLabel("Tooth width base (Hz):"), 2, 0)
        self._tooth_spin = QDoubleSpinBox()
        self._tooth_spin.setRange(5.0, 150.0)
        self._tooth_spin.setSingleStep(1.0)
        self._tooth_spin.setValue(TOOTH_HZ)
        self._tooth_spin.setFixedWidth(80)
        self._tooth_spin.valueChanged.connect(self._push_params)
        filt_layout.addWidget(self._tooth_spin, 2, 1)

        filt_layout.addWidget(QLabel("  Width growth / harmonic (Hz):"), 2, 2)
        self._grow_spin = QDoubleSpinBox()
        self._grow_spin.setRange(0.0, 30.0)
        self._grow_spin.setSingleStep(0.5)
        self._grow_spin.setValue(TOOTH_GROW)
        self._grow_spin.setFixedWidth(80)
        self._grow_spin.valueChanged.connect(self._push_params)
        filt_layout.addWidget(self._grow_spin, 2, 3)

        # Floor
        filt_layout.addWidget(QLabel("Broadband floor (0–1):"), 3, 0)
        self._floor_spin = QDoubleSpinBox()
        self._floor_spin.setRange(0.0, 0.9)
        self._floor_spin.setSingleStep(0.01)
        self._floor_spin.setDecimals(2)
        self._floor_spin.setValue(FLOOR)
        self._floor_spin.setFixedWidth(80)
        self._floor_spin.valueChanged.connect(self._push_params)
        filt_layout.addWidget(self._floor_spin, 3, 1)

        # pYIN confidence gate
        filt_layout.addWidget(QLabel("  pYIN confidence gate (0–1):"), 3, 2)
        self._conf_spin = QDoubleSpinBox()
        self._conf_spin.setRange(0.1, 0.99)
        self._conf_spin.setSingleStep(0.05)
        self._conf_spin.setDecimals(2)
        self._conf_spin.setValue(CONF_GATE)
        self._conf_spin.setFixedWidth(80)
        self._conf_spin.valueChanged.connect(self._push_params)
        filt_layout.addWidget(self._conf_spin, 3, 3)

        root_layout.addWidget(filt_group)

        # ── STATUS DISPLAY ────────────────────────────────────────────────
        status_group  = QGroupBox("Live Status")
        status_layout = QHBoxLayout(status_group)
        status_layout.setSpacing(20)

        def _make_readout(title):
            frame = QFrame()
            frame.setFrameShape(QFrame.StyledPanel)
            fl = QVBoxLayout(frame)
            fl.setContentsMargins(8, 4, 8, 4)
            fl.setSpacing(1)
            tl = QLabel(title)
            tl.setFont(QFont("Liberation Mono", 8))
            tl.setStyleSheet("color: #6B8F7A;")
            vl = QLabel("---")
            vl.setFont(QFont("Liberation Mono", 18, QFont.Bold))
            fl.addWidget(tl)
            fl.addWidget(vl)
            return frame, vl

        f0_card,   self._f0_lbl   = _make_readout("DETECTED  f0")
        conf_card, self._conf_lbl = _make_readout("CONFIDENCE")
        n_card,    self._n_lbl    = _make_readout("ACTIVE  N")
        top_card,  self._top_lbl  = _make_readout("TOP  HARMONIC")

        status_layout.addWidget(f0_card)
        status_layout.addWidget(conf_card)
        status_layout.addWidget(n_card)
        status_layout.addWidget(top_card)
        root_layout.addWidget(status_group)

        # ── SPECTRUM ──────────────────────────────────────────────────────
        self._spectrum = SpectrumWidget()
        root_layout.addWidget(self._spectrum, stretch=1)

        # ── CONTROLS ─────────────────────────────────────────────────────
        ctrl_layout = QHBoxLayout()
        self._start_btn = QPushButton("START")
        self._start_btn.setFixedHeight(44)
        self._start_btn.setFont(QFont("Liberation Sans", 12, QFont.Bold))
        self._start_btn.setStyleSheet(
            "QPushButton { background:#1D9E75; color:#fff; border-radius:4px; }"
            "QPushButton:hover { background:#0F6E56; }"
            "QPushButton:disabled { background:#555; color:#999; }")
        self._start_btn.clicked.connect(self._on_start)

        self._stop_btn = QPushButton("STOP")
        self._stop_btn.setFixedHeight(44)
        self._stop_btn.setFont(QFont("Liberation Sans", 12, QFont.Bold))
        self._stop_btn.setEnabled(False)
        self._stop_btn.setStyleSheet(
            "QPushButton { background:#993C1D; color:#fff; border-radius:4px; }"
            "QPushButton:hover { background:#712B13; }"
            "QPushButton:disabled { background:#555; color:#999; }")
        self._stop_btn.clicked.connect(self._on_stop)

        self._status_lbl = QLabel("Ready.")
        self._status_lbl.setFont(QFont("Liberation Sans", 10))

        ctrl_layout.addWidget(self._start_btn)
        ctrl_layout.addWidget(self._stop_btn)
        ctrl_layout.addStretch()
        ctrl_layout.addWidget(self._status_lbl)
        root_layout.addLayout(ctrl_layout)

    # ── device population ─────────────────────────────────────────────────

    def _populate_devices(self):
        try:
            devices  = sd.query_devices()
            hostapis = sd.query_hostapis()
        except Exception as e:
            QMessageBox.critical(self, "Audio Error", str(e))
            return

        self._dev_list = []
        for i, d in enumerate(devices):
            if d['max_input_channels'] >= 4:
                label = f"[{hostapis[d['hostapi']]['name']}] {d['name']}  ({d['max_input_channels']} ch)"
                self._dev_combo.addItem(label, userData=i)
                self._dev_list.append(i)

        if not self._dev_list:
            QMessageBox.warning(self, "No Device",
                "No input device with ≥ 4 channels found.\n"
                "Check your audio interface is connected.")
            return

        self._on_device_changed()

    def _on_device_changed(self):
        idx = self._dev_combo.currentIndex()
        if idx < 0:
            return
        dev_idx = self._dev_combo.itemData(idx)
        try:
            info = sd.query_devices()[dev_idx]
            n_ch = info['max_input_channels']
        except Exception:
            return

        ch_labels = [str(i + 1) for i in range(n_ch)]
        for i, cb in enumerate(self._ch_combos):
            cb.blockSignals(True)
            cb.clear()
            cb.addItems(ch_labels)
            cb.setCurrentIndex(min(i, n_ch - 1))
            cb.blockSignals(False)

    def _get_device_and_map(self):
        idx = self._dev_combo.currentIndex()
        if idx < 0:
            return None, None
        dev_idx = self._dev_combo.itemData(idx)
        ch_map  = [cb.currentIndex() for cb in self._ch_combos]
        if len(set(ch_map)) != 4:
            QMessageBox.warning(self, "Channel Error",
                "All 4 microphone channels must be unique.")
            return None, None
        return dev_idx, ch_map

    # ── param push ────────────────────────────────────────────────────────

    def _push_params(self):
        n   = self._n_spin.value()
        t   = self._tooth_spin.value()
        tg  = self._grow_spin.value()
        fl  = self._floor_spin.value()
        cg  = self._conf_spin.value()
        self._state.set_params(n, t, tg, fl, cg)
        self._n_label.setText(
            f"Passing:  f0, 2f0, … {n}f0  (first {n} harmonics)")

    # ── start / stop ──────────────────────────────────────────────────────

    def _on_start(self):
        dev_idx, ch_map = self._get_device_and_map()
        if dev_idx is None:
            return
        self._push_params()
        self._engine.set_device(dev_idx, ch_map)
        self._engine.start()

    def _on_stop(self):
        self._engine.stop()

    def _on_started(self):
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._dev_combo.setEnabled(False)
        for cb in self._ch_combos:
            cb.setEnabled(False)
        self._status_lbl.setText("Running — listening on 4 channels.")

    def _on_stopped(self):
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._dev_combo.setEnabled(True)
        for cb in self._ch_combos:
            cb.setEnabled(True)
        self._status_lbl.setText("Stopped.")
        self._f0_lbl.setText("---")
        self._conf_lbl.setText("---")

    def _on_error(self, msg):
        QMessageBox.critical(self, "Audio Error", msg)
        self._on_stopped()

    # ── render tick (25 Hz) ───────────────────────────────────────────────

    def _tick(self):
        data = self._state.read_and_clear()
        if data is None:
            return

        # Update readouts
        f0   = data['f0']
        conf = data['confidence']
        n    = self._n_spin.value()

        if f0 is not None:
            self._f0_lbl.setText(f"{f0:.1f} Hz")
            self._f0_lbl.setStyleSheet("color: #1D9E75; font-weight: bold;")
            top = f0 * n
            self._top_lbl.setText(f"{top:.0f} Hz")
        else:
            self._f0_lbl.setText("---")
            self._f0_lbl.setStyleSheet("color: #888;")
            self._top_lbl.setText("---")

        self._conf_lbl.setText(f"{conf:.2f}")
        conf_color = "#1D9E75" if conf >= 0.5 else "#EF9F27" if conf >= 0.25 else "#888"
        self._conf_lbl.setStyleSheet(f"color: {conf_color};")
        self._n_lbl.setText(str(n))

        # Update spectrum
        self._spectrum.update(data)

    # ── close ─────────────────────────────────────────────────────────────

    def closeEvent(self, event):
        self._engine.stop()
        event.accept()


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Dark palette
    from PyQt5.QtGui import QPalette, QColor
    pal = QPalette()
    pal.setColor(QPalette.Window,          QColor("#111418"))
    pal.setColor(QPalette.WindowText,      QColor("#E8F4F0"))
    pal.setColor(QPalette.Base,            QColor("#0A0C0F"))
    pal.setColor(QPalette.AlternateBase,   QColor("#1A1F26"))
    pal.setColor(QPalette.Text,            QColor("#E8F4F0"))
    pal.setColor(QPalette.Button,          QColor("#1A1F26"))
    pal.setColor(QPalette.ButtonText,      QColor("#E8F4F0"))
    pal.setColor(QPalette.Highlight,       QColor("#1D9E75"))
    pal.setColor(QPalette.HighlightedText, QColor("#000000"))
    pal.setColor(QPalette.ToolTipBase,     QColor("#1A1F26"))
    pal.setColor(QPalette.ToolTipText,     QColor("#E8F4F0"))
    app.setPalette(pal)

    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()