\# Dynamic Bandpass Filter



Real-time fundamental frequency (f0) estimation and adaptive harmonic comb

filtering for narrowband isolation of a target acoustic source.



The repository contains two tools built around `librosa.pyin` (probabilistic YIN):



\- a single-microphone f0 estimator that reports the dominant fundamental over

&#x20; a fixed capture window, and

\- a four-microphone adaptive comb bandpass filter with a live PyQt5 GUI that

&#x20; tracks f0 in real time and passes only the first N harmonics on all channels

&#x20; while preserving inter-channel phase for downstream localization (GCC-PHAT

&#x20; and similar).



Developed in the context of UAV / motor acoustic localization, where the

target tone drifts with RPM and a fixed bandpass cannot follow it.



\## Contents



| File | Description |

|------|-------------|

| `Fundamental\_frequency\_finder.py`      | Single-microphone f0 estimator. Captures audio for a fixed duration and reports the dominant f0 via a confidence-weighted log-frequency histogram. |

| `Fundamental\_Frequency\_finder\_ABPF.py` | Four-microphone Adaptive Harmonic Bandpass Filter with PyQt5 GUI. Tracks f0 per block and applies an N-harmonic comb mask to all channels in real time. |



\---



\## 1. Single-microphone f0 finder



\### Method



1\. Stream audio from the selected input device in fixed-size blocks.

2\. Run `librosa.pyin` per block to obtain f0 and per-frame voicing probability.

3\. Discard frames below a confidence threshold.

4\. Aggregate surviving f0 estimates into a confidence-weighted histogram in

&#x20;  log-frequency space (100 bins per octave) to avoid octave aliasing.

5\. Report the peak bin as the dominant f0, with weighted mean, median,

&#x20;  standard deviation, range, and average confidence.



\### Usage



```bash

python Fundamental\_frequency\_finder.py

```



The script lists available input devices on launch, captures for

`CAPTURE\_SECONDS`, and prints a summary report.



\### Configuration



Constants at the top of the script:



| Constant | Default | Meaning |

|----------|---------|---------|

| `SAMPLING\_RATE`     | 48000 | Sample rate in Hz. Must match the audio interface. |

| `BUFFER\_SIZE`       | 8192  | Block size in samples (\~170 ms at 48 kHz). |

| `MIC\_CHANNEL`       | 1     | 1-indexed channel to read from. |

| `F0\_MIN` / `F0\_MAX` | 60 / 24000 Hz | pYIN search range. |

| `CAPTURE\_SECONDS`   | 30    | Recording duration. |

| `CONFIDENCE\_THRESH` | 0.15  | Minimum voiced probability for a frame to be retained. |



\---



\## 2. Four-microphone Adaptive Harmonic Bandpass Filter



\### Method



1\. Acquire audio from a single interface exposing at least four input

&#x20;  channels. The GUI lets the user pick the device and map any four channels

&#x20;  to mics 1–4.

2\. Per block, sum the four channels into a mono signal for maximum SNR and

&#x20;  run `librosa.pyin` to estimate f0 and voicing probability.

3\. Smooth f0 with an EMA that rejects jumps larger than 20 % per block, and

&#x20;  gate updates on a confidence threshold.

4\. Build a Gaussian comb mask centred on f0, 2·f0, 3·f0, …, N·f0. Tooth width

&#x20;  grows with harmonic index to absorb RPM jitter at higher harmonics. A

&#x20;  broadband floor between teeth is retained so inter-harmonic phase

&#x20;  information needed by GCC-PHAT is preserved.

5\. Apply the same mask to all four channels in the frequency domain, so

&#x20;  relative phase between channels is untouched.

6\. Inverse FFT back to time domain.



If f0 cannot be confidently estimated, the engine falls back to a static

bandpass spanning `F0\_MIN · 0.8` to `F0\_MAX · 3`.



\### GUI



\- Device picker (lists every input device with ≥ 4 channels).

\- Per-mic channel mapping (four dropdowns).

\- Live readouts: current f0, confidence, N, and top harmonic frequency.

\- Live spectrum plot showing raw spectrum, filtered spectrum, and mask.

\- Adjustable parameters: `N` (number of harmonics passed), tooth width,

&#x20; tooth growth per harmonic, inter-harmonic floor, confidence gate.

\- START / STOP controls.



\### Usage



```bash

python Fundamental\_Frequency\_finder\_ABPF.py

```



\### Defaults



| Constant | Default | Meaning |

|----------|---------|---------|

| `SR`            | 48000 | Sample rate (Hz). |

| `BLOCK`         | 8192  | Block size (\~170 ms at 48 kHz). |

| `F0\_MIN` / `F0\_MAX` | 60 / 400 Hz | pYIN search range (motor / propeller band). |

| `N\_HARMONICS`   | 8     | Initial number of harmonics passed by the comb. |

| `TOOTH\_HZ`      | 25.0  | Base Gaussian tooth width (Hz). |

| `TOOTH\_GROW`    | 4.0   | Extra tooth width per harmonic index (Hz). |

| `FLOOR`         | 0.15  | Inter-harmonic energy floor (preserves broadband phase). |

| `CONF\_GATE`     | 0.45  | pYIN voiced-probability gate for f0 updates. |



\---



\## Installation



```bash

git clone https://github.com/AshwathMohamed/Dynamic-Bandpass-Filter.git

cd Dynamic-Bandpass-Filter

pip install -r requirements.txt

```



Python 3.9 or newer is recommended.



\## Requirements



\- An audio input device with at least four input channels for the ABPF tool

&#x20; (any input device for the single-mic finder).

\- Dependencies listed in `requirements.txt`.



\## License



MIT

