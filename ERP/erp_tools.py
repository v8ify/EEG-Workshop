"""
erp_tools.py
============

Helper functions for the ERP notebooks.

    >>> YOU DO NOT NEED TO EDIT (OR EVEN READ) THIS FILE. <<<

The notebooks import it with `from erp_tools import *`. Everything is
commented, so you are welcome to look inside if you are curious.

Why simulated EEG?
------------------
With real EEG we never know what the "true" brain response was.
With simulated EEG we DO know it, because we made it ourselves.
So we can see exactly how each analysis choice changes the result.

How the fake EEG is built
-------------------------
1. Background EEG: random "pink" noise (more power at low frequencies,
   like real EEG).
2. A stimulus every 2 to 2.5 seconds.
3. After every stimulus we add a "brain response": a few smooth bumps
   (P1, N1, N2, P3). Some notebooks add other things (an oscillation,
   a warning cue, a slow pre-stimulus wave, a button press...).

In every figure POSITIVE voltage is plotted UP.
"""

import numpy as np
from scipy import signal
import matplotlib.pyplot as plt

SRATE = 250          # samples per second, used everywhere

# Colours used in every notebook, so the figures always "read" the same way
TRUE_COLOR = "green"     # the truth (dashed line)
YOUR_COLOR = "black"     # the result of YOUR analysis choices
BASELINE_COLOR = "gold"  # the baseline window

plt.rcParams.update({"figure.dpi": 100, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})


# =====================================================================
# 1. The 'true' brain response
# =====================================================================
# Each ERP component is a smooth bump (a Gaussian curve):
#   (name, peak latency in ms, width in ms, amplitude in µV)
COMPONENTS = [
    ("P1", 100, 20, 3.0),
    ("N1", 170, 25, -5.0),
    ("N2", 280, 20, -3.0),
    ("P3", 420, 90, 8.0),
]

# A warning cue (e.g. a fixation cross changing colour) only produces
# early visual components. Times are relative to the CUE.
CUE_COMPONENTS = [
    ("cue P1", 100, 20, 2.0),
    ("cue N1", 170, 40, -6.0),
]

# Activity time-locked to a button press. Times are relative to the PRESS.
RESPONSE_COMPONENTS = [
    ("motor negativity", 30, 30, -5.0),
    ("post-response positivity", 250, 80, 4.0),
]


def make_bumps(times_ms, components, shift_ms=0.0, p3_scale=1.0):
    """Add up the Gaussian bumps listed in `components`.

    shift_ms : moves every bump later (positive) or earlier (negative)
    p3_scale : multiplies the size of the component called "P3"
    """
    wave = np.zeros(len(times_ms))
    for name, latency_ms, width_ms, amplitude_uv in components:
        if name == "P3":
            amplitude_uv = amplitude_uv * p3_scale
        distance = (times_ms - latency_ms - shift_ms) / width_ms
        wave = wave + amplitude_uv * np.exp(-0.5 * distance ** 2)
    return wave


def change_component(components, name, shift_ms=0.0, add_uv=0.0):
    """Return a copy of `components` in which one component is changed.

    shift_ms : make it later (positive) or earlier (negative)
    add_uv   : make it bigger (positive) or smaller (negative)
    """
    new = []
    for comp_name, latency_ms, width_ms, amplitude_uv in components:
        if comp_name == name:
            latency_ms = latency_ms + shift_ms
            amplitude_uv = amplitude_uv + add_uv
        new.append((comp_name, latency_ms, width_ms, amplitude_uv))
    return new


def pink_noise(n_samples, amplitude_uv, rng):
    """Random 'pink' noise: power falls off as 1/frequency, like real EEG."""
    spectrum = np.fft.rfft(rng.standard_normal(n_samples))
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / SRATE)
    spectrum = spectrum / np.sqrt(np.maximum(freqs, 1.0))  # flat below 1 Hz
    noise = np.fft.irfft(spectrum, n=n_samples)
    noise = noise - noise.mean()
    return noise / noise.std() * amplitude_uv


def slow_drift(n_samples, amplitude_uv, rng):
    """Very slow wandering of the voltage (below ~0.3 Hz), like sweating
    or electrodes slowly drying out."""
    white = rng.standard_normal(n_samples)
    sos = signal.butter(2, 0.3, btype="lowpass", fs=SRATE, output="sos")
    drift = signal.sosfiltfilt(sos, white)
    drift = drift - drift.mean()
    return drift / drift.std() * amplitude_uv


# =====================================================================
# 2. Simulate a whole single-electrode experiment
# =====================================================================
def simulate_eeg(n_trials=100, noise_uv=5.0, components=COMPONENTS, seed=0,
                 oscillation_uv=0.0, oscillation_phase_jitter=1.0,
                 warning_cue_ms=None, prestim_wave_uv=0.0,
                 p3_end_scale=1.0, rt_range_ms=None, drift_uv=0.0):
    """Create one continuous EEG recording from one electrode.

    n_trials                 : number of stimuli
    noise_uv                 : size of the background EEG (standard deviation)
    components               : the ERP bumps after each stimulus
    seed                     : same number = same random data every time
    oscillation_uv           : size of a 10 Hz oscillation after each stimulus
    oscillation_phase_jitter : 0 = the oscillation starts the same way on every
                               trial (phase-locked); 1 = random start (not
                               phase-locked)
    warning_cue_ms           : time of a warning cue BEFORE the stimulus,
                               e.g. -300 (None = no cue)
    prestim_wave_uv          : size of a slow wave that builds up before the
                               stimulus (like the CNV); 0 = none
    p3_end_scale             : P3 size on the LAST trial compared with the
                               first (e.g. 0.4 = tiredness shrinks the P3)
    rt_range_ms              : (fastest, slowest) button press after the
                               stimulus, e.g. (350, 700); None = no press
    drift_uv                 : size of a very slow drift of the recording

    Returns a dictionary:
      "eeg"              the recording (µV)
      "brain"            the same recording WITHOUT noise (the truth)
      "stim_samples"     sample number of every stimulus
      "response_samples" sample number of every button press (or None)
      "rt_ms"            reaction time of every trial (or None)
      "p3_scale"         true P3 size of every trial (1 = full size)
    """
    rng = np.random.default_rng(seed)

    # The window (around each stimulus) in which the brain responds
    resp_times = np.arange(-1000, 1500, 1000 / SRATE)
    zero_index = np.argmin(np.abs(resp_times))

    # When does each stimulus appear? Every 2 to 2.5 s.
    onsets_s = 3.0 + np.cumsum(rng.uniform(2.0, 2.5, size=n_trials))
    n_samples = int((onsets_s[-1] + 3.0) * SRATE)
    stim_samples = np.round(onsets_s * SRATE).astype(int)

    # Reaction times (if there is a button press)
    if rt_range_ms is not None:
        rt_ms = rng.uniform(rt_range_ms[0], rt_range_ms[1], size=n_trials)
        rt_ms = np.round(rt_ms / 4) * 4                  # whole samples
        response_samples = stim_samples + np.round(rt_ms * SRATE / 1000).astype(int)
    else:
        rt_ms, response_samples = None, None

    # P3 size on every trial (only changes if p3_end_scale is not 1)
    p3_scale = np.linspace(1.0, p3_end_scale, n_trials)

    # Build the noise-free brain signal, one trial at a time
    brain = np.zeros(n_samples)
    for trial in range(n_trials):
        response = make_bumps(resp_times, components, p3_scale=p3_scale[trial])

        if oscillation_uv != 0:
            phase = oscillation_phase_jitter * rng.uniform(-np.pi, np.pi)
            envelope = np.exp(-0.5 * ((resp_times - 300) / 120) ** 2)
            response += oscillation_uv * envelope * np.cos(
                2 * np.pi * 10 * resp_times / 1000 + phase)

        if warning_cue_ms is not None:
            response += make_bumps(resp_times, CUE_COMPONENTS, shift_ms=warning_cue_ms)

        if prestim_wave_uv != 0:
            # grows from -800 ms until the stimulus, then fades away
            wave = np.zeros(len(resp_times))
            rising = (resp_times >= -800) & (resp_times < 0)
            wave[rising] = (resp_times[rising] + 800) / 800
            after = resp_times >= 0
            wave[after] = np.exp(-resp_times[after] / 200)
            response += prestim_wave_uv * wave

        if rt_ms is not None:
            response += make_bumps(resp_times, RESPONSE_COMPONENTS, shift_ms=rt_ms[trial])

        start = stim_samples[trial] - zero_index
        brain[start:start + len(resp_times)] += response

    eeg = brain + pink_noise(n_samples, noise_uv, rng)
    if drift_uv > 0:
        eeg = eeg + slow_drift(n_samples, drift_uv, rng)

    return {"eeg": eeg, "brain": brain, "stim_samples": stim_samples,
            "response_samples": response_samples, "rt_ms": rt_ms,
            "p3_scale": p3_scale}


# =====================================================================
# 3. Standard analysis steps
# =====================================================================
def make_epochs(eeg, event_samples, tmin_ms, tmax_ms):
    """Cut the continuous EEG into segments ('epochs') around each event.

    Returns
      epochs : array with one row per trial (trials x time points)
      times  : time of every sample relative to the event (ms)
    """
    if tmin_ms >= tmax_ms:
        raise ValueError(f"The epoch must start before it ends "
                         f"(you asked for {tmin_ms} to {tmax_ms} ms).")
    first = int(round(tmin_ms * SRATE / 1000))
    last = int(round(tmax_ms * SRATE / 1000))
    offsets = np.arange(first, last + 1)
    if event_samples.min() + first < 0 or event_samples.max() + last >= len(eeg):
        raise ValueError("This epoch is too long: it runs past the start or "
                         "end of the recording.")
    epochs = np.array([eeg[event + offsets] for event in event_samples])
    times = offsets * 1000 / SRATE
    return epochs, times


def _window(times, start_ms, end_ms, what="window"):
    """True for the time points inside [start_ms, end_ms], with a friendly
    error if the window makes no sense."""
    if start_ms >= end_ms:
        raise ValueError(f"Your {what} starts at {start_ms} ms and ends at "
                         f"{end_ms} ms. The start must come BEFORE the end.")
    inside = (times >= start_ms) & (times <= end_ms)
    if not inside.any():
        raise ValueError(f"Your {what} ({start_ms} to {end_ms} ms) is outside "
                         f"the epoch ({times[0]:.0f} to {times[-1]:.0f} ms).")
    return inside


def baseline_correct(data, times, start_ms, end_ms):
    """Subtract the mean voltage in [start_ms, end_ms] from every time point.

    Works on one ERP or on many trials (trials x time).
    """
    inside = _window(times, start_ms, end_ms, "baseline window")
    baseline_value = data[..., inside].mean(axis=-1, keepdims=True)
    return data - baseline_value


def filter_eeg(data, highpass_hz=None, lowpass_hz=None, order=4,
               direction="zero-phase"):
    """Butterworth filter along time (the last axis).

    highpass_hz : remove activity SLOWER than this (None = no high-pass)
    lowpass_hz  : remove activity FASTER than this (None = no low-pass)
    order       : steepness (higher = sharper cut-off, but more ringing)
    direction   : "zero-phase" = run the filter forward AND backward
                                 (no time shift; this also doubles the
                                 steepness)
                  "causal"     = forward only (shifts the signal in time)
    """
    nyquist = SRATE / 2
    for name, value in [("high-pass", highpass_hz), ("low-pass", lowpass_hz)]:
        if value is not None and not (0 < value < nyquist):
            raise ValueError(f"The {name} cut-off must be between 0 and "
                             f"{nyquist:.0f} Hz (half the sampling rate). "
                             f"Use None to switch it off.")
    if highpass_hz and lowpass_hz and highpass_hz >= lowpass_hz:
        raise ValueError("The high-pass cut-off must be LOWER than the "
                         "low-pass cut-off.")
    if direction not in ("zero-phase", "causal"):
        raise ValueError('direction must be "zero-phase" or "causal".')

    if highpass_hz and lowpass_hz:
        sos = signal.butter(order, [highpass_hz, lowpass_hz], "bandpass", fs=SRATE, output="sos")
    elif highpass_hz:
        sos = signal.butter(order, highpass_hz, "highpass", fs=SRATE, output="sos")
    elif lowpass_hz:
        sos = signal.butter(order, lowpass_hz, "lowpass", fs=SRATE, output="sos")
    else:
        return np.array(data, dtype=float)          # no filter requested

    if direction == "zero-phase":
        return signal.sosfiltfilt(sos, data, axis=-1)
    return signal.sosfilt(sos, data, axis=-1)


def filter_label(highpass_hz, lowpass_hz):
    """Short text describing a filter, e.g. '0.1-40 Hz' or '0-10 Hz'."""
    if not highpass_hz and not lowpass_hz:
        return "no filter"
    if not lowpass_hz:
        return f"high-pass {highpass_hz} Hz"
    return f"{highpass_hz or 0}-{lowpass_hz} Hz"


def band_power(data, low_hz, high_hz):
    """Power (µV²) of one frequency band over time: band-pass + Hilbert.

    Works on one signal or on trials x time.
    """
    narrow = filter_eeg(data, low_hz, high_hz, order=4)
    return np.abs(signal.hilbert(narrow, axis=-1)) ** 2


# =====================================================================
# 4. Measuring ERP components
# =====================================================================
def mean_amplitude(erp, times, start_ms, end_ms):
    """Average voltage inside a time window.

    Works on one ERP (gives one number) or on trials x time (one per trial).
    """
    inside = _window(times, start_ms, end_ms, "measurement window")
    return erp[..., inside].mean(axis=-1)


def peak_amplitude(erp, times, start_ms, end_ms, polarity="positive"):
    """Most positive (or most negative) value of one ERP inside a window.

    Returns (peak value in µV, latency of the peak in ms).
    """
    if polarity not in ("positive", "negative"):
        raise ValueError('polarity must be "positive" or "negative".')
    inside = np.where(_window(times, start_ms, end_ms, "measurement window"))[0]
    segment = erp[inside]
    best = np.argmax(segment) if polarity == "positive" else np.argmin(segment)
    return segment[best], times[inside[best]]


# =====================================================================
# 5. Many electrodes (only used in the reference notebook)
# =====================================================================
# Electrode positions seen from above: x = left(-) to right(+),
# y = back(-) to front(+). The nose is at the top. M1 and M2 are the left
# and right mastoids (the bones behind the ears), below the cap.
ELECTRODES = {
    "Fp1": (-0.25, 0.76), "Fp2": (0.25, 0.76),
    "F7": (-0.65, 0.47), "F3": (-0.31, 0.39), "Fz": (0.0, 0.40),
    "F4": (0.31, 0.39), "F8": (0.65, 0.47),
    "T7": (-0.80, 0.0), "C3": (-0.40, 0.0), "Cz": (0.0, 0.0),
    "C4": (0.40, 0.0), "T8": (0.80, 0.0),
    "P7": (-0.65, -0.47), "P3": (-0.31, -0.39), "Pz": (0.0, -0.40),
    "P4": (0.31, -0.39), "P8": (0.65, -0.47),
    "O1": (-0.25, -0.76), "Oz": (0.0, -0.80), "O2": (0.25, -0.76),
    "M1": (-0.92, -0.42), "M2": (0.92, -0.42),
}

# Brain sources: (where, how far their voltage spreads, ERP bumps).
# The stimulus appears on the RIGHT side of the screen, so the early
# visual response (P1, N1) is in the LEFT hemisphere only. The P3 is
# central and symmetric.
SOURCES = [
    ((-0.45, -0.55), 0.35, [("P1", 100, 20, 4.0), ("N1", 170, 25, -8.0)]),  # left visual cortex
    ((0.00, -0.20), 0.50, [("P3", 400, 90, 10.0)]),                          # P3
]


def simulate_multichannel(n_trials=80, noise_uv=6.0, noisy_electrode=None,
                          extra_noise_uv=0.0, seed=0, tmin_ms=-200, tmax_ms=800):
    """Simulate epochs from all electrodes in ELECTRODES (a 'toy' head).

    The voltages are relative to a point infinitely far away: the 'true'
    voltage that no real EEG system can record.

    noisy_electrode : name of one electrode that gets extra noise
    extra_noise_uv  : how much extra noise

    Returns epochs (trials x electrodes x time), times, names, true ERPs
    (electrodes x time).
    """
    rng = np.random.default_rng(seed)
    names = list(ELECTRODES)
    times = np.arange(tmin_ms, tmax_ms + 1, 1000 / SRATE)

    true_erps = np.zeros((len(names), len(times)))
    for (sx, sy), spread, bumps in SOURCES:
        wave = make_bumps(times, bumps)
        for i, name in enumerate(names):
            ex, ey = ELECTRODES[name]
            distance = np.hypot(ex - sx, ey - sy)
            true_erps[i] += np.exp(-0.5 * (distance / spread) ** 2) * wave

    epochs = np.zeros((n_trials, len(names), len(times)))
    for trial in range(n_trials):
        for i, name in enumerate(names):
            epochs[trial, i] = true_erps[i] + pink_noise(len(times), noise_uv, rng)
            if name == noisy_electrode:
                epochs[trial, i] += pink_noise(len(times), extra_noise_uv, rng)
    return epochs, times, names, true_erps


def rereference(data, names, reference):
    """Re-reference data (... x electrodes x time).

    reference : "average"         = mean of all electrodes
                "linked mastoids" = mean of M1 and M2
                "left mastoid"    = M1 only
                any electrode name, e.g. "Cz"
    """
    if reference == "average":
        ref_signal = data.mean(axis=-2, keepdims=True)
    elif reference == "linked mastoids":
        ref_signal = data[..., [names.index("M1"), names.index("M2")], :].mean(axis=-2, keepdims=True)
    elif reference == "left mastoid":
        ref_signal = data[..., [names.index("M1")], :]
    elif reference in names:
        ref_signal = data[..., [names.index(reference)], :]
    else:
        raise ValueError(f'Unknown reference "{reference}". Use "average", '
                         f'"linked mastoids", "left mastoid" or an electrode '
                         f'name such as "Cz".')
    return data - ref_signal


# =====================================================================
# 6. Plotting helpers
# =====================================================================
def style_erp_axes(ax, title, baseline_ms=None, xlabel="Time after stimulus (ms)"):
    """Zero lines, labels, and (optionally) the baseline window in gold."""
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    if baseline_ms is not None:
        ax.axvspan(baseline_ms[0], baseline_ms[1], color=BASELINE_COLOR,
                   alpha=0.3, label="baseline window")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Voltage (µV)")
    ax.set_title(title, loc="left")


def head_plot(ax, values, names, title, limit=None):
    """Electrodes seen from above, coloured by voltage (red +, blue -)."""
    if limit is None:
        limit = np.abs(values).max()
    ax.add_patch(plt.Circle((0, 0), 0.85, fill=False, color="gray"))
    ax.plot([-0.1, 0, 0.1], [0.84, 0.97, 0.84], color="gray")           # nose
    xy = np.array([ELECTRODES[n] for n in names])
    dots = ax.scatter(xy[:, 0], xy[:, 1], c=values, cmap="RdBu_r", s=420,
                      vmin=-limit, vmax=limit, edgecolors="gray")
    for name, (x, y) in zip(names, xy):
        ax.text(x, y, name, ha="center", va="center", fontsize=7)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.0, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left")
    plt.colorbar(dots, ax=ax, label="Voltage (µV)", shrink=0.8)
