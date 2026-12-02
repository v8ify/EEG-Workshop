"""
tf_tools.py
===========

Helper functions for the spectral and time-frequency notebooks.

    >>> YOU DO NOT NEED TO EDIT (OR EVEN READ) THIS FILE. <<<

The notebooks import it with `from tf_tools import *`. Everything is
commented, so you are welcome to look inside if you are curious.

Why simulated EEG?
------------------
With real EEG we never know what the brain "really" did. With simulated EEG
we do, because we made it ourselves. So every figure can show the ground
truth (white crosses in time-frequency maps, green dashed lines elsewhere)
next to what the analysis made of it.

How the fake EEG is built
-------------------------
1. Background EEG: random "coloured" noise. Its power falls off as
   1 / frequency^exponent, like real EEG (exponent around 1-2).
2. On top of that we add oscillations ("components"): a sine wave of a
   given frequency whose size follows a smooth envelope over time, for
   example a short burst, a sustained oscillation, or a drop in ongoing
   alpha.
3. A component is either PHASE-LOCKED (starts at the same point of its cycle
   on every trial) or NOT (random starting phase on every trial).

Time is always in SECONDS. Time 0 is the stimulus.
"""

import numpy as np
from scipy import signal
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

SRATE = 500          # samples per second, used everywhere unless stated

# Colours used in every notebook, so the figures always "read" the same way
TRUE_COLOR = "green"           # the truth (dashed line)
YOUR_COLOR = "black"           # the result of YOUR settings
REFERENCE_COLOR = "tab:blue"   # the reference result you compare against
BASELINE_COLOR = "gold"        # the baseline window
TF_CMAP = "RdBu_r"             # red = more power, blue = less power

plt.rcParams.update({"figure.dpi": 100, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})


def warn(message):
    """Print a warning line that stands out in the output."""
    print("WARNING: " + message)


# =====================================================================
# 1. Building blocks of the simulation
# =====================================================================
def colored_noise(n_samples, exponent=1.5, amplitude_uv=1.0, rng=None,
                  pivot_hz=None, srate=SRATE):
    """Random noise whose power falls off as 1 / frequency^exponent.

    exponent     : 0 = white noise, 1 = "pink", 2 = "brown". Real EEG ~1-2.
    amplitude_uv : without pivot_hz: the standard deviation of the result.
                   with pivot_hz   : a scale factor (the "offset").
    pivot_hz     : None = scale the result to a fixed standard deviation.
                   A number = keep the power AT THIS FREQUENCY the same for
                   every exponent. Changing the exponent then ROTATES the
                   spectrum around the pivot (more power below it, less
                   above it, or the other way round).
    """
    if rng is None:
        rng = np.random.default_rng()
    spectrum = np.fft.rfft(rng.standard_normal(n_samples))
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / srate)
    freqs = np.maximum(freqs, 1.0)          # flat below 1 Hz (no huge DC)
    if pivot_hz is None:
        spectrum = spectrum * freqs ** (-exponent / 2)
        noise = np.fft.irfft(spectrum, n=n_samples)
        noise = noise - noise.mean()
        return noise / noise.std() * amplitude_uv
    spectrum = spectrum * (freqs / pivot_hz) ** (-exponent / 2)
    noise = np.fft.irfft(spectrum, n=n_samples)
    return (noise - noise.mean()) * amplitude_uv


def make_envelope(times, center_s=None, width_s=None, start_s=None,
                  end_s=None, ramp_s=0.05):
    """The size of an oscillation over time (between 0 and 1).

    Either a Gaussian bump:
        center_s : time of the peak (s)
        width_s  : standard deviation of the bump (s)
    or a plateau that switches on and off smoothly:
        start_s, end_s : when it is fully on (s)
        ramp_s         : duration of the smooth switch-on / switch-off (s)
    """
    if center_s is not None:
        return np.exp(-0.5 * ((times - center_s) / width_s) ** 2)
    envelope = np.zeros(len(times))
    envelope[(times >= start_s) & (times <= end_s)] = 1.0
    rising = (times >= start_s - ramp_s) & (times < start_s)
    envelope[rising] = 0.5 - 0.5 * np.cos(np.pi * (times[rising] - start_s + ramp_s) / ramp_s)
    falling = (times > end_s) & (times <= end_s + ramp_s)
    envelope[falling] = 0.5 + 0.5 * np.cos(np.pi * (times[falling] - end_s) / ramp_s)
    return envelope


def component_time(component):
    """The 'centre' time of a component (used for the ground-truth crosses)."""
    if "center_s" in component:
        return component["center_s"]
    return (component["start_s"] + component["end_s"]) / 2


def component_freq(component):
    """The frequency of a component (middle of the range if it is jittered)."""
    freq = component["freq_hz"]
    return float(np.mean(freq)) if np.ndim(freq) else float(freq)


def simulate_trials(n_trials, times, components, noise_uv=1.0,
                    noise_exponent=1.5, seed=0, srate=SRATE):
    """Simulate many trials of one electrode.

    times      : time of every sample in a trial (s)
    components : list of dictionaries, one per oscillation, e.g.
        {"freq_hz": 10, "amplitude_uv": 1.0, "center_s": 0.5, "width_s": 0.1,
         "phase_locked": False}
      Keys:
        freq_hz        : frequency, or a (low, high) range: a random
                         frequency in that range on every trial
        amplitude_uv   : peak amplitude
        center_s + width_s, or start_s + end_s (+ ramp_s): the envelope
        phase_locked   : True = same phase on every trial (shows in the ERP)
                         False = random phase on every trial (default)
        phase_deg      : the phase at the centre/start time if phase-locked
        latency_jitter_s : standard deviation of a random shift in time,
                           different on every trial (default 0)
        kind           : "burst" (default) = the oscillation appears
                         "suppression" = an ongoing oscillation that is
                         present all the time DROPS during the envelope
        depth          : for "suppression": how much it drops (0-1)
    noise_uv       : standard deviation of the background noise
    noise_exponent : 1/f exponent of the background noise
    seed           : same number = same random data every time

    Returns
      trials : array, trials x time points (µV)
      truth  : list of (time_s, freq_hz) of every component, for plotting
    """
    rng = np.random.default_rng(seed)
    n_times = len(times)
    trials = np.zeros((n_trials, n_times))
    for trial in range(n_trials):
        trials[trial] = colored_noise(n_times, noise_exponent, noise_uv, rng, srate=srate)
        for comp in components:
            trials[trial] += _one_component(times, comp, rng)
    truth = [(component_time(c), component_freq(c)) for c in components]
    return trials, truth


def _one_component(times, comp, rng):
    """One trial of one oscillatory component (see simulate_trials)."""
    freq = comp["freq_hz"]
    if np.ndim(freq):                                   # jittered frequency
        freq = rng.uniform(freq[0], freq[1])
    shift = rng.normal(0, comp.get("latency_jitter_s", 0.0))
    if comp.get("phase_locked", False):
        phase = np.deg2rad(comp.get("phase_deg", 0.0))
    else:
        phase = rng.uniform(-np.pi, np.pi)
    reference_time = component_time(comp) + shift if "center_s" in comp else comp["start_s"] + shift

    if "center_s" in comp:
        envelope = make_envelope(times, center_s=comp["center_s"] + shift,
                                 width_s=comp["width_s"])
    else:
        envelope = make_envelope(times, start_s=comp["start_s"] + shift,
                                 end_s=comp["end_s"] + shift,
                                 ramp_s=comp.get("ramp_s", 0.05))
    wave = np.cos(2 * np.pi * freq * (times - reference_time) + phase)

    if comp.get("kind", "burst") == "suppression":
        envelope = 1.0 - comp.get("depth", 0.7) * envelope
    elif comp.get("kind", "burst") != "burst":
        raise ValueError('A component "kind" must be "burst" or "suppression".')
    return comp["amplitude_uv"] * envelope * wave


def component_waveforms(times, components, seed=0, trial=0, srate=SRATE):
    """Each component of ONE simulated trial on its own (no background noise).

    Uses the same random numbers as simulate_trials with the same seed, so the
    waveforms are exactly the ones hidden inside trials[trial].
    """
    rng = np.random.default_rng(seed)
    for _ in range(trial + 1):
        rng.standard_normal(len(times))                 # the noise of this trial
        waves = [_one_component(times, comp, rng) for comp in components]
    return waves


def component_label(component):
    """A short description of a component, e.g. '6 Hz burst at 0.30 s'."""
    freq = component["freq_hz"]
    freq_text = f"{freq[0]}-{freq[1]} Hz" if np.ndim(freq) else f"{freq:g} Hz"
    if component.get("kind", "burst") == "suppression":
        return f"{freq_text} drop, {component['start_s']:g}-{component['end_s']:g} s"
    if "center_s" in component:
        return f"{freq_text} burst at {component['center_s']:.2f} s"
    return f"{freq_text}, {component['start_s']:g}-{component['end_s']:g} s"


def plot_simulated_trial(ax, times, components, trials, seed, trial=0, xlim=(-0.5, 1.0),
                         title="What is hidden in one trial"):
    """Stack the components of one trial (top rows) above the trial itself (bottom row).

    All rows share the same µV scale, so you can see how big each component is
    compared with the background EEG.
    """
    waves = component_waveforms(times, components, seed, trial)
    show = (times >= xlim[0]) & (times <= xlim[1])
    noisy = trials[trial][show]
    biggest = np.abs(np.array(waves)[:, show]).max()
    gap = 2.4 * biggest                                  # space between component rows
    offset, ticks, labels = 0.0, [], []
    ax.plot(times[show], noisy, color=YOUR_COLOR, linewidth=0.8)
    ticks.append(offset)
    labels.append("one trial\n(everything +\nbackground EEG)")
    offset = np.abs(noisy).max() + 0.2 * biggest       # first component row just above the trial
    for comp, wave in zip(components, waves):
        offset += gap / 2 if len(ticks) == 1 else gap
        ax.plot(times[show], wave[show] + offset, color=TRUE_COLOR, linewidth=1.2)
        ticks.append(offset)
        labels.append(component_label(comp))
    # a 10 µV scale bar at the right-hand edge
    bar_x = xlim[1] + 0.01 * (xlim[1] - xlim[0])
    ax.plot([bar_x, bar_x], [ticks[1] - 5, ticks[1] + 5], color="gray", linewidth=3, clip_on=False)
    ax.text(bar_x + 0.01 * (xlim[1] - xlim[0]), ticks[1], "10 µV", va="center", fontsize=9,
            color="gray")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlim(xlim)
    ax.set_xlabel("Time (s)   (0 = stimulus)")
    ax.set_title(title + "  (all rows on the same µV scale)", loc="left")


def crop(data, times, tmin_s, tmax_s):
    """Keep only the time points between tmin_s and tmax_s (last axis)."""
    keep = (times >= tmin_s - 1e-9) & (times <= tmax_s + 1e-9)
    return data[..., keep], times[keep]


# =====================================================================
# 2. Fourier helpers
# =====================================================================
def amplitude_spectrum(x, srate=SRATE, nfft=None):
    """Amplitude of every frequency in x (one signal).

    nfft : length of the FFT. Longer than x = zero-padding.
    The scaling makes a sine of amplitude A show up as a peak of height A
    (if it falls exactly on a frequency bin).
    Returns (frequencies in Hz, amplitudes).
    """
    n = len(x) if nfft is None else int(nfft)
    freqs = np.fft.rfftfreq(n, d=1.0 / srate)
    if np.iscomplexobj(x):                   # complex signal (e.g. a wavelet):
        spectrum = np.fft.fft(x, n=n)[:len(freqs)]   # keep the positive frequencies
    else:
        spectrum = np.fft.rfft(x, n=n)
    amplitudes = np.abs(spectrum) * 2 / len(x)
    return freqs, amplitudes


# =====================================================================
# 3. Wavelets
# =====================================================================
def make_freqs(freq_min_hz, freq_max_hz, n_freqs, spacing="log"):
    """The frequencies of a time-frequency analysis.

    spacing : "log"    = equal steps on a logarithmic axis (more frequencies
                         at the low end)
              "linear" = equal steps in Hz
    """
    if not 0 < freq_min_hz < freq_max_hz:
        raise ValueError(f"The frequency range must go from a positive minimum "
                         f"to a larger maximum (you asked for {freq_min_hz} "
                         f"to {freq_max_hz} Hz).")
    if int(n_freqs) < 2:
        raise ValueError("Use at least 2 frequencies.")
    if spacing == "log":
        return np.logspace(np.log10(freq_min_hz), np.log10(freq_max_hz), int(n_freqs))
    if spacing == "linear":
        return np.linspace(freq_min_hz, freq_max_hz, int(n_freqs))
    raise ValueError('spacing must be "log" or "linear".')


def cycles_for(freqs, n_cycles, variable_range=(3, 10)):
    """Number of wavelet cycles at every frequency.

    n_cycles : a number      = the same number of cycles at every frequency
               "variable"    = from variable_range[0] cycles at the lowest
                               frequency to variable_range[1] at the highest,
                               increasing log-linearly with frequency
    """
    freqs = np.asarray(freqs, dtype=float)
    if isinstance(n_cycles, str):
        if n_cycles != "variable":
            raise ValueError('The number of cycles must be a number or "variable".')
        low, high = variable_range
        if not 0 < low <= high:
            raise ValueError("variable_range must be (smallest, largest) with "
                             "0 < smallest <= largest.")
        if freqs[-1] == freqs[0]:
            return np.full(len(freqs), float(low))
        position = (np.log(freqs) - np.log(freqs[0])) / (np.log(freqs[-1]) - np.log(freqs[0]))
        return np.exp(np.log(low) + position * (np.log(high) - np.log(low)))
    if np.ndim(n_cycles) == 0:
        if n_cycles <= 0:
            raise ValueError("The number of cycles must be larger than 0.")
        return np.full(len(freqs), float(n_cycles))
    return np.asarray(n_cycles, dtype=float)


def wavelet_sd(freq_hz, n_cycles):
    """Standard deviation (s) of the Gaussian envelope of a Morlet wavelet."""
    return n_cycles / (2 * np.pi * freq_hz)


def morlet_wavelet(freq_hz, n_cycles, srate=SRATE, half_length_s=None):
    """A complex Morlet wavelet: a complex sine wave inside a Gaussian.

    half_length_s : the wavelet runs from -half_length_s to +half_length_s.
                    None = long enough for the Gaussian to reach ~0 at the
                    edges (5 standard deviations).
    Scaled so that a sine wave of amplitude A at freq_hz gives an
    amplitude envelope of A after convolution.
    Returns (wavelet_times in s, wavelet).
    """
    sd = wavelet_sd(freq_hz, n_cycles)
    if half_length_s is None:
        half_length_s = 5 * sd
    n_half = int(round(half_length_s * srate))          # samples on each side of 0
    wavelet_times = np.arange(-n_half, n_half + 1) / srate
    gaussian = np.exp(-0.5 * (wavelet_times / sd) ** 2)
    wavelet = np.exp(2j * np.pi * freq_hz * wavelet_times) * gaussian
    return wavelet_times, wavelet / (gaussian.sum() / 2)


def wavelet_tf(data, freqs, n_cycles, srate=SRATE, half_length_s=None,
               output="power", average=True):
    """Time-frequency decomposition by convolution with complex Morlet wavelets.

    data     : one signal, or trials x time
    freqs    : frequencies (Hz)
    n_cycles : one number, or one number per frequency (see cycles_for)
    half_length_s : length of every wavelet (see morlet_wavelet)
    output   : "power"   = squared amplitude (µV²)
               "complex" = the complex convolution result (for phase)
    average  : for "power": True = average over trials

    Returns an array of shape (frequencies x time), or
    (trials x frequencies x time) if not averaged / complex.
    """
    data = np.atleast_2d(np.asarray(data, dtype=float))
    cycles = cycles_for(freqs, n_cycles)
    if output not in ("power", "complex"):
        raise ValueError('output must be "power" or "complex".')
    shape = (data.shape[0], len(freqs), data.shape[1])
    result = np.zeros(shape, dtype=complex if output == "complex" else float)
    for i, (freq, n_cyc) in enumerate(zip(freqs, cycles)):
        _, wavelet = morlet_wavelet(freq, n_cyc, srate, half_length_s)
        convolved = signal.fftconvolve(data, wavelet[np.newaxis, :], mode="same", axes=-1)
        if output == "complex":
            result[:, i, :] = convolved
        else:
            result[:, i, :] = np.abs(convolved) ** 2
    if output == "power" and average:
        result = result.mean(axis=0)
    return result


def _fwhm(x, y):
    """Full width at half maximum of a single-peaked curve y(x)."""
    y = y / y.max()
    above = np.where(y >= 0.5)[0]
    first, last = above[0], above[-1]
    # linear interpolation at both crossings
    if first > 0:
        left = np.interp(0.5, [y[first - 1], y[first]], [x[first - 1], x[first]])
    else:
        left = x[first]
    if last < len(y) - 1:
        right = np.interp(0.5, [y[last + 1], y[last]], [x[last + 1], x[last]])
    else:
        right = x[last]
    return right - left


def wavelet_fwhm(freq_hz, n_cycles, srate=SRATE):
    """How much a wavelet smooths in time and in frequency.

    Returns (temporal FWHM in s, spectral FWHM in Hz): the full width at half
    maximum of the wavelet's amplitude envelope (time) and of its amplitude
    spectrum (frequency). Smaller = more precise.
    """
    wavelet_times, wavelet = morlet_wavelet(freq_hz, n_cycles, srate,
                                            half_length_s=max(4.0, 6 * wavelet_sd(freq_hz, n_cycles)))
    temporal = _fwhm(wavelet_times, np.abs(wavelet))
    nfft = max(len(wavelet), 20 * srate)                 # fine frequency grid
    freqs = np.fft.fftfreq(nfft, d=1.0 / srate)
    spectrum = np.abs(np.fft.fft(wavelet, nfft))
    order = np.argsort(freqs)
    spectral = _fwhm(freqs[order], spectrum[order])
    return temporal, spectral


# =====================================================================
# 4. Baseline normalisation
# =====================================================================
NORM_LABELS = {"none": "Power (µV²)", "log10": "log10 power",
               "subtract": "Power − baseline (µV²)", "db": "Power (dB)",
               "percent": "Change (%)", "ratio": "Power / baseline",
               "zscore": "z-score"}


def baseline_normalize(power, times, baseline_s, method="db"):
    """Express power relative to a baseline window, separately per frequency.

    power      : frequencies x time (or anything x time)
    baseline_s : (start, end) of the baseline window in s
    method     : "none"     raw power
                 "log10"    log10 of raw power (no baseline)
                 "subtract" power minus baseline power
                 "db"       10 * log10(power / baseline)   (decibels)
                 "percent"  100 * (power - baseline) / baseline
                 "ratio"    power / baseline
                 "zscore"   (power - baseline mean) / baseline std over time
    """
    start, end = baseline_s
    if start >= end:
        raise ValueError(f"The baseline window starts at {start} s and ends at "
                         f"{end} s. The start must come BEFORE the end.")
    inside = (times >= start) & (times <= end)
    if not inside.any():
        raise ValueError(f"The baseline window ({start} to {end} s) is outside the "
                         f"data ({times[0]:.2f} to {times[-1]:.2f} s).")
    base = power[..., inside].mean(axis=-1, keepdims=True)
    if method == "none":
        return power.copy()
    if method == "log10":
        return np.log10(power)
    if method == "subtract":
        return power - base
    if method == "db":
        return 10 * np.log10(power / base)
    if method == "percent":
        return 100 * (power - base) / base
    if method == "ratio":
        return power / base
    if method == "zscore":
        return (power - base) / power[..., inside].std(axis=-1, keepdims=True)
    raise ValueError(f'Unknown method "{method}". Use one of: ' + ", ".join(NORM_LABELS))


# =====================================================================
# 5. Plotting
# =====================================================================
NICE_FREQ_TICKS = [2, 3, 4, 6, 8, 10, 13, 16, 20, 30, 40, 60, 80, 100, 150, 200]


def plot_tf(ax, times, freqs, tf_map, title="", vlim=None, log_freq=True,
            cbar_label="Power (dB)", cmap=TF_CMAP, colorbar=True, vmin=None):
    """Draw a time-frequency map with pcolormesh.

    pcolormesh puts every row at its true frequency, even when the
    frequencies are not equally spaced.
    vlim : colour limits are -vlim to +vlim (None = largest absolute value)
    vmin : give a number (e.g. 0 for raw power) to use vmin to vlim instead
    """
    if vlim is None:
        vlim = np.nanmax(np.abs(tf_map))
    if vmin is None:
        vmin = -vlim
    mesh = ax.pcolormesh(times, freqs, tf_map, cmap=cmap, vmin=vmin, vmax=vlim,
                         shading="nearest")
    if log_freq:
        set_log_freq_axis(ax, freqs)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title, loc="left")
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    if colorbar:
        plt.colorbar(mesh, ax=ax, label=cbar_label, pad=0.02)
    return mesh


def set_log_freq_axis(ax, freqs, axis="y"):
    """Logarithmic frequency axis with readable tick labels (axis = "y" or "x")."""
    ticks = [t for t in NICE_FREQ_TICKS if min(freqs) <= t <= max(freqs)]
    if axis == "y":
        ax.set_yscale("log")
        which = ax.yaxis
    else:
        ax.set_xscale("log")
        which = ax.xaxis
    which.set_major_locator(FixedLocator(ticks))
    which.set_minor_locator(NullLocator())
    which.set_major_formatter(ScalarFormatter())


def mark_truth(ax, truth, label="true event"):
    """White crosses (with a dark outline) at the true (time, frequency) points."""
    outline = [path_effects.Stroke(linewidth=4, foreground="black"), path_effects.Normal()]
    for i, (time_s, freq_hz) in enumerate(truth):
        line, = ax.plot(time_s, freq_hz, "x", color="white", markersize=11,
                        markeredgewidth=2.5, label=label if i == 0 else None)
        line.set_path_effects(outline)


def mark_baseline(ax, baseline_s):
    """Shade the baseline window in gold."""
    ax.axvspan(baseline_s[0], baseline_s[1], color=BASELINE_COLOR, alpha=0.3,
               label="baseline window")


# =====================================================================
# 6. Filters, short-time FFT and multitaper (modules C and D)
# =====================================================================
def design_bandpass(low_hz, high_hz, transition_frac=0.2, order_cycles=3, srate=SRATE):
    """A band-pass FIR filter kernel made with least squares (scipy firls).

    low_hz, high_hz : the pass-band (Hz)
    transition_frac : width of the transition zones, as a fraction of the
                      band edges (0.2 = the gain goes from 0 to 1 between
                      0.8 * low_hz and low_hz, and back between high_hz and
                      1.2 * high_hz)
    order_cycles    : kernel length, in cycles of the lower band edge
    Returns (kernel, ideal), where ideal = (frequencies, gains) is the
    response we asked for.
    """
    nyquist = srate / 2
    if not 0 < low_hz < high_hz:
        raise ValueError(f"The band must go from a positive low edge to a higher high edge "
                         f"(you asked for {low_hz} to {high_hz} Hz).")
    if high_hz * (1 + transition_frac) >= nyquist:
        raise ValueError(f"The upper transition zone ends at {high_hz * (1 + transition_frac):.1f} Hz, "
                         f"above half the sampling rate ({nyquist:g} Hz).")
    n_taps = int(round(order_cycles * srate / low_hz))
    n_taps += 1 - n_taps % 2                        # firls needs an odd number of taps
    ideal_freqs = [0, low_hz * (1 - transition_frac), low_hz, high_hz,
                   high_hz * (1 + transition_frac), nyquist]
    ideal_gains = [0, 0, 1, 1, 0, 0]
    kernel = signal.firls(n_taps, ideal_freqs, ideal_gains, fs=srate)
    return kernel, (np.array(ideal_freqs), np.array(ideal_gains, dtype=float))


def filter_response(kernel, srate=SRATE, n_points=4096):
    """Gain of a filter kernel at every frequency. Returns (freqs_hz, gain)."""
    freqs, response = signal.freqz(kernel, worN=n_points, fs=srate)
    return freqs, np.abs(response)


def filter_sse(kernel, ideal, srate=SRATE):
    """How far the real filter is from the one we asked for: the sum of
    squared differences between ideal and real gain at the band edges.
    Values above about 1 mean a bad filter."""
    freqs, gain = filter_response(kernel, srate)
    ideal_freqs, ideal_gains = ideal
    real = np.interp(ideal_freqs, freqs, gain)
    return float(np.sum((ideal_gains - real) ** 2))


def zero_phase_filter(data, kernel):
    """Filter forwards and backwards (no time shift), along the last axis."""
    return signal.filtfilt(kernel, 1.0, data, axis=-1, padlen=min(3 * len(kernel), data.shape[-1] - 1))


def stfft(data, times, window_s, overlap_percent=75, taper="hann", time_bandwidth=2, srate=SRATE):
    """Short-time FFT power, averaged over trials.

    The data are cut into windows of window_s seconds (overlapping by
    overlap_percent), each window is multiplied by a taper and Fourier
    transformed.
    taper : "rectangular", "hann", "hamming" or "multitaper" (average over
            several DPSS tapers; time_bandwidth sets how many: 2*TW - 1)
    Returns (freqs_hz, window_centre_times_s, power: frequencies x windows).
    The power is in arbitrary units (scaled by the taper's energy), so
    compare it with itself, e.g. in dB relative to a baseline.
    """
    data = np.atleast_2d(np.asarray(data, dtype=float))
    n_window = int(round(window_s * srate))
    if n_window < 4 or n_window > data.shape[-1]:
        raise ValueError(f"A window of {window_s} s does not fit in the data.")
    step = max(1, int(round(n_window * (1 - overlap_percent / 100))))
    if taper == "multitaper":
        tapers = signal.windows.dpss(n_window, time_bandwidth, Kmax=max(1, int(2 * time_bandwidth - 1)))
    elif taper == "rectangular":
        tapers = np.ones((1, n_window))
    elif taper in ("hann", "hamming"):
        tapers = signal.get_window(taper, n_window)[np.newaxis, :]
    else:
        raise ValueError('taper must be "rectangular", "hann", "hamming" or "multitaper".')
    starts = np.arange(0, data.shape[-1] - n_window + 1, step)
    freqs = np.fft.rfftfreq(n_window, d=1.0 / srate)
    power = np.zeros((len(freqs), len(starts)))
    for k, start in enumerate(starts):
        segment = data[:, start:start + n_window]
        for one_taper in tapers:
            spectrum = np.fft.rfft(segment * one_taper, axis=-1)
            power[:, k] += (np.abs(spectrum) ** 2).mean(axis=0) / np.sum(one_taper ** 2)
    power /= len(tapers)
    centres = times[starts + n_window // 2]
    return freqs, centres, power
