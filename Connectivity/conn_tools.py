"""
conn_tools.py
=============

Helper functions for the connectivity notebooks.

    >>> YOU DO NOT NEED TO EDIT (OR EVEN READ) THIS FILE. <<<

The notebooks import it with `from conn_tools import *`. Everything is
commented, so you are welcome to look inside if you are curious.

Why simulated EEG?
------------------
With real EEG we never know which brain regions were really "talking" to
each other. With simulated EEG we DO know, because we built the
connections ourselves. So we can check whether a connectivity measure
finds the connections that exist, and only those.

How the fake EEG is built
-------------------------
1. Brain "sources": rhythmic activity around 10 Hz (alpha), whose size and
   timing wander randomly, as in real EEG.
2. Connections: one source can copy part of another source, with or
   without a delay.
3. Electrodes: each electrode picks up a mixture of nearby sources, plus
   background noise.

Time is in seconds everywhere.
"""

import numpy as np
from scipy import signal, stats
import matplotlib.pyplot as plt

SRATE = 250          # samples per second, used everywhere

# Colours used in every notebook, so the figures always "read" the same way
TRUE_COLOR = "green"          # the truth (dashed line, or green bars)
YOUR_COLOR = "black"          # the result of YOUR settings
SOURCE_COLOR = "tab:green"    # brain sources (what we cannot record)
SITE_COLORS = {"A": "tab:blue", "B": "tab:red", "C": "tab:green"}

plt.rcParams.update({"figure.dpi": 100, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})


# =====================================================================
# 1. Building blocks for simulated signals
# =====================================================================
def make_times(duration_s):
    """Time axis (s) for a recording of the given length."""
    return np.arange(int(duration_s * SRATE)) / SRATE


def pink_noise(n_samples, amplitude_uv, rng):
    """Random 'pink' background noise (power falls off as 1/frequency)."""
    spectrum = np.fft.rfft(rng.standard_normal(n_samples))
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / SRATE)
    spectrum = spectrum / np.sqrt(np.maximum(freqs, 1.0))
    noise = np.fft.irfft(spectrum, n=n_samples)
    noise = noise - noise.mean()
    return noise / noise.std() * amplitude_uv


def alpha_rhythm(n_samples, rng, freq_hz=10.0, bandwidth_hz=2.0):
    """A wandering 10 Hz rhythm: random noise kept only between
    freq - bandwidth/2 and freq + bandwidth/2. Its size and timing (phase)
    drift slowly and randomly. Standard deviation = 1."""
    white = rng.standard_normal(n_samples + 2 * SRATE)
    sos = signal.butter(4, [freq_hz - bandwidth_hz / 2, freq_hz + bandwidth_hz / 2],
                        "bandpass", fs=SRATE, output="sos")
    rhythm = signal.sosfiltfilt(sos, white)[SRATE:-SRATE]
    return rhythm / rhythm.std()


def resonant_noise(n_samples, rng, freq_hz=10.0, sharpness=0.95):
    """A 'broadband' rhythm with a peak near freq_hz, made by an
    autoregressive process (each sample depends on the two before it).
    Used for Granger prediction, which needs broadband signals.
    Standard deviation = 1."""
    a1 = 2 * sharpness * np.cos(2 * np.pi * freq_hz / SRATE)
    a2 = -sharpness ** 2
    x = signal.lfilter([1.0], [1.0, -a1, -a2], rng.standard_normal(n_samples + SRATE))[SRATE:]
    return x / x.std()


def _slow_noise(n_samples, rng, cutoff_hz):
    """Random noise that only changes slowly (below cutoff_hz). SD = 1."""
    sos = signal.butter(2, cutoff_hz, "lowpass", fs=SRATE, output="sos")
    pad = 4 * SRATE
    slow = signal.sosfiltfilt(sos, rng.standard_normal(n_samples + 2 * pad))[pad:-pad]
    return slow / slow.std()


def rhythm_phase(n_samples, rng, freq_hz=10.0, drift_hz=0.5):
    """The phase (timing) of a rhythm near freq_hz. Its exact frequency
    drifts slowly by about +/- drift_hz, as real alpha does."""
    frequency = freq_hz + drift_hz * _slow_noise(n_samples, rng, 1.0)
    return 2 * np.pi * np.cumsum(frequency) / SRATE


def rhythm_envelope(n_samples, rng, cutoff_hz=1.0):
    """The size of a rhythm over time: always positive, wandering slowly,
    average 1. Independent of the rhythm's timing."""
    envelope = np.exp(0.5 * _slow_noise(n_samples, rng, cutoff_hz))
    return envelope / envelope.mean()


def slow_random_angle(n_samples, rng, cutoff_hz=1.0):
    """A random angle (between -pi and pi) that wanders slowly over time.
    Added to a phase, it makes the phase difference between two sites
    drift, without changing their frequency."""
    sos = signal.butter(2, cutoff_hz, "lowpass", fs=SRATE, output="sos")
    pad = 4 * SRATE
    real = signal.sosfiltfilt(sos, rng.standard_normal(n_samples + 2 * pad))[pad:-pad]
    imag = signal.sosfiltfilt(sos, rng.standard_normal(n_samples + 2 * pad))[pad:-pad]
    return np.angle(real + 1j * imag)


def delay_signal(x, delay_s):
    """Shift a signal LATER in time by delay_s (the start is padded with
    the signal's own first values, so nothing jumps)."""
    shift = int(round(delay_s * SRATE))
    if shift <= 0:
        return x.copy()
    return np.concatenate([np.full(shift, x[0]), x[:-shift]])


def varying_delay_copy(x, mean_delay_s, wander_s, rng):
    """A copy of x whose delay is not fixed: it wanders slowly around
    mean_delay_s by about +/- wander_s (like a connection whose
    transmission time changes from moment to moment)."""
    n = len(x)
    delay_s = np.clip(mean_delay_s + wander_s * _slow_noise(n, rng, 0.5), 0, None)
    sample_times = np.arange(n) / SRATE - delay_s
    return np.interp(sample_times, np.arange(n) / SRATE, x)


def artifact_bursts(n_samples, rng, n_bursts=12, size_uv=300, duration_s=0.4):
    """Rare, very large bursts (e.g. movement) that hit the recording at
    random moments. Returns the bursts only (zero elsewhere)."""
    bursts = np.zeros(n_samples)
    width = int(duration_s * SRATE)
    window = np.hanning(width)
    for start in rng.integers(SRATE, n_samples - SRATE - width, size=n_bursts):
        bursts[start:start + width] += size_uv * window * rng.standard_normal(width).cumsum() / np.sqrt(width)
    return bursts


def ongoing_rhythms(n_trials, n_samples, rng, amplitude_uv=10.0):
    """One wandering 10 Hz rhythm per trial (trials x samples), with a
    random timing on every trial: NOT locked to the stimulus."""
    return np.array([amplitude_uv * rhythm_envelope(n_samples, rng) * np.cos(rhythm_phase(n_samples, rng))
                     for _ in range(n_trials)])


def evoked_burst(times, amplitude_uv, freq_hz=10.0, center_s=0.25, width_s=0.1, phase_rad=0.0,
                 shift_s=0.0):
    """A short 10 Hz response that is LOCKED to the stimulus: it has the
    same timing on every trial (shift_s moves it later)."""
    t = times - center_s - shift_s
    return amplitude_uv * np.exp(-0.5 * (t / width_s) ** 2) * np.cos(2 * np.pi * freq_hz * t + phase_rad)


def smooth_window(times, start_s, end_s, ramp_s=0.1):
    """0 outside [start_s, end_s], 1 inside, with smooth ramps."""
    rise = 0.5 * (1 + np.tanh((times - start_s) / (ramp_s / 3)))
    fall = 0.5 * (1 - np.tanh((times - end_s) / (ramp_s / 3)))
    return rise * fall


def phase_and_envelope(x):
    """Instantaneous phase and amplitude envelope of a narrowband signal."""
    analytic = signal.hilbert(x)
    return np.angle(analytic), np.abs(analytic)


# =====================================================================
# 2. Analysis: extracting phase and power at one frequency
# =====================================================================
def morlet_analytic(data, freq_hz, n_cycles=7):
    """Complex Morlet wavelet convolution at ONE frequency, along the last
    axis. Returns a complex signal: np.angle() gives the phase,
    np.abs()**2 gives the power."""
    sd_s = n_cycles / (2 * np.pi * freq_hz)
    wavelet_times = np.arange(-4 * sd_s, 4 * sd_s, 1 / SRATE)
    wavelet = (np.exp(2j * np.pi * freq_hz * wavelet_times)
               * np.exp(-wavelet_times ** 2 / (2 * sd_s ** 2)))
    wavelet = wavelet / np.abs(wavelet).sum()
    n_data = data.shape[-1]
    n_conv = n_data + len(wavelet) - 1
    result = np.fft.ifft(np.fft.fft(data, n_conv, axis=-1) * np.fft.fft(wavelet, n_conv), axis=-1)
    half = len(wavelet) // 2
    return result[..., half:half + n_data]


def drop_edges(x, seconds=1.0):
    """Remove the first and last `seconds` (where the wavelet hangs over
    the edge of the recording)."""
    n = int(seconds * SRATE)
    return x[..., n:-n]


# =====================================================================
# 3. Connectivity measures
# =====================================================================
def ispc(phase_differences, axis=-1):
    """Inter-site phase clustering (also called phase-locking value, PLV):
    how consistent the phase difference between two sites is.
    0 = no consistency, 1 = perfectly constant phase difference."""
    return np.abs(np.mean(np.exp(1j * phase_differences), axis=axis))


def mean_phase_difference(phase_differences, axis=-1):
    """The average phase difference (radians, between -pi and pi)."""
    return np.angle(np.mean(np.exp(1j * phase_differences), axis=axis))


def phase_lag_ms(angle_rad, freq_hz):
    """Convert a phase difference at one frequency into milliseconds."""
    return 1000 * angle_rad / (2 * np.pi * freq_hz)


def wpli(analytic_a, analytic_b, axis=-1):
    """Weighted phase-lag index: like ISPC, but it ignores phase differences
    of exactly 0 or 180 degrees. 0 = no lagged coupling, 1 = strong."""
    imaginary = np.imag(analytic_a * np.conj(analytic_b))
    return np.abs(np.mean(imaginary, axis=axis)) / np.mean(np.abs(imaginary), axis=axis)


def power_correlation(power_a, power_b, step=25, method="spearman"):
    """Correlation between the power time courses of two sites.
    method: "spearman" (works on ranks; robust to a few huge values) or
            "pearson"  (works on the values themselves).
    We only use every `step`-th sample (power changes slowly, so
    neighbouring samples carry almost the same information)."""
    if method == "spearman":
        return stats.spearmanr(power_a[::step], power_b[::step])[0]
    if method == "pearson":
        return stats.pearsonr(power_a[::step], power_b[::step])[0]
    raise ValueError('method must be "spearman" or "pearson"')


def match_by_power(power_1, power_2, tolerance=0.15):
    """Pair up trials of two conditions that have (almost) the same power.

    For every trial of condition 2, take the unused trial of condition 1
    whose power is closest (on a log scale); keep the pair only if the
    two differ by less than `tolerance` (0.15 = about 15 %).
    Returns the kept trial numbers of condition 1 and of condition 2.
    """
    log_1, log_2 = np.log(power_1), np.log(power_2)
    unused = set(range(len(power_1)))
    kept_1, kept_2 = [], []
    for j in np.argsort(log_2):
        if not unused:
            break
        candidates = np.array(sorted(unused))
        best = candidates[np.argmin(np.abs(log_1[candidates] - log_2[j]))]
        if abs(log_1[best] - log_2[j]) < tolerance:
            kept_1.append(best)
            kept_2.append(j)
            unused.remove(best)
    return np.array(kept_1, dtype=int), np.array(kept_2, dtype=int)


def chance_level(measure, signal_a, signal_b, rng, n_shifts=40, min_shift_s=5.0):
    """What a measure gives when the two signals are NOT connected.

    We slide signal_b by a random amount (at least min_shift_s, wrapping
    around the end), which breaks any real connection but keeps
    everything else about the signals. `measure(a, b)` is computed for
    each shift; the 95th percentile is returned. A result above this
    level is unlikely to happen by chance.
    """
    n = len(signal_b)
    lo = int(min_shift_s * SRATE)
    values = [measure(signal_a, np.roll(signal_b, rng.integers(lo, n - lo)))
              for _ in range(n_shifts)]
    return np.percentile(values, 95)


def granger(target, source, order, condition_on=None):
    """Granger prediction from `source` to `target`.

    Question: does the PAST of `source` improve the prediction of `target`,
    beyond what the target's own past (and the past of the signals in
    `condition_on`) already predicts?

    Returns ln(error without source / error with source).
    0 = the source adds nothing; larger = the source helps prediction.
    `order` is the number of past samples used.
    """
    others = [] if condition_on is None else list(condition_on)

    def prediction_error(predictors):
        n = len(target)
        rows = np.arange(order, n)
        columns = [np.ones(len(rows))]
        for series in predictors:
            for lag in range(1, order + 1):
                columns.append(series[rows - lag])
        design = np.column_stack(columns)
        coefficients, *_ = np.linalg.lstsq(design, target[rows], rcond=None)
        return np.var(target[rows] - design @ coefficients)

    without_source = prediction_error([target] + others)
    with_source = prediction_error([target] + others + [source])
    return np.log(without_source / with_source)


# =====================================================================
# 4. A toy head (reference and source-space notebooks)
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


def leadfield(source_xy, spread):
    """How strongly each electrode picks up a source at source_xy:
    1 right above it, falling off smoothly with distance."""
    gains = []
    for name in ELECTRODES:
        ex, ey = ELECTRODES[name]
        distance = np.hypot(ex - source_xy[0], ey - source_xy[1])
        gains.append(np.exp(-0.5 * (distance / spread) ** 2))
    return np.array(gains)


def source_grid(spacing=0.15, radius=0.75):
    """Candidate source positions on a regular grid inside the head."""
    coordinates = np.arange(-radius, radius + 1e-9, spacing)
    grid = [(x, y) for x in coordinates for y in coordinates if np.hypot(x, y) <= radius]
    return np.array(grid)


def leadfield_matrix(positions, spread=0.3):
    """Electrodes x sources: how strongly each electrode picks up each source."""
    return np.column_stack([leadfield(position, spread) for position in positions])


def minimum_norm(leadfields, data, regularization=0.1):
    """Estimate the activity at every candidate source from the electrode
    data (a 'minimum-norm' inverse: the smallest source activity that
    explains the data). regularization > 0 makes it robust to noise.
    Returns sources x time."""
    gram = leadfields @ leadfields.T
    lam = regularization * np.trace(gram) / len(gram)
    inverse = leadfields.T @ np.linalg.inv(gram + lam * np.eye(len(gram)))
    return inverse @ data


def laplacian(data, names, n_neighbours=4):
    """A simple surface Laplacian (the 'Hjorth' version): every electrode
    minus the average of its nearest neighbours. What is shared with the
    neighbours (including whatever the reference picks up) is removed,
    so the result does not depend on the reference."""
    positions = np.array([ELECTRODES[name] for name in names])
    result = np.zeros_like(data)
    for i in range(len(names)):
        distance = np.hypot(*(positions - positions[i]).T)
        neighbours = np.argsort(distance)[1:n_neighbours + 1]
        result[i] = data[i] - data[neighbours].mean(axis=0)
    return result


def rereference(data, names, reference):
    """Re-reference data (electrodes x time).

    reference : "infinity"        = the true voltages (impossible in a real
                                    recording; only a simulation has them)
                "average"         = mean of all electrodes
                "linked mastoids" = mean of M1 and M2
                "left mastoid"    = M1 only
                "laplacian"       = no reference: each electrode minus its
                                    neighbours (see laplacian())
                any electrode name, e.g. "Cz"
    """
    if reference == "infinity":
        return data.copy()
    if reference == "laplacian":
        return laplacian(data, names)
    if reference == "average":
        ref_signal = data.mean(axis=0, keepdims=True)
    elif reference == "linked mastoids":
        ref_signal = data[[names.index("M1"), names.index("M2")]].mean(axis=0, keepdims=True)
    elif reference == "left mastoid":
        ref_signal = data[[names.index("M1")]]
    elif reference in names:
        ref_signal = data[[names.index(reference)]]
    else:
        raise ValueError(f'Unknown reference "{reference}". Use "infinity", "average", "laplacian", '
                         f'"linked mastoids", "left mastoid" or an electrode name such as "Cz".')
    return data - ref_signal


# =====================================================================
# 5. Plotting helpers
# =====================================================================
def plot_phase_differences(ax, phase_differences, color=YOUR_COLOR, title="", n_bins=36):
    """Rose plot (circular histogram) of phase differences on a POLAR axis,
    with an arrow for the mean: its direction is the average phase
    difference, its length is the ISPC (0 to 1)."""
    counts, edges = np.histogram(np.angle(np.exp(1j * phase_differences)),
                                 bins=n_bins, range=(-np.pi, np.pi))
    proportion = counts / counts.sum()
    ax.bar(edges[:-1], proportion / proportion.max(), width=edges[1] - edges[0],
           align="edge", color=color, alpha=0.35, edgecolor="white")
    strength = ispc(phase_differences)
    angle = mean_phase_difference(phase_differences)
    ax.annotate("", xy=(angle, strength), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2.5))
    ax.set_ylim(0, 1)
    ax.set_yticks([0.5, 1.0])
    ax.set_yticklabels(["0.5", "1"], fontsize=8)
    ax.set_xticks(np.deg2rad([0, 90, 180, 270]))
    ax.set_xticklabels(["0°", "90°", "180°", "-90°"])
    ax.set_title(title, loc="left", pad=18)


def add_mean_arrow(ax, phase_differences, color, label=None, linestyle="-"):
    """Add only the mean arrow (direction = average phase difference,
    length = ISPC) to a polar axis."""
    strength = ispc(phase_differences)
    angle = mean_phase_difference(phase_differences)
    ax.annotate("", xy=(angle, strength), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=2.5, linestyle=linestyle))
    if label:
        ax.plot([], [], color=color, linestyle=linestyle, linewidth=2.5, label=label)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.5, 1.0])
    ax.set_yticklabels(["0.5", "1"], fontsize=8)


def stacked_traces(ax, times, traces, labels, colors, spacing=None, linewidth=1.2):
    """Plot several signals above each other (first one at the top)."""
    if spacing is None:
        spacing = 4 * np.max([np.std(t) for t in traces])
    for row, (trace, label, color) in enumerate(zip(traces, labels, colors)):
        ax.plot(times, trace - row * spacing, color=color, linewidth=linewidth)
        ax.text(times[0] - 0.01 * (times[-1] - times[0]), -row * spacing, label,
                ha="right", va="center", color=color, fontsize=10)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Time (s)")


def head_plot(ax, values, names, title, limits=(0, 1), cmap="viridis", seed=None):
    """Electrodes seen from above, coloured by a value (e.g. connectivity
    with a seed electrode)."""
    ax.add_patch(plt.Circle((0, 0), 0.85, fill=False, color="gray"))
    ax.plot([-0.1, 0, 0.1], [0.84, 0.97, 0.84], color="gray")           # nose
    xy = np.array([ELECTRODES[n] for n in names])
    dots = ax.scatter(xy[:, 0], xy[:, 1], c=values, cmap=cmap, s=420,
                      vmin=limits[0], vmax=limits[1], edgecolors="gray")
    for name, (x, y) in zip(names, xy):
        ax.text(x, y, name, ha="center", va="center", fontsize=7,
                color="white" if name != seed else "red", fontweight="bold" if name == seed else None)
    if seed is not None:
        sx, sy = ELECTRODES[seed]
        ax.scatter([sx], [sy], s=520, facecolors="none", edgecolors="red", linewidths=2.5)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.0, 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left")
    return dots
