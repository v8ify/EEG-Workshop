"""
stats_tools.py
==============

Helper functions for the statistics notebooks.

    >>> YOU DO NOT NEED TO EDIT (OR EVEN READ) THIS FILE. <<<

The notebooks import it with `from stats_tools import *`. Everything is
commented, so you are welcome to look inside if you are curious.

Why simulated data?
-------------------
A statistical test can be right or wrong, but with real data we never know
which. With simulated data we know the truth (is there really an effect?),
so we can count how often an analysis choice gives the right answer.

Most notebooks use very simple simulated data written out inside the
notebook itself. This file holds the colours, the bar chart and tests used
by notebooks 05-07, and the tools for notebook 02,
whose time-frequency maps are simulated directly (a smooth random map per
subject, plus "blobs" where the brain really responds) instead of being
computed from EEG with wavelets as in Part 2.
"""

import numpy as np
from scipy import ndimage, stats
import matplotlib.pyplot as plt

TRUE_COLOR = "green"          # the truth
YOUR_COLOR = "black"          # the result of YOUR choice
SITUATION_COLORS = ["tab:purple", "tab:orange", "tab:cyan"]

plt.rcParams.update({"figure.dpi": 100, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})


# =====================================================================
# 1. Simulated time-frequency maps
# =====================================================================
def tf_axes(n_freqs=20, n_times=40):
    """Frequencies (Hz) and times (s) of a small time-frequency map."""
    return np.linspace(2, 40, n_freqs), np.linspace(-0.2, 1.0, n_times)


def blob(freqs, times, freq_hz, time_s, freq_width_hz, time_width_s, amplitude):
    """A smooth 'blob' of activity in a time-frequency map (frequencies x times)."""
    f = np.exp(-0.5 * ((freqs - freq_hz) / freq_width_hz) ** 2)[:, np.newaxis]
    t = np.exp(-0.5 * ((times - time_s) / time_width_s) ** 2)[np.newaxis, :]
    return amplitude * f * t


def smooth_noise(shape, rng, smoothness=(1.5, 2.0)):
    """Random maps (... x frequencies x times) that are smooth, like real
    time-frequency maps (neighbouring pixels are similar). SD = 1."""
    noise = rng.standard_normal(shape)
    sigma = (0,) * (len(shape) - 2) + tuple(smoothness)
    noise = ndimage.gaussian_filter(noise, sigma=sigma)
    return noise / noise.std()


def simulate_subjects(n_subjects, freqs, times, mean_map, rng, noise=1.0, subject_variability=0.3):
    """Maps for n_subjects (subjects x frequencies x times): the true mean
    map, scaled a little differently for every subject, plus smooth noise."""
    scale = 1 + subject_variability * rng.standard_normal((n_subjects, 1, 1))
    return scale * mean_map + noise * smooth_noise((n_subjects, len(freqs), len(times)), rng)


# =====================================================================
# 2. Tests and multiple-comparison corrections (subjects x pixels)
# =====================================================================
def paired_t(differences):
    """t-value and two-sided p-value of every pixel (differences: subjects x ...)."""
    result = stats.ttest_1samp(differences, 0, axis=0)
    return result.statistic, result.pvalue


def fdr_threshold(p_values, q=0.05):
    """Benjamini-Hochberg false discovery rate: the largest p-value that
    is still called significant (0 if none)."""
    p_sorted = np.sort(p_values.ravel())
    m = len(p_sorted)
    below = p_sorted <= q * np.arange(1, m + 1) / m
    return p_sorted[below].max() if below.any() else 0.0


def clusters(mask):
    """Label connected groups of True pixels. Returns (labels, number)."""
    return ndimage.label(mask)


def cluster_masses(t_map, mask):
    """Sum of |t| inside every cluster of the mask."""
    labels, n = clusters(mask)
    return [np.abs(t_map[labels == k]).sum() for k in range(1, n + 1)], labels


def significant_pixels(differences, correction, alpha=0.05, n_permutations=1000,
                       cluster_threshold=0.05, rng=None):
    """Which pixels are significant (True/False map), with one correction.

    differences : subjects x frequencies x times (condition A minus B)
    correction  : "none", "Bonferroni", "FDR", "max-pixel" or "cluster"

    "max-pixel" and "cluster" use a permutation test: the sign of each
    subject's difference is flipped at random, which is what the data would
    look like if there were no effect.
    """
    if correction not in ("none", "Bonferroni", "FDR", "max-pixel", "cluster"):
        raise ValueError('correction must be "none", "Bonferroni", "FDR", "max-pixel" or "cluster"')
    t_map, p_map = paired_t(differences)
    if correction == "none":
        return p_map < alpha, {"p threshold": alpha}
    if correction == "Bonferroni":
        threshold = alpha / p_map.size
        return p_map < threshold, {"p threshold": threshold}
    if correction == "FDR":
        threshold = fdr_threshold(p_map, alpha)
        return p_map <= threshold if threshold > 0 else np.zeros_like(p_map, bool), {"p threshold": threshold}

    if rng is None:
        rng = np.random.default_rng(0)
    n_subjects = differences.shape[0]
    t_critical = stats.t.ppf(1 - cluster_threshold / 2, n_subjects - 1)
    null_max = []
    for _ in range(n_permutations):
        flips = rng.choice([-1, 1], size=(n_subjects, 1, 1))
        t_perm, _ = paired_t(differences * flips)
        if correction == "max-pixel":
            null_max.append(np.abs(t_perm).max())
        elif correction == "cluster":
            masses, _ = cluster_masses(t_perm, np.abs(t_perm) > t_critical)
            null_max.append(max(masses) if masses else 0.0)
    limit = np.percentile(null_max, 100 * (1 - alpha))
    if correction == "max-pixel":
        return np.abs(t_map) > limit, {"|t| threshold": limit}
    if correction == "cluster":
        masses, labels = cluster_masses(t_map, np.abs(t_map) > t_critical)
        keep = np.zeros_like(t_map, bool)
        for k, mass in enumerate(masses, start=1):
            if mass > limit:
                keep |= labels == k
        return keep, {"cluster mass threshold": limit}
    raise ValueError('correction must be "none", "Bonferroni", "FDR", "max-pixel" or "cluster"')


# =====================================================================
# 3. Tests for the brain-behaviour notebooks (05-07)
# =====================================================================
def regression_p_values(y, predictors):
    """Multiple regression of y on several predictors at once.

    predictors : a list of 1-D arrays (one per predictor)
    Returns one p-value per predictor: is it related to y, beyond what the
    OTHER predictors already explain?
    """
    X = np.column_stack([np.ones(len(y))] + list(predictors))
    weights, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ weights
    dof = len(y) - X.shape[1]
    variance = residuals @ residuals / dof
    standard_errors = np.sqrt(np.diag(variance * np.linalg.inv(X.T @ X)))
    t_values = weights / standard_errors
    return 2 * stats.t.sf(np.abs(t_values), dof)[1:]        # skip the intercept


def compare_correlations(r1, n1, r2, n2):
    """p-value of a direct test of whether two correlations (from independent
    data sets with n1 and n2 values) differ (Fisher z-test)."""
    z = (np.arctanh(r1) - np.arctanh(r2)) / np.sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
    return 2 * stats.norm.sf(abs(z))


# =====================================================================
# 4. Plotting helpers
# =====================================================================
def rate_bars(ax, labels, rates, effect_is_real, repeats_word="data sets", colors=None):
    """Bar chart of how often a test was significant (p < 0.05), with a short label on every bar.

    labels         : one name per bar
    rates          : % of repeats in which the test gave p < 0.05
    effect_is_real : one True/False per bar. True: there really is an effect, so
                     p < 0.05 means it was FOUND (should be close to 100 %).
                     False: there is no effect, so p < 0.05 is a FALSE ALARM
                     (should be about 5 %).
    """
    if colors is None:
        colors = SITUATION_COLORS * 3
    ax.bar(range(len(rates)), rates, color=colors[:len(rates)], width=0.6)
    ax.axhline(5, color="gray", linestyle="--", label="5 %")
    for x, (rate, real) in enumerate(zip(rates, effect_is_real)):
        if real:
            ok = rate >= 80
            text = f"{rate:.0f} % found\n{'OK' if ok else 'WRONG'}: should be ~100 %"
        else:
            ok = rate <= 10
            text = f"{rate:.0f} % false alarms\n{'OK' if ok else 'WRONG'}: should be ~5 %"
        ax.text(x, rate + 2, text, ha="center", fontsize=9, fontweight="bold", color=verdict_color(ok))
    ax.set_xticks(range(len(rates)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 120)
    ax.set_ylabel(f"% of {repeats_word} with p < 0.05")
    ax.legend(loc="upper left", fontsize=9)



def plot_tf(ax, freqs, times, tf_map, title="", vlim=None, cmap="RdBu_r", colorbar_label=None):
    """A time-frequency map (frequencies x times)."""
    if vlim is None:
        vlim = np.abs(tf_map).max()
    image = ax.pcolormesh(times, freqs, tf_map, cmap=cmap, vmin=-vlim, vmax=vlim, shading="auto")
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title, loc="left")
    if colorbar_label:
        plt.colorbar(image, ax=ax, label=colorbar_label)
    return image


def outline(ax, freqs, times, mask, color, linestyle="-", linewidth=2):
    """Draw the outline of a True/False map on a time-frequency plot."""
    if mask.any():
        ax.contour(times, freqs, mask.astype(float), levels=[0.5], colors=color,
                   linestyles=linestyle, linewidths=linewidth)


def verdict_color(correct):
    return TRUE_COLOR if correct else "red"
