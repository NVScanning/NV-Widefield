import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths


def multi_lorentzian(f, *params):
    """
    f: frequency array
    params: [A1, f1, g1, A2, f2, g2, ..., c0, c1]
        Ai: amplitude (negative for dip)
        fi: center frequency
        gi: HWHM (gamma)
        c0: baseline offset
        c1: baseline slope  (c0 + c1 * f)
    """
    n_peaks = (len(params) - 2) // 3
    c0 = params[-2]
    c1 = params[-1]

    y = c0 + c1 * f

    for i in range(n_peaks):
        A  = params[3*i]
        f0 = params[3*i + 1]
        g  = params[3*i + 2]
        y += A * g**2 / ((f - f0)**2 + g**2)

    return y

def guess_initial_params(freqs, vals, max_peaks=None):
    peaks, props = find_peaks(-vals, distance=5)

    if max_peaks is not None and len(peaks) > max_peaks:
        prominences = -vals[peaks]
        top_idx = np.argsort(prominences)[-max_peaks:]
        peaks = peaks[top_idx]
        peaks = peaks[np.argsort(peaks)]

    c0 = np.median(vals)   # offset
    c1 = 0.0                 # slope value 0

    init_params = []
    results_half = peak_widths(-vals, peaks, rel_height=0.5)
    widths = results_half[0]

    df = np.mean(np.diff(freqs))

    for i, p in enumerate(peaks):
        f0 = freqs[p]
        amp = vals[p] - c0
        w_idx = widths[i]
        fwhm = w_idx * df
        gamma = fwhm / 2.0 if fwhm > 0 else df*3
        init_params.extend([amp, f0, gamma])

    init_params.extend([c0, c1])
    return np.array(init_params), peaks

def fit_odmr_multi_lorentzian(freqs, R_vals, max_peaks=None):
    p0, peaks = guess_initial_params(freqs, R_vals, max_peaks=max_peaks)
    n_peaks = (len(p0) - 2) // 3

    lower = []
    upper = []
    for i in range(n_peaks):
        A0, f0, g0 = p0[3*i:3*i+3]
        lower += [A0*3, f0 - 0.02, 0]
        upper += [0,     f0 + 0.02, (freqs.max()-freqs.min())]

    # c0, c1 bounds
    c0, c1 = p0[-2], p0[-1]
    lower += [R_vals.min() - 1, -10]
    upper += [R_vals.max() + 1,  10]

    popt, pcov = curve_fit(
        multi_lorentzian,
        freqs,
        R_vals,
        p0=p0,
        bounds=(lower, upper),
        maxfev=10000
    )
    return popt, pcov, peaks

def analyze_data(freqs, counts, max_peaks=None):
    popt, pcov, peaks = fit_odmr_multi_lorentzian(freqs, counts, max_peaks=max_peaks)
    fitted_counts = multi_lorentzian(freqs / 10 ** 9, *popt)
    c0, c1 = popt[-2], popt[-1]
    baseline = c0 + c1 * freqs / 10 ** 9

    counts_norm = counts / baseline
    fitted_norm = fitted_counts / baseline

    return popt, pcov, counts_norm, fitted_norm, baseline


def get_dip_params(popt):
    # converts the fitted params from curvefit into clearly defined contrast, FWHM, and dip center(dip_freq) for each dip
    popt = np.asarray(popt)
    c0, c1 = popt[-2], popt[-1]

    contrasts = []
    dip_Freqs = []
    FWHMs = []

    n_dips = (len(popt) - 2) // 3
    dip_params = popt[:3 * n_dips].reshape(n_dips, 3)

    for A, f0, gamma in dip_params:
        baseline_at_f0 = c0 + c1 * f0

        # Contrast (fraction & percent)
        C_frac = abs(A) / baseline_at_f0  # normalized dip depth
        # C_percent = C_frac * 100.0

        FWHM = 2.0 * gamma  # same unit as freqs (GHz)

        contrasts.append(C_frac)
        FWHMs.append(FWHM)
        dip_Freqs.append(f0)
    return contrasts, FWHMs, dip_Freqs # prop, GHz, GHz


def print_dip_params(popt):
    # Prints FWHM, contrast for each dip
    # prints frequency delta for each adjacent pair of frequencies, and its equivalent B field
    # also returns the contrasts, FWHMs, and dip centers(dip_freqs)

    contrasts, FWHMs, dip_Freqs = get_dip_params(popt)

    # Print summary lines
    for (C, FWHM, freq) in zip(contrasts, FWHMs, dip_Freqs):
        # this tells us about T2 time (dephasing rate)
        print(f"At frequency {freq:.4f} GHz: FWHM = {FWHM * 1e3:.1f} MHz, Contrast = {C * 100:.3f}%")
    for i in range(len(dip_Freqs)-1):
        # this tells us abt magnetic field
        print(f"Frequency delta is {((dip_Freqs[i+1]-dip_Freqs[i])*1000):.3}MHz, equivalent to {(dip_Freqs[i+1]-dip_Freqs[i])/(2 * gamma_e):.3}T")
    return contrasts, FWHMs, dip_Freqs


def get_SNRs(baseline, counts, freqs, popt):
    # convert the fitted ODMR parameters to an SNR per-frequency

    # baseline is the linear fitted background term
    # counts is the brightness/coutns dependent on freqs
    # freqs is the frequency array in Hz (I think)
    # popt is the fitted parameters from curvefit

    noise_signal = counts - baseline
    c0, c1 = popt[-2], popt[-1]

    n_dips = (len(popt) - 2) // 3
    dip_params = popt[:3 * n_dips].reshape(n_dips, 3)
    off_mask = np.ones_like(freqs, dtype=bool)

    k_exclude = 2  # was previously 3.0
    for A, f0, gamma in dip_params:
        FWHM = 2.0 * gamma
        off_mask &= (np.abs(freqs - f0) > (k_exclude * FWHM))

    if np.count_nonzero(off_mask) < max(5, 0.1 * len(freqs)):

        raise ValueError(f"Off-resonance region too small. Decrease k_exclude or widen sweep range,{n_dips} dips fitted")

    sigma = np.std(noise_signal[off_mask], ddof=1)
    # print(f"sigma of background : {sigma:.3} kcps, which is ~{sigma / c0 * 100:.3}%")

    snrs = []
    for i, (A, f0, gamma) in enumerate(dip_params, start=1):
        signal = abs(A)

        snrs.append(signal / sigma)
    return snrs



def print_SNR(snrs, freqs):
    # prints the SNR for each dip
    # freqs in GHz

    snr = np.mean(snrs)
    for (freq, snr_val) in zip(freqs, snrs):
        print(f"At frequency {freq:.4f} GHz: snr = {snr_val:.3}")

    print(f"SNR avg: {snr:.3}")