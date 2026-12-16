import numpy as np
import matplotlib.pyplot as plt
import nv_setup.cw_odmr.Lorentzian_fit as lFit

def plot_fitted_data(freqs, I_norm, fit_norm, popt=None):
    # Expects frequencies in GHz
    # fig = plt.figure(figsize=(6, 3))
    fig = plt.figure(figsize=(8,5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 0])

    ax = fig.add_subplot(gs[0, 0])
    ax_info = fig.add_subplot(gs[0, 1])
    ax_info.axis('off')

    ax.plot(freqs, I_norm, '-o', ms=2, color='k', label="Measured normalized intensity")
    ax.plot(freqs, fit_norm, '-', lw=2, color='C0', alpha=0.6, label='Lorentzian fit')

    if popt is not None:
        contrasts, FWHMs, dip_Freqs = lFit.get_dip_params(popt)
        for dip_Freq in dip_Freqs:
            ax.axvline(
                x=dip_Freq,
                color='red',
                linestyle='--',
                linewidth=1.2,
                alpha=0.7
            )


    # ax.axvline(
    #     x=2.87,
    #     color='red',
    #     linestyle='--',
    #     linewidth=1.2,
    #     alpha=0.7,
    #     label='2.87 GHz'
    # )

    ax.set_title("normalized ODMR and best-fit multi-lorentzian")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Normalized Intensity")
    ax.legend()

    # plt.grid(True)
    plt.tight_layout()
    plt.show()



def plot_odmr(freqs: np.ndarray, kcps: np.ndarray, title=None):
    # freqs in Hz
    plt.figure(figsize=(8, 5))
    plt.plot(freqs / 1e9, kcps, "-o", markersize=2)
    plt.xlabel("Frequency (GHz)")
    plt.ylabel("brightness/s")
    # plt.ylim(7.4e11,7.45e11)
    # plt.xlim(3, 3.05)
    # plt.ylim(3.59e9, 3.655e9)
    if title is not None:
        plt.title(title)
    else:
        plt.title("ODMR")
    plt.grid(True)
    plt.show()
