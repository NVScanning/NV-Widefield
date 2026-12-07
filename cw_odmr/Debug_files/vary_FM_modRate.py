import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import cw_odmr.ODMR as ODMR
from cw_odmr.ODMR import ODMRMode

sys.path.append(os.path.abspath(".."))
from nv_setup import connection_setup as cs
import nv_widefield.helper_classes.file_interface as iFile

mfli_host = "192.168.91.174"
mfli_dev = "dev5867"

f_center = 2.885e9
span = 0.1e9
N = 201

amp_dbm = -10.0

mod_rates = [5e2, 1e3, 2e3, 5e3, 13e3, 25e3]
mod_dev = 5.6e6
rate_dwell = 1.0

n_iter = 5
mode = ODMRMode.FM # only for FM, since it varies mod rate which only FM cares abt
amp_name = "ZHL-2W"


def configure_fm(sg, mod_rate: float, mod_dev: float):
    sg.write("TYPE 1")
    sg.write("MFNC 3")
    sg.write(f"RATE {mod_rate}")
    sg.write(f"FDEV {mod_dev}")
    sg.write("MODL 1")


def plot_rate_sweep(freqs: np.ndarray, sweep_results: dict[float, np.ndarray], mode: ODMRMode):
    plt.figure(figsize=(10, 6))
    colors = plt.cm.plasma(np.linspace(0, 0.9, len(sweep_results)))
    for idx, (rate_val, sig) in enumerate(sweep_results.items()):
        plt.plot(freqs / 1e9, sig * 1000, "-o", markersize=2, label=f"{rate_val / 1e3:.2f} kHz", color=colors[idx])
    plt.xlabel("Frequency (GHz)")
    plt.ylabel("Lock-in signal (mV)")
    plt.title(f"{mode} ODMR vs Modulation Rate")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    if mode != ODMRMode.FM:
        raise ValueError("Varying mod_rate requires ODMRMode.FM.")
    if not mod_rates:
        raise ValueError("mod_rates must contain at least one frequency.")

    _, _, freqs = cs.calc_sweep_range(f_center, span, N)
    _, demod = ODMR.connect_mfli(mfli_host, mfli_dev, demod_index=0)
    sg = cs.connect_sg386(cs.sg_resource)
    dwell, _ = ODMR.compute_dwell_from_demod(demod, multiplier=5.0)
    sweep_results = {}

    try:
        cs.enable_sg386(sg, amp_dbm=float(amp_dbm), enable=True)
        for idx, rate_val in enumerate(mod_rates):
            rate_val = float(rate_val)
            print(f"\n[{idx + 1}/{len(mod_rates)}] FM rate = {rate_val/1e3:.1f} kHz")
            configure_fm(sg, rate_val, mod_dev)
            time.sleep(rate_dwell)

            lia_signal = ODMR.measure_odmr(sg, demod, freqs, dwell=dwell, n_iter=n_iter, phase_matched=False)
            sweep_results[rate_val] = lia_signal

            params = {
                "LIA mode": mode,
                "FM modulation rate (Hz)": rate_val,
                "FM modulation deviation (Hz)": mod_dev,
                "n_iter": n_iter,
                "amp (dBm)": float(amp_dbm),
                "dwell (s)": dwell,
                "rate_dwell (s)": rate_dwell,
                "f_center (Hz)": f_center,
                "span (Hz)": span,
                "N": N,
                "amp_name": amp_name,
            }
            iFile.save_LIA_data(freqs, lia_signal, mode, **params)
    finally:
        sg.write("MODL 0")
        cs.enable_sg386(sg, amp_dbm=float(amp_dbm), enable=False)

    plot_rate_sweep(freqs, sweep_results, mode)


if __name__ == "__main__":
    main()