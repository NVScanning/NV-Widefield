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

amp_min = -20.0
amp_max = -10.0
N_amp_steps = 5
power_dwell = 2.0 # s

n_iter = 5
mod_freq = 1.23e3
mod_depth = 100.0 # %
mod_rate = 13e3
mod_dev = 5.6e6
mode = ODMRMode.FM
amp_name = "ZHL-2W"


def configure_modulation(sg, mode: ODMRMode):
    if mode == ODMRMode.AM:
        sg.write("TYPE 0")
        sg.write("MFNC 3")
        sg.write(f"RATE {mod_freq}")
        sg.write(f"ADEP {mod_depth}")
        sg.write("MODL 1")
        return True, {
            "LIA mode": mode,
            "AM modulation frequency (Hz)": mod_freq,
            "AM modulation depth (%)": mod_depth,
        }
    if mode == ODMRMode.FM:
        sg.write("TYPE 1")
        sg.write("MFNC 3")
        sg.write(f"RATE {mod_rate}")
        sg.write(f"FDEV {mod_dev}")
        sg.write("MODL 1")
        return True, {
            "LIA mode": mode,
            "FM modulation rate (Hz)": mod_rate,
            "FM modulation deviation (Hz)": mod_dev,
        }
    if mode == ODMRMode.LSR:
        return False, {"LIA mode": mode}
    raise ValueError(f"Unsupported ODMR mode: {mode}")

def plot_power_sweep(freqs: np.ndarray, sweep_results: dict[float, np.ndarray], mode: ODMRMode):
    plt.figure(figsize=(10, 6))
    colors = plt.cm.plasma(np.linspace(0, 0.9, len(sweep_results)))
    for idx, (amp_val, sig) in enumerate(sweep_results.items()):
        plt.plot(freqs / 1e9, sig * 1000, "-o", markersize=2, label=f"{amp_val:.2f} dBm", color=colors[idx])
    plt.xlabel("Frequency (GHz)")
    plt.ylabel("Lock-in signal (mV)")
    plt.title(f"{mode} ODMR vs RF Power")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    _, _, freqs = cs.calc_sweep_range(f_center, span, N)
    _, demod = ODMR.connect_mfli(mfli_host, mfli_dev, demod_index=0)
    sg = cs.connect_sg386(cs.sg_resource)
    dwell, _ = ODMR.compute_dwell_from_demod(demod, multiplier=5.0)
    amp_range = np.linspace(amp_min, amp_max, N_amp_steps)
    sweep_results = {}

    # phase_matched, mode_params = configure_modulation(sg, mode)
    try:
        for idx, amp_val in enumerate(amp_range):
            print(f"\n[{idx + 1}/{len(amp_range)}] RF power = {amp_val:.2f} dBm")
            cs.enable_sg386(sg, amp_dbm=float(amp_val), enable=True)
            phase_matched, mode_params = configure_modulation(sg, mode) # important to configure modulation after enabling

            time.sleep(power_dwell)

            lia_signal = ODMR.measure_odmr(sg, demod, freqs, dwell=dwell, n_iter=n_iter, phase_matched=False)
            sweep_results[float(amp_val)] = lia_signal

            params = {
                **mode_params,
                "n_iter": n_iter,
                "amp (dBm)": float(amp_val),
                "dwell (s)": dwell,
                "power_dwell (s)": power_dwell,
                "f_center (Hz)": f_center,
                "span (Hz)": span,
                "N": N,
                "amp_name": amp_name,
            }
            iFile.save_LIA_data(freqs, lia_signal, mode, **params)
    finally:
        sg.write("MODL 0")
        cs.enable_sg386(sg, amp_dbm=float(amp_range[-1]), enable=False)

    plot_power_sweep(freqs, sweep_results, mode)


if __name__ == "__main__":
    main()