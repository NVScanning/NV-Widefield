# import os
# import sys
import time

import numpy as np
import matplotlib.pyplot as plt

# sys.path.append(os.path.abspath(".."))
from nv_setup import connection_setup as cs
import nv_widefield.helper_classes.pco_cam_interface as pci
import nv_widefield.widefield_odmr as wf_odmr
import helper_classes.Keithley_SourceMeter as k2450
import nv_widefield.helper_classes.file_interface as iFile
import helper_classes.odmr_plotting as oPlot
import helper_classes.Lorentzian_fit as Lfit

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

f_center = 2.87e9  # Hz, generally near 2.87GHz
span = 0.3e9  # Hz, range of frequencies to sample
N_freqs = 301  # num points in the frequency space to sample
dwell = 0.01  # seconds - time between setting a frequency on fn generator and reading value
n_windows_per_point = 20 # n readouts to increase certainty without overexposing
n_iter = 20 # integer >=1, repeat up and down sweep n_iter times
amp_dbm = -10.0 # from -30 to -10 work, set ZHL-2W Amp power supply to 28V, higher gets more contrast but risks RF coupling

binning_amount = 1  # built-int pco camera binning, can only be 1,2,4
post_processing_binning = 4
focus_point_size = 400  # in physical (unbinned) pixels, diameter of circle of laser point
focus_point_centre_x, focus_point_centre_y = 980,1130  # in pixels, center of the laser point
exposure_time = 0.005 # in S or None to autoexpose

max_peaks = 8

currents_ma_measure = np.array([0.0,5.0,10.0,15.0,20.0,25.0,30.0,35.0,40.0,45.0,50.0])
# currents_ma_measure = np.array([0.0,20.0])

currents_ma = np.arange(np.amin(currents_ma_measure),np.amax(currents_ma_measure)+1.0, 1.0)
resistance_jump_factor = 1.01
current_dwell = 60


autofocus_cam = True #bool, True to autofucus before each widefield measurement
z_min= 2.705 # mm, min range for autofocus region
z_max= 2.725 # mm, max range for autofocus region

def measure_odmr(cam, sg, freqs, dwell, n_windows, n_iter: int = 1, x_space=None, y_space=None, params={}, z_min=0, z_max=8):
    # print("connecting to Z motor:")
    z_motor, _ = cs.connect_motor(cs.z_mID)
    print("autofocusing camera:")
    try:
        z_best, _ = pci.autofocus(cam, z_motor, z_min, z_max, n_avg=1, settle_s=1, plot=True)
    except RuntimeError as e:
        print("Autofocusing threw", e, ", trying wider Z range to autofocus on")
        z_best, _ = pci.autofocus(cam, z_motor, z_min-0.01, z_max+0.01, n_avg=1, settle_s=1, plot=True)
    print(f"optimal Z found at z={z_best:.3f}mm")
    return (*wf_odmr.measure_odmr(cam, sg, freqs, dwell, n_windows, n_iter, x_space, y_space,params, print_progress=False), z_best)


def plot_resistance_vs_current(currents_a: list[float], resistances_ohm: list[float]):
    if not currents_a:
        return
    plt.figure(figsize=(8, 5))
    plt.plot(np.array(currents_a) * 1e3, resistances_ohm, "-o", markersize=4)
    plt.xlabel("Current (mA)")
    plt.ylabel("Resistance ($\\Omega$)")
    plt.title("Resistance vs. Applied Current")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()

def analyze_and_save(x, y, counts, freqs, path, params, max_peaks, label):
    B, _ = Lfit.counts_to_B_Z(x, y, counts, freqs, max_peaks=max_peaks, print_progress=False)
    iFile.overwrite_2D_odmr_measurement(
        x, y, freqs, counts, path, print_saving=True, Bmap=B, **params
    )
    return label, x, y, B

def main():
    _, _, freqs = cs.calc_sweep_range(f_center, span, N_freqs)
    roi, x_space, y_space = pci.get_spacial_params(
        binning_amount, (focus_point_size, focus_point_centre_x, focus_point_centre_y)
    )
    print("connecting to SourceMeter")
    smu = k2450.connect_keithley_2450()
    prev_resistance = None
    v_range = 0.5 # V, must be enough to handle first non-zero current (normally 1mA)
    recorded_currents_a, recorded_resistances = [], []
    pending = []
    n_workers = max(1, (os.cpu_count() or 4) - 2)

    pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn"))
    try:
        print("starting current sweep")
        for i_ma in currents_ma:
            i_a = float(i_ma) * 1e-3
            if prev_resistance is not None:
                # print("before updating voltage range, it was", v_range)
                v_range = 1.1 * abs(prev_resistance) * i_a
                # print("updating voltage range to", v_range)

            k2450.apply_current_bias(smu, i_applied=i_a, v_range=v_range)
            time.sleep(current_dwell)
            resistance = k2450.read_resistance(smu)
            if prev_resistance is not None and resistance > resistance_jump_factor * prev_resistance:
                print(f"Stopping early at I = {i_ma:.1f} mA: R = {resistance:.4f} Ohm")
                break
            if np.isfinite(resistance):
                prev_resistance = resistance
            recorded_currents_a.append(i_a)
            recorded_resistances.append(resistance)
            print(f"I = {i_ma:.1f} mA | V_range = {v_range:.4f} V | R = {resistance:.1f} Ohm")

            if not np.isclose(currents_ma_measure, i_ma).any():
                continue

            params = {
                "binning_amount": binning_amount,
                "focus_point_size": focus_point_size,
                "focus_point_centre_x": focus_point_centre_x,
                "focus_point_centre_y": focus_point_centre_y,
                "roi": roi,
                "exposure_time (s)": exposure_time,
                "n_windows_per_point": n_windows_per_point,
                "n_iter": n_iter,
                "amp (dBm)": amp_dbm,
                "dwell (s)": dwell,
                "f_center (Hz)": f_center,
                "span (Hz)": span,
                "N_freqs": N_freqs,
                "i_applied (A)": i_a,
                "v_range (V)": v_range,
                "resistance (Ohm)": resistance,
            }
            if autofocus_cam:
                global z_min
                global z_max
                counts_2D, path, z_best = pci.run_odmr_measurement(
                    (roi, binning_amount, exposure_time),
                    amp_dbm,
                    measure_odmr,
                    (freqs, dwell, n_windows_per_point, n_iter, x_space, y_space, params, z_min,z_max),
                )
                print(f"before measurement, had z_min={z_min:.3f}, z_max={z_max:.3f}")
                update_z_range(z_best)
                print(f"after measurement, updated z_min={z_min:.3f}, z_max={z_max:.3f}")
            else:
                counts_2D, path = pci.run_odmr_measurement(
                    (roi, binning_amount, exposure_time),
                    amp_dbm,
                    wf_odmr.measure_odmr,
                    (freqs, dwell, n_windows_per_point, n_iter, x_space, y_space, params),
                )
            if post_processing_binning > 1:
                counts, x, y = pci.bin_counts(counts_2D, post_processing_binning, x_space, y_space)
            else:
                counts, x, y = counts_2D, x_space, y_space

            path = iFile.overwrite_2D_odmr_measurement(
                x, y, freqs, counts, path, print_saving=False, **params
            )
            pending.append(pool.submit(
                analyze_and_save, x, y, counts, freqs, path, params,
                max_peaks, f"Bmap with {i_ma:.1f} mA current",
            ))
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        smu.write(":OUTP OFF")
        smu.close()

    print(f"Measurements done, waiting on {sum(not f.done() for f in pending)} analyses")
    results = [fut.result() for fut in as_completed(pending)]

    finite = [B[np.isfinite(B)] for _, _, _, B in results]
    finite = [b for b in finite if b.size > 0]
    if finite:
        Brange = (1000 * min(b.min() for b in finite), 1000 * max(b.max() for b in finite))
    else:
        Brange = None

    for label, x, y, B in results:
        oPlot.plot_magnet_image(x, y, B, label, Brange=Brange)
    pool.shutdown()

    plot_resistance_vs_current(recorded_currents_a, recorded_resistances)


def update_z_range(z_best):
    global z_min
    global z_max
    z_min = z_best - 0.01
    z_max = z_best + 0.01



if __name__ == "__main__":
    main()