import os
import sys
import time

import numpy as np
import matplotlib.pyplot as plt
from zmq import zmq_version

sys.path.append(os.path.abspath(".."))
from nv_setup import connection_setup as cs
import nv_widefield.helper_classes.pco_cam_interface as pci
import nv_widefield.widefield_odmr as wf_odmr
import helper_classes.Keithley_SourceMeter as k2450
import nv_widefield.helper_classes.file_interface as iFile
import helper_classes.odmr_plotting as oPlot
import nv_setup.cw_odmr.Lorentzian_fit as Lfit

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

f_center = 2.87e9
span = 0.2e9
N_freqs = 201
dwell = 0.01
n_windows_per_point = 10
n_iter = 10
amp_dbm = -10.0

binning_amount = 1
post_processing_binning = 4
focus_point_size = 600
focus_point_centre_x, focus_point_centre_y = 980,1130
exposure_time = 0.01

max_peaks = 8

currents_ma_measure = np.array([0.0,5.0,10.0,15.0,20.0,25.0,30.0,35.0,40.0,45.0,50.0])
# currents_ma_measure = np.array([0.0,20.0])

currents_ma = np.arange(np.amin(currents_ma_measure),np.amax(currents_ma_measure)+1.0, 1.0)
resistance_jump_factor = 1.01
current_dwell = 60


autofocus_cam = True #bool, True to autofucus before each widefield measurement
z_min= 2.71 # mm, min range for autofocus region
z_max= 2.72 # mm, max range for autofocus region

def measure_odmr(cam, sg, freqs, dwell, n_windows, n_iter: int = 1, x_space=None, y_space=None, params={}, z_min=0, z_max=8):
    # print("connecting to Z motor:")
    z_motor, _ = cs.connect_motor(cs.z_mID)
    print("autofocusing camera:")
    z_best, curve = pci.autofocus(cam, z_motor, z_min, z_max, n_avg=1, settle_s=1, plot=True)
    print(f"optimal Z found at z={z_best}mm")
    return wf_odmr.measure_odmr(cam, sg, freqs, dwell, n_windows, n_iter, x_space, y_space,params, print_progress=False), z_best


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
    v_range = 0.5
    recorded_currents_a, recorded_resistances = [], []
    pending = []
    n_workers = max(1, (os.cpu_count() or 4) - 2)

    pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn"))
    try:
        print("starting current sweep")
        for i_ma in currents_ma:
            i_a = float(i_ma) * 1e-3
            if prev_resistance is not None:
                v_range = 1.1 * abs(prev_resistance) * i_a

            k2450.apply_current_bias(smu, i_applied=i_a, v_range=v_range)
            time.sleep(current_dwell)
            resistance = k2450.read_resistance(smu)
            if prev_resistance is not None and resistance > resistance_jump_factor * prev_resistance:
                print(f"Stopping early at I = {i_ma:.1f} mA: R = {resistance:.4f} Ohm")
                break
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
                counts_2D, path, z_best = pci.run_odmr_measurement(
                    (roi, binning_amount, exposure_time),
                    amp_dbm,
                    measure_odmr,
                    (freqs, dwell, n_windows_per_point, n_iter, x_space, y_space, params, z_min,z_max),
                )
                global z_min
                global z_max
                z_min = z_best-0.01
                z_max = z_best+0.01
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
    for fut in as_completed(pending):
        label, x, y, B = fut.result()
        oPlot.plot_magnet_image(x, y, B, label)
    pool.shutdown()

    plot_resistance_vs_current(recorded_currents_a, recorded_resistances)

# def main():
#     _, _, freqs = cs.calc_sweep_range(f_center, span, N_freqs)
#     roi, x_space, y_space = pci.get_spacial_params(
#         binning_amount, (focus_point_size, focus_point_centre_x, focus_point_centre_y)
#     )
#
#     smu = k2450.connect_keithley_2450()
#     prev_resistance = None
#     v_range = 0.5
#     recorded_currents_a: list[float] = []
#     recorded_resistances: list[float] = []
#
#     try:
#         for i_ma in currents_ma:
#             i_a = float(i_ma) * 1e-3
#             if prev_resistance is not None:
#                 v_range = 1.1 * abs(prev_resistance) * i_a
#
#             k2450.apply_current_bias(smu, i_applied=i_a, v_range=v_range)
#             time.sleep(current_dwell)
#             resistance = k2450.read_resistance(smu)
#             if prev_resistance is not None and resistance > resistance_jump_factor * prev_resistance:
#                 print(
#                     f"Stopping early at I = {i_ma:.1f} mA: "
#                     f"R = {resistance:.4f} Ohm > {resistance_jump_factor:.2f}x previous R ({prev_resistance:.4f} Ohm)"
#                 )
#                 smu.write(":OUTP OFF")
#                 break
#             prev_resistance = resistance
#             recorded_currents_a.append(i_a)
#             recorded_resistances.append(resistance)
#             print(f"I = {i_ma:.1f} mA | V_range = {v_range:.4f} V | R = {resistance:.1f} Ohm")
#
#             if i_ma not in currents_ma_measure:
#                 # skip currents that aren't pre-specified
#                 continue
#             print("")
#
#             params = {
#                 "binning_amount": binning_amount,
#                 "focus_point_size": focus_point_size,
#                 "focus_point_centre_x": focus_point_centre_x,
#                 "focus_point_centre_y": focus_point_centre_y,
#                 "roi": roi,
#                 "exposure_time (s)": exposure_time,
#                 "n_windows_per_point": n_windows_per_point,
#                 "n_iter": n_iter,
#                 "amp (dBm)": amp_dbm,
#                 "dwell (s)": dwell,
#                 "f_center (Hz)": f_center,
#                 "span (Hz)": span,
#                 "N_freqs": N_freqs,
#                 "i_applied (A)": i_a,
#                 "v_range (V)": v_range,
#                 "resistance (Ohm)": resistance,
#             }
#
#             counts_2D, prev_path = pci.run_odmr_measurement(
#                 (roi, binning_amount, exposure_time),
#                 amp_dbm,
#                 wf_odmr.measure_odmr,
#                 (freqs, dwell, n_windows_per_point, n_iter, x_space, y_space, params),
#             )
#             if post_processing_binning > 1:
#                 print(
#                     f"now binning {post_processing_binning}x{post_processing_binning} area and converting odmrs to B deltas")
#                 binned_counts, x_binned, y_binned = pci.bin_counts(counts_2D, post_processing_binning, x_space, y_space)
#                 prev_path = iFile.overwrite_2D_odmr_measurement(x_binned, y_binned, freqs, binned_counts, prev_path,
#                                                                 print_saving=False, **params)
#                 B_Z_binned, _ = Lfit.counts_to_B_Z(x_binned, y_binned, binned_counts, freqs, max_peaks=max_peaks)
#                 print("Conversion done, saving and plotting")
#                 _ = iFile.overwrite_2D_odmr_measurement(x_binned, y_binned, freqs, binned_counts, prev_path,
#                                                         print_saving=True, Bmap=B_Z_binned, **params)
#                 oPlot.plot_magnet_image(x_binned, y_binned, B_Z_binned, f"Bmap with {i_ma:.1f} mA current")
#             else:
#                 prev_path = iFile.overwrite_2D_odmr_measurement(x_space, y_space, freqs, counts_2D, prev_path,
#                                                                 print_saving=True, **params)
#                 print(
#                     f"now converting raw odmrs to B deltas, estimate time to completion ~{len(x_space) * len(y_space)}s")
#                 B_Z_overall, _ = Lfit.counts_to_B_Z(x_space, y_space, counts_2D, freqs, max_peaks=max_peaks)
#                 print("Conversion done, saving and plotting")
#                 _ = iFile.overwrite_2D_odmr_measurement(x_space, y_space, freqs, counts_2D, prev_path,
#                                                         print_saving=True, Bmap=B_Z_overall, **params)
#                 oPlot.plot_magnet_image(x_space, y_space, B_Z_overall, f"Bmap with {i_ma:.1f} mA current")
#     finally:
#         smu.write(":OUTP OFF")
#         smu.close()
#
#     plot_resistance_vs_current(recorded_currents_a, recorded_resistances)


if __name__ == "__main__":
    main()