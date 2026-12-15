import numpy as np
import time
import datetime
import connection_setup as cs
import os
import sys
sys.path.append(os.path.abspath(".."))
import helper_classes.pco_cam_interface as pci
import helper_classes.odmr_plotting as oPlot
import nv_setup.cw_odmr.Lorentzian_fit as Lfit
import nv_widefield.helper_classes.file_interface as iFile

"""
Use every pixel read from the camera as it's own sensor in its own independent ODMR
structure + analysis(lorentzian fitting + conversion to B) is quite similar to scanned_cw_odmr,
called from nv_setup.cw_odmr.Lfit

when a postprocessing binning that's >1 is set, it will only save the binned measurement

"""

#   Potential features:
#   do translation + widefield, to capture larger structures, atm we're limited to laser focus point size ~15um

# params
camera_binning = 1  # built-int pco camera binning, can only be 1,2,4
post_processing_binning = 4
focus_point_size = 400  # in physical (unbinned) pixels, diameter of circle of laser point
focus_point_centre_x, focus_point_centre_y = 980,1130  # in pixels, center of the laser point

exposure_time = 0.01 # in S or None to autoexpose

# center_x, center_y, width_x, width_y = 1024,900,128,1536

# TODO: maybe make use of 2D-gaussian to determine centre of focus point automatically
n_windows_per_point = 3  # n readouts to increase certainty without overexposing
amp_dbm = -10  # from -30 to -10 work, higher gets more contrast but risks RF coupling, Amp at 28V
dwell = 0.01  # seconds - time between setting a frequency on fn generator and reading value
n_iter = 5  # integer >=1
# frequency parameters
f_center = 2.87e9  # Hz, generally near 2.87GHz
span = 0.1e9  # Hz, range of frequencies to sample
N = 101  # num points in the frequency space to sample

max_peaks = 8

randomize_freq_order = False # False to sweep freqs in ascending then descending order, True to randomize each iteration


def measure_odmr(cam, sg, freqs, dwell, n_windows, n_iter: int = 1, x_space=None, y_space=None, params={}, print_progress=False) -> np.ndarray:
    point_duration_s = cam.exposure_time * n_windows
    global exposure_time
    exposure_time = cam.exposure_time

    print(f"measuring ODMR with {n_iter} iterations and {n_windows} windows, estimate time to completion "
          f"~{n_iter*2 * ((len(freqs) + 1) * (dwell + point_duration_s) + 0.2):.0f}s")
    # TODO: make an estimate that takes into account data transfer rate,
    #  because at high resolution and short exposure time that is significant

    image = pci.read_image(cam,1) # Throw out first image, it's often too bright
    # Note: one row of pixels is ~30% brighter than the rest, can't figure out why though
    if x_space is None:
        x_space = np.arange(image.shape[1])
    if y_space is None:
        y_space = np.arange(image.shape[0])

    # throw out first scan, it's sometimes fucked
    pci.sweep_freqs_binned_ringBuf(cam, sg, dwell, freqs, min(2, n_windows), 1, 0, print_progress=print_progress)
    # pci.sweep_freqs_binned_ringBuf(cam, sg, dwell, freqs[::-1], min(2, n_windows), 2,1)

    t0 = time.time()
    # brightnesses = np.zeros((n_iter*2,image.shape[0], image.shape[1], freqs.size)) # should be n_iter*2 when reversing as well
    # TODO: change it so that instead of saving every iteration, it just adds as it shows up to have a smaller buffer size
    brightnesses_result = np.zeros((image.shape[0], image.shape[1], freqs.size))  # should be n_iter*2 when reversing as well

    prev_path = iFile.get_newfile_dir("temp_", print_saving=False)
    with open(prev_path, "a", encoding="utf-8") as f:
        f.write("temp file so some file exists when deleting previous 'measurement'")

    for i in range(n_iter):
        # brightnesses[i,:,:,:] = pci.sweep_freqs_ringBuf(cam, sg, dwell, freqs, n_windows, n_iter * 2, i * 2, t0)
        # brightnesses[n_iter + i,:,:,:] = pci.sweep_freqs_ringBuf(cam, sg, dwell, freqs[::-1], n_windows, n_iter * 2, i * 2 + 1, t0)[:, :,::-1]

        brightnesses_partial = pci.sweep_freqs_ringBuf(cam, sg, dwell, freqs, n_windows, n_iter * 2, i * 2, t0, randomize_freq_order=randomize_freq_order, print_progress=print_progress)
        brightnesses_result += brightnesses_partial / (n_iter * 2)

        brightnesses_partial = pci.sweep_freqs_ringBuf(cam, sg, dwell, freqs[::-1], n_windows, n_iter * 2, i * 2 + 1, t0, randomize_freq_order=randomize_freq_order, print_progress=print_progress)[:, :,::-1]
        brightnesses_result += brightnesses_partial / (n_iter * 2)

        if len(params) > 0:
            params["n_iter"] = i+1
        prev_path = iFile.overwrite_2D_odmr_measurement(x_space, y_space, freqs, brightnesses_result/(i+1)*n_iter, prev_path, print_saving=False, params=params)

    params["Measurement efficiency (%)"] = (n_iter*2*len(freqs)*point_duration_s)/(time.time() - t0)*100
    # sys.stdout.write(f"\r\033[KODMR finished, took {time.time()-t0:.0f}s, saved in filepath: {prev_path}\n") # Clear progress bar
    sys.stdout.write(f"\r\033[KODMR finished, took {time.time() - t0:.0f}s, with {(n_iter*2*len(freqs)*point_duration_s)/(time.time() - t0)*100:.1f}% measurement efficiency, saved in {prev_path}\n")  # Clear progress bar
    sys.stdout.flush()
    # return np.sum(brightnesses,axis=0)/(n_iter*2), prev_path
    return brightnesses_result, prev_path


def main():
    roi, x_space, y_space = pci.get_spacial_params(camera_binning,(focus_point_size, focus_point_centre_x, focus_point_centre_y))
    # roi, x_space, y_space = pci.get_roi(camera_binning, center_x, center_y, width_x, width_y)
    # roi=(1,1,pci.camera_resolution//camera_binning,pci.camera_resolution//camera_binning)
    print(f"Using the following roi: {roi} and binning a {camera_binning}x{camera_binning} region")

    f_start, f_end, freqs = cs.calc_sweep_range(f_center, span, N)
    # freqs = np.linspace(f_center, f_center + span, N) # only measure half the range for less wasted measurement time
    # f_start = f_center
    # f_end = f_center + span
    # print("Frequency range from ", f_start/1e9, " to ", f_end/1e9, " GHz")
    # point_duration_s = cam.exposure_time * n_windows_per_point

    params = {
        "binning_amount": camera_binning,
        "post_processing_binning": post_processing_binning,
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
        "N": N
    }

    if len(x_space) % post_processing_binning != 0:
        raise ValueError("postprocessing binning is not a divisor of the focus point size after camera binning")

    counts_2D, prev_path = pci.run_odmr_measurement((roi, camera_binning, exposure_time), amp_dbm, measure_odmr, (freqs, dwell, n_windows_per_point, n_iter, x_space, y_space, params))

    print("Frequency sweeping done")
    

    
    if post_processing_binning > 1:
        print(f"now binning {post_processing_binning}x{post_processing_binning} area and converting odmrs to B deltas")
        binned_counts, x_binned, y_binned = pci.bin_counts(counts_2D, post_processing_binning, x_space, y_space)
        prev_path = iFile.overwrite_2D_odmr_measurement(x_binned, y_binned, freqs, binned_counts, prev_path, print_saving=False, **params)
        B_Z_binned, _ = Lfit.counts_to_B_Z(x_binned, y_binned, binned_counts, freqs, max_peaks=max_peaks)
        print("Conversion done, saving and plotting")
        _ = iFile.overwrite_2D_odmr_measurement(x_binned, y_binned, freqs, binned_counts, prev_path,print_saving=True, Bmap=B_Z_binned, **params)
        oPlot.plot_magnet_image(x_binned, y_binned, B_Z_binned)
    else:
        prev_path = iFile.overwrite_2D_odmr_measurement(x_space, y_space, freqs, counts_2D, prev_path, print_saving=True, **params)
        print(f"now converting raw odmrs to B deltas, estimate time to completion ~{len(x_space)*len(y_space)}s")
        B_Z_overall, _ = Lfit.counts_to_B_Z(x_space, y_space, counts_2D, freqs, max_peaks=max_peaks)
        print("Conversion done, saving and plotting")
        _ = iFile.overwrite_2D_odmr_measurement(x_space, y_space, freqs, counts_2D, prev_path, print_saving=True ,Bmap=B_Z_overall, **params)
        oPlot.plot_magnet_image(x_space, y_space, B_Z_overall)




if __name__ == "__main__":
    main()