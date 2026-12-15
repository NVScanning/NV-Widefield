import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.optimize import curve_fit

import nv_setup.cw_odmr.Lorentzian_fit as Lfit
from cw_odmr import Lorentzian_fit
from vary_Y_ODMR import wire_b_field
import connection_setup as cs
import matplotlib.patches as patches

import nv_widefield.helper_classes.file_interface as iFile

"""
Plot ODMRs from a line region in a 2D measurement (N x 1 rectangle)

Select measurement by date and time
select axis along which to slice, as well as the indices of the start/stop along this axis
and the singular index of the other axis

All main params have a comment explaining what it does
"""



date = "2026-12-10" # YYYY-MM-DD
time = "17-28-14"
# hh-mm_ss
slice_axis = "x"        # Choose "x" or "y" to slice along that axis
                        # slicing along x, means y is constant (horizontal line)
region_axis_idx = 50  # int, The specific spatial index that is constant (not slice axis)

region_start_idx = 30 # int,
region_end_idx = 70
every_nth_idx = 2 # int >=1

plot_ODMR_fits = False # true to plot the lorentzian fit on top of the ODMR data
plot_BR_relationship = False # True to plot the Bs determined from outer pair of dips
fitting_BR = False # True to fit a 1/r B-r relationship to the B determined from ODMRs along this slice (mostly for B from a wire measurements)
use_offaxis_binning = True # True to add the entire row/column of the non-slice axis to gain SNR in the case of a symmetric measurement, False to use one pixel
fixed_B = False # True to have a set B offset, False to let it autofit
plot_Vline = False # True to plot vertical lines for the dip-centers on the first ODMR
plot_dip_centers = False # True to plot red dots at the dip-centers of the fitted ODMR

max_peaks = 4 # limit the autofit code to get max_peaks dips
labelled_dip_idx = -1 # which dip to use for the dip-r relationship graph

offset = 0.005 # vertical space between adjacent ODMRs
I_applied = 2e-3 # current applied when fitting 1/r relationship of B from current in a wire
b_offset = 1.6e-3

def plot_odmr_differences(freqs, axis_points, counts_2D, target_x_idx, start_idx, end_idx):
    """
    Normalizes ODMR traces in a specified y-index range, computes consecutive
    differences (y_{i+1} - y_i), and plots the residuals.
    """
    # print("Looking at differences between following Y:", selected_axis)
    selected_axis = axis_points[region_start_idx:region_end_idx]


    # Extract and normalize traces in the specified range
    normalized_traces = []
    for idx in range(start_idx, end_idx):
        if slice_axis == "x":
            raw_counts = counts_2D[target_x_idx, idx, :]
        else:
            raw_counts = counts_2D[idx, target_x_idx, :]
        normalized_traces.append(raw_counts / np.max(raw_counts))
        # normalized_traces.append(raw_counts)

    plt.figure(figsize=(10, 6), layout="constrained")
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(selected_axis) - 1))

    # Calculate and plot consecutive trace differences
    for i in range(len(normalized_traces) - 1):
        diff = normalized_traces[i + 1] - normalized_traces[i]
        label_text = f"Δ ({slice_axis}={selected_axis[i + 1]:.4f} - {slice_axis}={selected_axis[i]:.4f})"

        plt.plot(
            freqs / 1e9,
            diff,
            label=label_text,
            color=colors[i],
            linewidth=1.5,
            alpha=0.85
        )

    plt.axhline(0, color="black", linestyle="--", alpha=0.5)
    plt.xlabel("Frequency [GHz]", fontsize=12)
    plt.ylabel("Difference in Normalized Counts (arb units)", fontsize=12)
    if slice_axis == "x":
        plt.title(f"Consecutive ODMR Differences (x-indices {start_idx} to {end_idx})", fontsize=13)
    else:
        plt.title(f"Consecutive ODMR Differences (y-indices {start_idx} to {end_idx})", fontsize=13)

    # plt.legend(loc="best", frameon=True, ncol=2, fontsize=8)
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.show()

def plot_dip_vs_axis(y_positions, dip_centers, udip_centers, fixed_pos_val):
    """
    Plots the extracted Lorentzian center frequency against spatial y coordinates.
    """
    plt.figure(figsize=(8, 5), layout="constrained")
    plt.errorbar(y_positions, dip_centers, yerr=udip_centers, color='crimson', markersize=5, linewidth=1.5, marker='o', linestyle="",label='Fitted $f_0$', capsize=10)

    if slice_axis == "x":
        plt.xlabel("x space (mm)", fontsize=11)
        plt.title(f"Dip Center Frequency $f_0$ vs. x (Fixed y = {fixed_pos_val:.4f} mm)", fontsize=12)
    else:
        plt.xlabel("y space (mm)", fontsize=11)
        plt.title(f"Dip Center Frequency $f_0$ vs. y (Fixed x = {fixed_pos_val:.4f} mm)", fontsize=12)

    plt.ylabel("Lorentzian Dip Center [GHz]", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="best")
    plt.show()

def fit_and_plot_b_vs_axis(axis_positions, B_fitted, uB_fitted, fixed_pos_val):
    """
    Converts fitted frequency dip centers to magnetic field B (Tesla) using
    electron gyromagnetic ratio and fits a 1/r wire field model along the slice.
    """
    axis_positions = np.array(axis_positions) * 1000 # convert to um
    B_fitted = np.array(B_fitted)*1000 # convert to mT
    uB_fitted = np.array(uB_fitted)*1000 # convert to mT

    # Calculate local magnetic field values assuming Zeeman splitting shift
    # Note: If tracking single-dip displacement from zero-field, adjust scaling accordingly

    plt.figure(figsize=(10,6), layout="constrained")
    plt.errorbar(axis_positions, B_fitted, yerr=uB_fitted, color='crimson', label='Measured $B_z$', marker='o', linestyle="", markersize=5,capsize=10)

    axis_label = "x" if slice_axis == "x" else "y"
    fixed_label = "y" if slice_axis == "x" else "x"

    if fitting_BR:
        if len(axis_positions) >= 3:
            try:
                if fixed_B:
                    if B_fitted[0] > B_fitted[-1]:
                        # wire at more negative position
                        initial_pos0 = axis_positions[0] - 0.15  # Initial guess 150 um away
                    else:
                        # wire at more positive positoin
                        initial_pos0 = axis_positions[-1] + 0.15  # Initial guess 150 um away
                    p0 = [initial_pos0]
                    print("Guessing initial params:", p0)

                    popt, pcov = curve_fit(
                        lambda pos, pos0: wire_b_field(pos, pos0, b_offset, I=I_applied),
                        axis_positions,
                        B_fitted/1000, # convert mT to T
                        sigma=uB_fitted, # convert mT to T
                        absolute_sigma=True,
                        p0=p0
                    )

                    fit_pos0 = popt
                    perr = np.sqrt(np.diag(pcov))
                    print("fit_pos0[0]:", fit_pos0[0], "type=", type(fit_pos0[0]))
                    print("perr[0]:", perr[0], "type=", type(perr[0]))

                    pos_fine = np.linspace(np.min(axis_positions), np.max(axis_positions), 200)
                    b_fit = wire_b_field(pos_fine, fit_pos0, b_offset, I=I_applied) * 1000 # convert T to mT

                    print("--- Wire Distance Fit Results ---")
                    print(f"Wire {axis_label}-position ({axis_label}0): {fit_pos0[0]:.4f} ± {perr[0]:.4f} mm")
                    # print(f"Ambient B-offset: {fit_b_off:.2e} ± {perr[1]:.2e} T")

                    minusR = f"{axis_label}-{fit_pos0[0]:.2f}" if fit_pos0[0] > 0 else f"{axis_label}+{-fit_pos0[0]:.2f}"
                    plt.plot(
                        pos_fine,
                        b_fit,
                        '--',
                        color='navy',
                        linewidth=2.0,
                        label=rf'1/r Fit: $\frac{{\mu_0 I}}{{2\pi ({minusR})}} + {b_offset:.3e}$ T'
                    )

                else:
                    if B_fitted[0] > B_fitted[-1]:
                        # wire at more negative position
                        initial_pos0 = axis_positions[0] - 0.25  # Initial guess 150 um away
                    else:
                        # wire at more positive positoin
                        initial_pos0 = axis_positions[-1] + 0.25  # Initial guess 150 um away
                    initial_b_offset = 0
                    p0 = [initial_pos0, initial_b_offset]
                    print("Guessing initial params:", p0)

                    popt, pcov = curve_fit(
                        lambda pos, pos0, b_off: wire_b_field(pos, pos0, b_off, I=I_applied),
                        axis_positions,
                        B_fitted/1000, # convert mT to T
                        sigma=uB_fitted/1000, # convert mT to T
                        absolute_sigma=True,
                        p0=p0
                    )

                    fit_pos0, fit_b_off = popt
                    perr = np.sqrt(np.diag(pcov))

                    pos_fine = np.linspace(np.min(axis_positions), np.max(axis_positions), 200)
                    b_fit = wire_b_field(pos_fine, fit_pos0, fit_b_off, I=I_applied) * 1000 # convert T to mT

                    print("--- Wire Distance Fit Results ---")
                    print(f"Wire {axis_label}-position ({axis_label}0): {fit_pos0:.4f} ± {perr[0]:.4f} mm")
                    print(f"Ambient B-offset: {fit_b_off:.2e} ± {perr[1]:.2e} T")

                    minusR = f"{axis_label}-{fit_pos0:.2f}" if fit_pos0 > 0 else f"{axis_label}+{-fit_pos0:.2f}"

                    plt.plot(
                        pos_fine,
                        b_fit,
                        '--',
                        color='navy',
                        linewidth=2.0,
                        label=rf'1/r Fit: $\frac{{\mu_0 I}}{{2\pi ({minusR})}} + {fit_b_off:.3e}$ T'
                    )



            except Exception as fit_err:
                print(f"[Warning] 1/r Curve fit failed: {fit_err}")
        plt.title(f"B field 1/r fit vs. {axis_label} (Fixed {fixed_label} = {fixed_pos_val:.4f} mm)",
                  fontsize=13)
        plt.legend(loc="best", frameon=True, shadow=True)
    else:
        plt.title(f"Bs along fixed {fixed_label} = {fixed_pos_val:.4f} mm")


    plt.xlabel(f"{axis_label} position [um]", fontsize=12)
    plt.ylabel(r"|$\partial$B| [mT]", fontsize=12)

    plt.grid(True, linestyle="--", alpha=0.6)
    plt.show()

def plot_odmrs(freqs, sweep_results, fixed_axis_val, start_idx, end_idx):
    print("There should be ", (end_idx//every_nth_idx-start_idx//every_nth_idx+1), "ODMRS plotted")
    plt.figure(figsize=(10, 6), layout="constrained")
    # plt.figure(figsize=(20, 12), layout="constrained")

    fitted_axis_positions = []
    dip_centers_ghz = []
    udip_centers = []
    B_fitted = []
    uB_fitted = []

    colors = plt.cm.plasma(np.linspace(0, 1, end_idx-start_idx+1))



    for idx, (axis_pos, counts) in enumerate(sweep_results.items()):

        if idx < start_idx or idx > end_idx:
            # print(f"skipping over index={idx}")
            continue

        if not ((idx-start_idx) % every_nth_idx == 0):
            continue


        if (idx == start_idx and plot_Vline):
            try:
                popt, pcov, counts_norm, fitted_norm, baseline = Lfit.analyze_data(freqs, counts, max_peaks, Gaussian_subtraction=True)
                contrasts, FWHMs, dip_Freqs = Lfit.get_dip_params(popt)
                for freq in dip_Freqs:
                    plt.axvline(
                        x=freq, # change index to choose which dip to plot a vline for
                        color='red',
                        linestyle='--',
                        linewidth=1.2,
                        alpha=0.7
                        # ,
                        # label=f'{freq:.4f} GHz'
                    )

                # plt.axvline(
                #     x=dip_Freqs[labelled_dip_idx], # change index to choose which dip to plot a vline for
                #     color='red',
                #     linestyle='--',
                #     linewidth=1.2,
                #     alpha=0.7,
                #     label=f'{dip_Freqs[-1]:.4f} GHz'
                # )
            except:
                print("fitting didn't work for start_idx, not getting Vlines plotted")

        if plot_ODMR_fits:
            try:
                # Fit the ODMR trace and retrieve fit parameters along with the model curve
                # If your Lfit signature differs, adjust this call accordingly
                popt, pcov, counts_norm, fitted_norm, baseline = Lfit.analyze_data(freqs, counts, max_peaks, Gaussian_subtraction=True)
                contrasts, FWHMs, dip_Freqs = Lfit.get_dip_params(popt)
                uFWHMs, udip_Freqs = Lfit.get_dip_uncertainties(pcov)
                snrs = Lfit.get_SNRs(baseline, counts, freqs, popt)
                delta_freq = dip_Freqs[-1] - dip_Freqs[0]
                udelta_freq = np.sqrt(udip_Freqs[0]**2 + udip_Freqs[-1]**2)


                plt.plot(
                    freqs / 1e9,
                    counts_norm + offset*(idx-start_idx)/every_nth_idx,
                    label=f"{slice_axis}={axis_pos*1000:.1f}um, avg_val={np.mean(counts):.1e}",
                    # label=f"{slice_axis}={axis_pos*1000:.1f}um, idx={idx}",
                    # label=f"avg_val={np.mean(counts):.1e}",
                    color=colors[idx-start_idx],
                    linewidth=1,
                    alpha=0.7
                )


                # Plot the fitted curve on top of the raw data with matching offset
                plt.plot(
                    freqs / 1e9,
                    fitted_norm + offset*(idx-start_idx)/every_nth_idx,
                    color=colors[idx-start_idx],
                    linestyle="--",
                    linewidth=1,
                    alpha=1
                )

                # Calculate the dip minimum point coordinate
                # dip_center = dip_Freqs[labelled_dip_idx]
                dip_minimum_vals = []
                for dip_freq in dip_Freqs:
                    freq_idx = (np.abs(freqs - dip_freq*10**9)).argmin()
                    dip_minimum_val = counts_norm[freq_idx] + offset*(idx-start_idx)/every_nth_idx
                    dip_minimum_vals.append(dip_minimum_val)


                # Overlay a red dot at the fitted minimum of the dip
                plt.scatter(
                    dip_Freqs,
                    dip_minimum_vals,
                    marker="o",
                    color="red",
                    s=9,
                    edgecolor="black",
                    linewidths=0.5,
                    zorder=12
                )

                # # Print parameters to standard output for this specific spatial point
                # print(f"--- Fit Results for y = {axis_pos*1000:.1f} um ---")
                # Lfit.print_contrast_snr_FWHM(contrasts, snrs, FWHMs, dip_Freqs)
                fitted_axis_positions.append(axis_pos)
                dip_centers_ghz.append(dip_Freqs[labelled_dip_idx])
                udip_centers.append(udip_Freqs[labelled_dip_idx])
                B_fitted.append(delta_freq / (2 * Lorentzian_fit.gamma_e))
                uB_fitted.append(udelta_freq / (2 * Lorentzian_fit.gamma_e))

            except Exception as fit_error:
                # Catch fitting failures gracefully to avoid halting the full spatial sweep
                print(f"[Warning] Fit failed for y_idx={idx} with error: {fit_error}, plotting rescaled ODMR instead")
                plt.plot(
                    freqs / 1e9,
                    counts / max(counts) + offset*(idx-start_idx)/every_nth_idx,
                    # label=f"y={axis_pos*1000:.1f} um",
                    label=f"{slice_axis}={axis_pos*1000:.1f}um, avg_val={np.mean(counts):.1e}",
                    color=colors[idx-start_idx],
                    linewidth=1.5,
                    alpha=0.85
                )
        else:
            plt.plot(
                freqs / 1e9,
                counts / max(counts) + offset*(idx-start_idx)/every_nth_idx,
                # label=f"y = {axis_pos*1000:.1f} um",
                label=f"{slice_axis}={axis_pos*1000:.1f}um, avg_val={np.mean(counts):.1e}",
                color=colors[idx-start_idx],
                linewidth=1.5,
                alpha=0.85
            )



    plt.xlabel("Frequency [GHz]", fontsize=12)
    plt.ylabel("Normalized Brightness [unitless]", fontsize=12)
    plt.legend(loc="center left")

    if slice_axis == "x":
        plt.title(f"Widefield ODMR Trace Slice (Fixed y = {fixed_axis_val*1000:.1f}um, idx={region_axis_idx})", fontsize=13)
    else:
        plt.title(f"Widefield ODMR Trace Slice (Fixed x = {fixed_axis_val*1000:.1f}um), idx={region_axis_idx}", fontsize=13)
    # plt.xlim(2.9,2.925)
    # plt.ylim(0.997, 1 + len(z_sweep_results.items())*0.0002)
    # plt.grid(True, linestyle="--", alpha=0.5)

    # If there are many Y points, truncate the legend or display columns

    # plt.legend(loc="best", frameon=True, shadow=False, ncol=2, fontsize=9)

    plt.show()
    if len(dip_centers_ghz) > 0 and plot_dip_centers:
        plot_dip_vs_axis(fitted_axis_positions, dip_centers_ghz, udip_centers, fixed_axis_val)
    if len(B_fitted) > 0 and plot_BR_relationship:
        fit_and_plot_b_vs_axis(fitted_axis_positions, B_fitted, uB_fitted, fixed_axis_val)


def plot_magnet_with_slice(x_space, y_space, B_field_2D, target_axis_idx):
    """
    Plots the 2D magnetic field distribution and overlays a vertical line
    at the spatial x-coordinate corresponding to target_x_idx.
    """
    # Safeguard x-bounds and retrieve physical value
    space_to_check = y_space if slice_axis == "x" else x_space
    if target_axis_idx >= len(space_to_check) or target_axis_idx < 0:
        raise IndexError(f"Target index {target_axis_idx} is out of bounds for the selected space slice.")

    slice_axis_coord = space_to_check[target_axis_idx]

    # if target_x_idx >= len(x_space) or target_x_idx < 0:
    #     raise IndexError(f"Target index {target_x_idx} is out of bounds for x_space of size {len(x_space)}")

    # slice_axis_coord = space_to_check[target_axis_idx]

    # Establish robust colormap scaling (1st to 99th percentile) to handle hot pixels
    # vmin = np.percentile(B_field_2D, 1)
    # vmax = np.percentile(B_field_2D, 99)

    plt.figure(figsize=(8, 6), layout='constrained')
    ax = plt.gca()


    cmap = plt.cm.inferno
    cmap.set_bad('white',1.)
    mesh = plt.pcolormesh(x_space*1000, y_space*1000, B_field_2D*1000, shading='nearest', cmap=cmap)


    # Plot high-contrast indicators for the sliced region
    # axvline spans the full height of the axes
    if not use_offaxis_binning:

        if slice_axis == "x":
            bottom_left_x = x_space[region_start_idx]
            bottom_left_y = y_space[target_axis_idx]
            w_spatial_x = x_space[region_end_idx] - x_space[region_start_idx]
            w_spatial_y = y_space[min(target_axis_idx+1,len(y_space)-1)] - y_space[max(0,target_axis_idx-1)]
        else:
            bottom_left_x = x_space[target_axis_idx]
            bottom_left_y = y_space[region_start_idx]
            w_spatial_y = y_space[region_end_idx] - y_space[region_start_idx]
            w_spatial_x = x_space[min(target_axis_idx+1,len(x_space)-1)] - x_space[max(0,target_axis_idx-1)]

        rect = patches.Rectangle(
            (bottom_left_x*1000, bottom_left_y*1000),
            w_spatial_x*1000,
            w_spatial_y*1000,
            linewidth=2,
            edgecolor="green",
            facecolor="none"
        )
        ax.add_patch(rect)

    plt.colorbar(mesh, label=r'|$\partial$B| (mT)')
    plt.xlabel(r'x space ($\mu$m)')
    plt.ylabel(r'y space ($\mu$m)')
    if slice_axis == "x":
        plt.title(f'2D Magnet Image with Slice Overlay (y_ind={target_axis_idx})')
    else:
        plt.title(f'2D Magnet Image with Slice Overlay (x_ind={target_axis_idx})')

    # plt.legend(loc='upper right', framealpha=0.9)

    plt.show()


def plot_bMap_img_region(counts_3d, B_field_2D, x_space, y_space, target_axis_idx):

    x_space, y_space = x_space*1000, y_space*1000 # convert to um
    mean_image = np.mean(counts_3d, axis=-1) # average along the freq axis

    fig, (ax_img, ax_bMap) = plt.subplots(1, 2, figsize=(19, 7))


    mesh_img = ax_img.pcolormesh(
        x_space, y_space, mean_image,
        shading='nearest', cmap="gray",
        vmin=np.min(mean_image), vmax=np.max(mean_image)
    )
    fig.colorbar(mesh_img, ax=ax_img, label="Mean PL Intensity (ADC counts)")

    cmap = plt.cm.inferno
    cmap.set_bad('white',1.)
    mesh_bMap = plt.pcolormesh(x_space, y_space, B_field_2D*1000, shading='nearest', cmap=cmap)#, vmin=0.1,vmax=0.15)


    fig.colorbar(mesh_bMap, ax=ax_bMap, label=r'|$\partial$B| (mT)')



    if slice_axis == "x":
        bottom_left_x = x_space[region_start_idx]
        bottom_left_y = y_space[target_axis_idx]
        w_spatial_x = x_space[region_end_idx] - x_space[region_start_idx]
        w_spatial_y = y_space[min(target_axis_idx + 1, len(y_space) - 1)] - y_space[max(0, target_axis_idx - 1)]
    else:
        bottom_left_x = x_space[target_axis_idx]
        bottom_left_y = y_space[region_start_idx]
        w_spatial_y = y_space[region_end_idx] - y_space[region_start_idx]
        w_spatial_x = x_space[min(target_axis_idx + 1, len(x_space) - 1)] - x_space[max(0, target_axis_idx - 1)]

    rect_img = patches.Rectangle(
        (bottom_left_x, bottom_left_y),
        w_spatial_x,
        w_spatial_y,
        linewidth=2,
        edgecolor="green",
        facecolor="none"
    )
    rect_bMap = patches.Rectangle(
        (bottom_left_x, bottom_left_y),
        w_spatial_x,
        w_spatial_y,
        linewidth=2,
        edgecolor="green",
        facecolor="none"
    )

    ax_img.add_patch(rect_img)
    ax_bMap.add_patch(rect_bMap)


    ax_img.set_xlabel(r"X Position ($\mu$m)")
    ax_img.set_ylabel(r"Y Position ($\mu$m)")

    ax_bMap.set_xlabel(r"X Position ($\mu$m)")
    ax_bMap.set_ylabel(r"Y Position ($\mu$m)")

    plt.tight_layout()
    plt.show()


def main():
    #
    # desktop_dir = "C:\\Users\\NVCFM\\Desktop"
    # filepath = os.path.join(desktop_dir, "NVCFM_Data", date, f"widefield_cw_odmr_{time}.npz")
    #
    # if not os.path.exists(filepath):
    #     raise FileNotFoundError(f"Specified dataset could not be located at {filepath}")
    #
    # # Load widefield acquisition structure
    # data = np.load(filepath)
    # x_points = data["x"]
    # y_points = data["y"]
    # freqs = data["f"]
    # B_Z_overall = data["magnet"]
    # counts_2D = data["odmrs"]  # Expected shape: (X_pixels, Y_pixels, Freq_points)
    B_Z_overall, counts_2D, freqs, x_points, y_points, params = iFile.read_widefield_odmr(date, time)

    primary_points = y_points if slice_axis == "x" else x_points
    secondary_points = x_points if slice_axis == "x" else y_points

    # Check bounds of target x-slice
    if region_axis_idx >= len(primary_points) or region_axis_idx < 0:
        raise IndexError(f"Specified index {region_axis_idx} is out of bounds for the selection.")

    # Extract the coordinate value
    actual_x_val = x_points[region_axis_idx]
    if not use_offaxis_binning:
        print(f"Slicing spatial data along x_index={region_axis_idx} (x={actual_x_val*1000:.1f} um)")

    # Slice out all off-axis-scans for the single specified main axis-coordinate
    # Structure: { y_coordinate_val: 1D array of counts across frequencies }
    slice_results = {}
    for secondary_idx, secondary_val in enumerate(secondary_points):
        if use_offaxis_binning:
            # Average across the entire orthogonal axis (axis 0 if slicing x, axis 1 if slicing y)
            if slice_axis == "x":
                slice_results[secondary_val] = np.mean(counts_2D[:, secondary_idx, :], axis=0)
            else:
                slice_results[secondary_val] = np.mean(counts_2D[secondary_idx, :, :], axis=0)
        else:
            # Single pixel slice
            if slice_axis == "x":
                slice_results[secondary_val] = counts_2D[region_axis_idx, secondary_idx, :]
            else:
                slice_results[secondary_val] = counts_2D[secondary_idx, region_axis_idx, :]

    # Run the plot routine
    # plot_magnet_with_slice(x_points, y_points, B_Z_overall, region_axis_idx)
    plot_bMap_img_region(counts_2D, B_Z_overall, x_points, y_points, region_axis_idx)
    plot_odmrs(freqs, slice_results, actual_x_val,
               region_start_idx,
               region_end_idx)


if __name__ == "__main__":
    main()