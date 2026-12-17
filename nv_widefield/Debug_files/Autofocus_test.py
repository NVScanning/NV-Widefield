import time
import numpy as np
import helper_classes.pco_cam_interface as pci
from nv_setup import connection_setup as cs


### PARAMS:
camera_binning = 1  # built-int pco camera binning, can only be 1,2,4
post_processing_binning = 4
focus_point_size = 400  # in physical (unbinned) pixels, diameter of circle of laser point
focus_point_centre_x, focus_point_centre_y = 980,1130  # in pixels, center of the laser point

exposure_time = 0.01 # float in S or None to autoexpose

def run_autofocus_cycle(
    cam,
    z_stage,
    autofocus_fn,
    n_cycles: int = 10,
    z_step_range_um: tuple[float, float] = (-10.0, 10.0),
    n_coarse: int = 9,
    n_fine: int = 7,
    n_avg: int = 3,
    settle_time_s: float = 0.05,
    z_start_pos: float=4,
    rng: np.random.Generator | None = None,
):
    if rng is None:
        rng = np.random.default_rng()

    images_before = []
    images_after = []
    dz_history_um = []
    print(f"Starting at Z={z_start_pos:.3f}mm")

    for idx in range(n_cycles):
        img_before = pci.read_image(cam, 1)
        images_before.append(img_before)

        dz_um = float(rng.uniform(z_step_range_um[0]/2, z_step_range_um[1]/2))
        print(f"\nCycle {idx + 1}/{n_cycles}: dz = {dz_um:+.2f} um:")
        dz_history_um.append(dz_um)
        z_start_pos = z_start_pos + dz_um/1000
        print(f"moving to Z={z_start_pos:.3f}mm")
        z_stage.move_to(z_start_pos, blocking=True)
        if settle_time_s > 0:
            time.sleep(settle_time_s)

        z_best, _ = autofocus_fn(cam, z_stage, z_start_pos+z_step_range_um[0]/1000, z_start_pos+z_step_range_um[1]/1000,
                     n_coarse, n_fine, n_avg, settle_time_s, plot=True)
        print(f"autofocus brought to Z={z_best:.3f}mm")
        z_start_pos = z_best # new start position is previous optimized position
        if settle_time_s > 0:
            time.sleep(settle_time_s)

        img_after = pci.read_image(cam, 1)
        images_after.append(img_after)

    return images_before, images_after, np.asarray(dz_history_um)


def main():
    roi, x_space, y_space = pci.get_spacial_params(camera_binning,
                                                   (focus_point_size, focus_point_centre_x, focus_point_centre_y))
    cam = pci.connect_cam(roi,camera_binning, exposure_time)
    z_motor, z_start_pos = cs.connect_motor(cs.z_mID)


    run_autofocus_cycle(
        cam=cam,
        z_stage=z_motor,
        autofocus_fn=pci.autofocus,
        n_cycles=10,
        z_step_range_um=(-10.0, 10.0),
        n_coarse=9,
        n_fine=7,
        n_avg=3,
        settle_time_s=0.1,
        z_start_pos=z_start_pos
    )


if __name__ == "__main__":
    main()