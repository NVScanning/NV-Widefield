import time
import os
from enum import Enum, auto
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from zhinst.toolkit import Session

import sys
sys.path.append(os.path.abspath(".."))
from nv_setup import connection_setup as cs
import nv_widefield.helper_classes.file_interface as iFile

"""
ODMR (optically detected magnetic resonance) measurement file

can use AM, FM modulation or LSR(idk what this is, maybe laser)

this is made to work with the lock-in amp (mfli)
"""


# ----------------------------
# ODMR Mode class
# ----------------------------

class ODMRMode(Enum):
    LSR = auto()
    AM  = auto()
    FM  = auto()

    def __repr__(self):
        return f"ODMRMode.{self.name}"

    def __str__(self):
        return self.name


# CONSTANTS:
mfli_host = "192.168.91.174"
mfli_dev = "dev5867"


#PARAMS:
# sweep frequency
f_center = 2.885e9
span = 0.1e9
N = 101
# RF power
amp_dbm = -10.0
# num of averaging
n_iter = 2
# AM modulation param
mod_freq = 1.23e3
mod_depth = 100.0  # %
# FM modulation param
mod_rate = 13e3  # 2e3
mod_dev = 5.6e6
# LSR modulation, no params


mode = ODMRMode.AM  # ODMRMode.FM, ODMRMode.AM , ODMRMode.LSR
# ^ choose one of the above for modulation mode


# ----------------------------
# Connection helpers
# ----------------------------
def connect_mfli(host: str, device_id: str, demod_index: int = 0):
    # mfli is the lock-in amp
    session = Session(host)
    mfli = session.connect_device(device_id)
    print("Connected to MFLI")

    demod = mfli.demods[demod_index]
    demod.enable(1) ###todo Is this which demod we are at???
    return mfli, demod


# ----------------------------
# Sweep configuration
# ----------------------------

def compute_dwell_from_demod(demod, multiplier: float = 3.0):
    """Compute dwell time as multiplier * demod time constant."""
    tau = demod.timeconstant() # ms
    print(f"LPF time constant {tau*1e3:.1f}ms")
    return float(multiplier * tau), float(tau)

def AM_modulation(sg, mod_freq, mod_depth):
    sg.write("TYPE 0")          # 0 = AM
    sg.write("MFNC 3")          # 0 = Sine
    sg.write(f"RATE {mod_freq}")  # Hz 
    sg.write(f"ADEP {mod_depth}")  # 0–100 %
    sg.write("MODL 1")           # modulation enable

def FM_modulation(sg, mod_rate, mod_dev):
    sg.write("TYPE 1")          # 1 = FM
    sg.write("MFNC 3")          # 0 = Sine
    sg.write(f"RATE {mod_rate}")  # Hz 
    sg.write(f"FDEV {mod_dev}")  # Hz f_0 +/- delta
    sg.write("MODL 1")           # modulation enable

# ----------------------------
# Measurement
# ----------------------------


def measure_odmr(
    sg,
    demod,
    freqs: np.ndarray,
    dwell: float,
    n_iter: int = 6,
    phase_matched: bool = False
) -> np.ndarray:
    lia_signal = []
    for iter in tqdm (range(n_iter), desc="Averaging ODMR sweeps"):
        demod_vals = []
        for f in freqs:
            sg.write(f"FREQ {float(f)}")
            time.sleep(dwell)

            s = demod.sample()
            x = float(s["x"][0])
            y = float(s["y"][0])
            
            if phase_matched:
                demod_vals.append(x)
            else:
                demod_vals.append((x * x + y * y) ** 0.5)

        if iter == 0 :
            continue
        lia_signal.append(demod_vals)

    lia_signal = np.array(lia_signal, dtype=float)
    return np.mean(lia_signal, axis=0)

# ----------------------------
# Savd data & plot graph
# ----------------------------


def plot_odmr(freqs: np.ndarray, R: np.ndarray, title=None):
    # freqs in Hz, R in Volts, do unit conversion when plotting
    # R is magnitude of phase-matched signal as from LabOne software
    plt.figure(figsize=(8, 5))
    plt.plot(freqs / 1e9, R * 1000, "-o", markersize=2)
    plt.xlabel("Frequency (GHz)")
    plt.ylabel("Lock-in signal (mV)")
    if title is not None:
        plt.title(title)
    else:
        plt.title("ODMR")
    plt.grid(True)
    plt.show()
    
    
# ----------------------------
# Main
# ----------------------------
def main():
    # --------------------------------------------------------------------------------------------
    # LSR, AM, FM
    # --------------------------------------------------------------------------------------------



    f_start, f_end, freqs = cs.calc_sweep_range(f_center, span, N)
    
    # print(f"Frequency sweep: {f_start/1e9:.3f} -> {f_end/1e9:.3f} GHz (N={N})")
    print(f"Frequency range from {f_start/1e9:.3f} to {f_end/1e9:.3f}GHz")

    # ---- Connect instruments ----
    _, demod = connect_mfli(mfli_host, mfli_dev, demod_index=0)
    sg = cs.connect_sg386(cs.sg_resource)

    # ---- Timing ----
    dwell, tau = compute_dwell_from_demod(demod, multiplier=5.0) # why choose mult=5?
    print(f"Dwell time:{ dwell*1e3:.1f}ms")

    # ---- Measure ----
    cs.enable_sg386(sg, amp_dbm=amp_dbm, enable=True)
    phase_matched = True
    try:
        if mode == ODMRMode.AM:
            AM_modulation(sg, mod_freq, mod_depth)
            params = {
                "LIA mode": mode,
                "AM modulation frequency (Hz)": mod_freq,
                "AM modulation depth (%)": mod_depth,
                "n_iter": n_iter,
                "amp (dBm)": amp_dbm,
                "dwell (s)": dwell,
                "f_center (Hz)": f_center,
                "span (Hz)": span,
                "N": N
            }
        elif mode == ODMRMode.FM:
            FM_modulation   (sg, mod_rate, mod_dev)
            params = {
                "LIA mode": mode,
                "FM modulation rate (Hz)": mod_rate,
                "FM modulation deviation (Hz)": mod_dev,
                "n_iter": n_iter,
                "amp (dBm)": amp_dbm,
                "dwell (s)": dwell,
                "f_center (Hz)": f_center,
                "span (Hz)": span,
                "N": N
            }
        elif mode == ODMRMode.LSR:
            phase_matched = False
            params = {
                "LIA mode": mode,
                "n_iter": n_iter,
                "amp (dBm)": amp_dbm,
                "dwell (s)": dwell,
                "f_center (Hz)": f_center,
                "span (Hz)": span,
                "N": N
            }
        else:
            raise ValueError(f"Unsupported ODMR mode: {mode}")
        lia_signal = measure_odmr(sg, demod, freqs, dwell=dwell, n_iter=n_iter, phase_matched=False)
    finally:
        sg.write("MODL 0") 
        cs.enable_sg386(sg, amp_dbm=amp_dbm, enable=False)
        
    # TODO: somehow make the mfli phase-match automatically, because I don't think it does this on its own

    # ---- Save data ----

    iFile.save_LIA_data(freqs, lia_signal, mode, **params)
    print("measurement finished")

    plot_odmr(freqs, lia_signal, f"{mode} ODMR")
    
if __name__ == "__main__":
    main()