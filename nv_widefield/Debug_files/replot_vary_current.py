"""
Plots every Bmap listed in a Vary_Current console log on one shared colour scale
(pooled 1st-99th percentile over all maps) and exports an animated GIF.

Usage: python plot_bmaps_gif.py Current_sweep.txt --out bmaps.gif
"""
import argparse
import re
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SAVE_RE = re.compile(r"Saving as:\s*(\S+\.npz)\s+in directory:\s*(.+?)\s*$")
CURRENT_RE = re.compile(r"^\s*I = ([-+]?\d+(?:\.\d+)?) mA")
MEASURE_RE = re.compile(r"measuring ODMR with")
QUOTES = "'\"\u2018\u2019\u201c\u201d"

# PARAMS:
txt_path = "C:\\Users\\NVCFM\\Desktop\\NVCFM Data\\2026-12-17\\Current_Sweep_50mA.txt"
gif_path = "C:\\Users\\NVCFM\\Desktop\\NVCFM Data\\2026-12-17\\Current_Sweep_50mA.gif"

def read_log(path):
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8-sig", errors="replace")


def parse_log(text):
    last_i, meas_currents, files = None, [], []
    for line in text.splitlines():
        m = CURRENT_RE.match(line)
        if m:
            last_i = float(m.group(1))
            continue
        if MEASURE_RE.search(line):
            meas_currents.append(last_i)
            continue
        m = SAVE_RE.search(line)
        if m:
            files.append((m.group(2).strip(QUOTES), m.group(1)))
    return files, meas_currents


def load_map(path, keep_zeros):
    with np.load(path) as f:
        keys = list(f.files)
        lower = {k.lower(): k for k in keys}
        kb = next((k for k in keys if "magnet" in k.lower()), None)
        if kb is None:
            raise KeyError(f"no Bmap array, keys are {keys}")
        B = np.array(f[kb], dtype=float)
        kx = next((lower[n] for n in ("x_space", "x_points", "x") if n in lower), None)
        ky = next((lower[n] for n in ("y_space", "y_points", "y") if n in lower), None)
        ki = next((k for k in keys if k.lower().startswith("i_applied")), None)
        x = np.array(f[kx], dtype=float) if kx else None
        y = np.array(f[ky], dtype=float) if ky else None
        current_ma = float(np.ravel(f[ki])[0]) * 1e3 if ki else None

    if x is None or y is None:
        x, y, scale, unit = np.arange(B.shape[1]), np.arange(B.shape[0]), 1.0, "pixels"
    else:
        scale, unit = 1e3, r"$\mu$m"
    if B.shape != (len(y), len(x)):
        if B.shape == (len(x), len(y)):
            B = B.T
        else:
            raise ValueError(f"Bmap shape {B.shape} does not match x/y lengths {len(x)}, {len(y)}")

    B = B * 1e3  # T -> mT
    B[~np.isfinite(B)] = np.nan
    if not keep_zeros:
        B[B == 0] = np.nan
    return dict(B=B, x=x, y=y, scale=scale, unit=unit, current=current_ma, keys=keys)


def crop_to_valid(maps):
    if len({m["B"].shape for m in maps}) != 1:
        print("warning: maps differ in shape, not cropping")
        return
    ok = np.any([np.isfinite(m["B"]) for m in maps], axis=0)
    rows, cols = np.flatnonzero(ok.any(axis=1)), np.flatnonzero(ok.any(axis=0))
    if rows.size == 0:
        return
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    for m in maps:
        m["B"], m["x"], m["y"] = m["B"][r0:r1, c0:c1], m["x"][c0:c1], m["y"][r0:r1]


def draw_frame(m, title, lo, hi):
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(7, 6), dpi=100)
    mesh = ax.pcolormesh(m["x"] * m["scale"], m["y"] * m["scale"], m["B"],
                         shading="nearest", cmap=cmap, vmin=lo, vmax=hi)
    fig.colorbar(mesh, ax=ax, extend="both", label=r"|$\partial$B| (mT)")
    ax.set_aspect("equal")
    ax.set_xlabel(f"x space ({m['unit']})")
    ax.set_ylabel(f"y space ({m['unit']})")
    ax.set_title(title)
    fig.tight_layout()
    fig.canvas.draw()
    return fig, np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def write_gif(frames, out, fps):
    sheet = Image.fromarray(np.concatenate(frames, axis=0))
    palette = sheet.quantize(256, method=Image.Quantize.MEDIANCUT)
    quant = [Image.fromarray(fr).quantize(palette=palette, dither=Image.Dither.NONE) for fr in frames]
    quant[0].save(out, save_all=True, append_images=quant[1:],
                  duration=int(1000 / fps), loop=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path, nargs="?", default=Path("Current_sweep.txt"))
    # ap.add_argument("--out", type=Path, default=Path("bmaps.gif"))
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--data-dir", type=Path, help="fallback folder if a logged file has moved")
    ap.add_argument("--keep-zeros", action="store_true",
                    help="treat B == 0 as data (default: it marks a failed fit and is ignored)")
    ap.add_argument("--crop", action="store_true",
                    help="crop frames to the bounding box of valid pixels over all maps")
    ap.add_argument("--show", action="store_true", help="also open the figures")
    ap.add_argument("log", type=Path, nargs="?",
                    default=Path(txt_path))
    ap.add_argument("--out", type=Path, default=Path(gif_path))
    args = ap.parse_args()
    if not args.show:
        plt.switch_backend("Agg")

    files, meas_currents = parse_log(read_log(args.log))
    if not files:
        raise SystemExit("no 'Saving as: ... in directory: ...' lines found in the log")
    if len(files) != len(meas_currents):
        print(f"warning: {len(files)} saved files vs {len(meas_currents)} measurements in the log, "
              "pairing currents by order")

    maps = []
    for k, (dir_str, name) in enumerate(files):
        p = Path(dir_str) / name
        if not p.exists() and args.data_dir is not None:
            p = args.data_dir / name
        if not p.exists():
            print(f"skipping, file not found: {p}")
            continue
        try:
            m = load_map(p, args.keep_zeros)
        except (KeyError, ValueError, OSError, EOFError, zipfile.BadZipFile) as e:
            print(f"skipping {name}: {e}")
            continue
        if m["current"] is None and k < len(meas_currents):
            m["current"] = meas_currents[k]
        m["name"] = name
        maps.append(m)
    if not maps:
        raise SystemExit("no usable Bmaps found")

    maps.sort(key=lambda m: float("inf") if m["current"] is None else m["current"])
    if any(m["unit"] == "pixels" for m in maps):
        print(f"warning: x/y arrays not recognised, axes are in pixels. Keys in file: {maps[0]['keys']}")
    for m in maps:
        cur = "?" if m["current"] is None else f"{m['current']:.1f}"
        print(f"  {m['name']} (I = {cur} mA): {np.isfinite(m['B']).sum()}/{m['B'].size} valid pixels")

    vals = np.concatenate([m["B"][np.isfinite(m["B"])] for m in maps])
    if vals.size == 0:
        raise SystemExit("every Bmap pixel is NaN")
    lo, hi = np.percentile(vals, [1, 99])
    print(f"{len(maps)} maps, shared range {lo:.4f} to {hi:.4f} mT (pooled 1st-99th percentile)")

    if args.crop:
        crop_to_valid(maps)

    frames = []
    for m in maps:
        title = f"I = {m['current']:.1f} mA" if m["current"] is not None else m["name"]
        fig, frame = draw_frame(m, title, lo, hi)
        frames.append(frame)
        if not args.show:
            plt.close(fig)

    write_gif(frames, args.out, args.fps)
    print(f"wrote {args.out} ({len(frames)} frames)")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()