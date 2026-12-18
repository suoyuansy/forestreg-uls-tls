"""Aligned projections and an optional interactive Matplotlib 3D viewer."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.ndimage import gaussian_filter

from .cloud import DATA, ROOT, pairs, read
from .geometry import apply, subset

BG, PANEL, FG, MUTED = "#101c28", "#08131e", "#f1f6fa", "#acc2d2"
TLS, ULS = "#ff9960", "#48cbe8"
STAGES = ("raw", "coarse", "final")
fonts = {font.name for font in font_manager.fontManager.ttflist}
font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC",
                          "SimHei") if f in fonts), "DejaVu Sans")
plt.rcParams.update({"font.family": font, "axes.unicode_minus": False})


def label(zh, en):
    return en if font == "DejaVu Sans" else zh


def image(a, b, limits):
    left, right, bottom, top = limits
    def raster(x):
        h = np.histogram2d(x[:, 0], x[:, 1], bins=(740, 480),
                           range=((left, right), (bottom, top)))[0].T
        smooth = gaussian_filter(h, .68)
        ref = max(1., np.percentile(smooth[smooth > .02], 97)) if smooth.max() > .02 else 1.
        return np.clip((smooth / ref)**.4, 0, 1)[..., None]
    u, v = raster(a), raster(b)
    rgb = np.array([8, 19, 30]) + u*[240, 125, 58] + v*[42, 180, 210]
    return np.clip(rgb / 255, 0, 1)


def draw(plot, src, dst, report, dest):
    # Use the same sampling, bounds and physical slice at all stages.
    rng = np.random.default_rng(19)
    src, dst = [subset(p, 700000, rng) for p in (src, dst)]
    clouds = [apply(src, np.array(report["matrices"][s])) for s in STAGES]
    i, j = (0, 1) if np.ptp(dst[:, 0]) >= np.ptp(dst[:, 1]) else (1, 0)
    lo = np.min([p.min(0) for p in clouds + [dst]], axis=0)
    hi = np.max([p.max(0) for p in clouds + [dst]], axis=0)
    mid = (lo + hi) / 2
    center = np.median(clouds[-1][:, j])
    width = max((hi-lo)[i], (hi-lo)[j]*1.55, (hi-lo)[2]*1.55) * 1.05
    fig = plt.figure(figsize=(15, 9.4), facecolor=BG)
    def text(x, y, s, size, color=FG, weight="normal"):
        fig.text(x, y, s, color=color, fontsize=size, weight=weight)
    text(.04, .925, f"{plot}    " + label("森林点云配准", "Forest registration"), 24, weight="bold")
    text(.04, .883, f"{report['difficulty'].upper()}    /    {report['init']}    /    "
         + label("体素 0.20 m", "Voxel 0.20 m"), 11, MUTED)
    text(.59, .931, label("●  地基 TLS", "●  TLS"), 12, TLS)
    text(.72, .931, label("●  无人机 ULS", "●  ULS"), 12, ULS)
    text(.86, .931, label("●  投影重合", "●  Both"), 12)
    text(.59, .887, label("白色仅表示投影重合，请结合下方剖面判断。",
                           "White denotes projected overlap only."), 10, MUTED)
    names = [label("输入", "Input"), label("粗配准", "Coarse"), label("ICP 精配准", "ICP")]
    for col, (key, p) in enumerate(zip(STAGES, clouds)):
        x = .04 + .318*col
        text(x, .814, f"0{col+1}    {names[col]}", 15, weight="bold")
        q = report["quality"][key]
        err = "—" if q["rmse"] is None else f'{q["rmse"]:.3f} m'
        text(x, .776, label("覆盖率 ", "Coverage ") + f'{q["coverage"]:.1%}     RMSE  {err}', 11, MUTED)
        for k, y in ((j, .454), (2, .107)):
            ax = fig.add_axes((x, y, .288, .297), facecolor=PANEL)
            def project(z):
                if k == 2:
                    z = z[np.abs(z[:, j] - center) <= 3.]
                return z[:, [i, k]]
            lim = [mid[i] - width/2, mid[i] + width/2,
                   mid[k] - width*.324, mid[k] + width*.324]
            if k == 2:
                span = min(width, max(40., (hi[2] - lo[2]) * 1.7))
                origin = np.median(clouds[-1][:, i]) if span < width else mid[i]
                lim = [origin-span/2, origin+span/2, mid[k]-span*.324, mid[k]+span*.324]
            ax.imshow(image(project(p), project(dst), lim), origin="lower", extent=lim, aspect="equal")
            if k == j:
                for edge in (center-3, center+3):
                    ax.axhline(edge, color=FG, ls="--", lw=.7, alpha=.65)
            ax.tick_params(colors=MUTED, labelsize=8, length=2)
            for s in ax.spines.values():
                s.set_color("#32465a")
            ax.text(.02, .91, "XYZ"[i] + "XYZ"[k] + "   /   m", color=FG,
                    transform=ax.transAxes, fontsize=9, bbox=dict(facecolor=BG, edgecolor="none", alpha=.9))
    text(.04, .036, label("上排为俯视图，虚线之间为 6 m 宽的剖面。下排为剖面局部侧视图。覆盖率和内点 RMSE 的距离阈值均为 0.4 m。",
                          "Plan above, 6 m slice detail below. Coverage and inlier RMSE use a 0.4 m threshold."), 10, MUTED)
    fig.savefig(dest, dpi=150, facecolor=BG)
    plt.close(fig)


def interactive(plot, src, dst, report):
    rng = np.random.default_rng(19)
    a, b = [subset(p, 35000, rng) for p in (src, dst)]
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(projection="3d")
    state = [2 if report else 0, True, True]
    def refresh(event=None):
        if event:
            if event.key in ("1", "2", "3") and report:
                state[0] = int(event.key)-1
            elif event.key in ("t", "u"):
                i = 1 if event.key == "t" else 2
                state[i] = not state[i]
            else:
                return
        angle = ax.elev, ax.azim
        ax.clear()
        ax.view_init(*angle)
        key = STAGES[state[0]]
        x = apply(a, np.array(report["matrices"][key])) if report else a
        for visible, p, c, name in zip(state[1:], (x, b), (TLS, ULS), ("TLS", "ULS")):
            if visible:
                ax.scatter(*p.T, c=c, s=1, alpha=.65, depthshade=False, label=name)
        ax.set_box_aspect(np.ptp(np.vstack((x, b)), axis=0).clip(.1))
        ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)",
               title=f"{plot}  /  {key}     1 input    2 coarse    3 ICP    T TLS    U ULS")
        if any(state[1:]):
            ax.legend(markerscale=6)
        fig.canvas.draw_idle()
    refresh()
    fig.canvas.mpl_connect("key_press_event", refresh)
    plt.show()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python main.py view")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--plots", nargs="+")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args(argv)
    files = pairs(args.data)
    if not files:
        parser.error(f"No complete TLS/ULS pairs found in {args.data}")
    for plot in args.plots or files:
        if plot not in files:
            parser.error(f"Missing pair {plot} in {args.data}")
        path = args.runs / (plot + ".json")
        report = json.loads(path.read_text()) if path.exists() else None
        if not report and not args.show:
            print("Run registration first:", plot)
            continue
        a, b = (read(f) for f in files[plot])
        if report:
            draw(plot, a, b, report, path.with_suffix(".png"))
        if args.show:
            interactive(plot, a, b, report)
        del a, b


if __name__ == "__main__":
    main()
