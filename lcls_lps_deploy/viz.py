"""Plots. They draw only values computed by screen.py.

- geometry(): a full frame with the crop outlined, and the crop
- background(): a background and its brightest frame; peek(): one frame through the processing, with its crop,
  projections and widths
- step(): one step's median kept crop with its projections, each frame's widths, and the RF readbacks and setpoints
  and the BC1 and BC2 bunch-length signals during the step
- phases(): each PV of phases_test() or drift_test() against time
- strip(): the frames of peek_strip() as small crops with their rejections, and each kept frame's widths
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from . import pvs, screen

TIME, ENERGY = "#2a9df4", "#eb6834"
WIDTH_STYLES = {"time_fwhm_px": (TIME, "o", "-"), "time_rms_px": (TIME, "s", "--"),
                "energy_fwhm_px": (ENERGY, "o", "-"), "energy_rms_px": (ENERGY, "s", "--")}


def outline(ax, crop: screen.Crop) -> None:
    """The crop's square on a full frame."""
    if crop.x is None:
        return
    h = screen.CROP // 2
    ax.add_patch(plt.Rectangle((crop.x - h - 0.5, crop.y - h - 0.5), screen.CROP, screen.CROP, fill=False,
                               color="#eb6834", lw=1.5))


def projections(ax, image: np.ndarray, widths: dict | None) -> None:
    """The crop's time projection (along the bottom) and energy projection (along the left), scaled to a third of the
    crop, as Zihan's notebook draws them, with the FWHMs in the legend."""
    h, w = image.shape
    px, py = image.sum(axis=0), image.sum(axis=1)
    label = {} if widths is None else {"t": f" FWHM {widths['time_fwhm_px']:.1f} px",
                                       "E": f" FWHM {widths['energy_fwhm_px']:.1f} px"}
    if px.max() > 0:
        ax.plot(np.arange(w), h - px / px.max() * h / 3, color=TIME, lw=1.5, label="time" + label.get("t", ""))
    if py.max() > 0:
        ax.plot(py / py.max() * w / 3, np.arange(h), color=ENERGY, lw=1.5, label="energy" + label.get("E", ""))
    ax.legend(fontsize=8, loc="upper right")


def geometry(data: np.ndarray, crop: screen.Crop, title: str = ""):
    """Left: the whole frame as published (rows energy, columns time), with the crop outlined. Right: the crop.
    Grey scale from the 1st to the 99.9th percentile, so a few hot pixels don't set it."""
    full = np.asarray(data).reshape(screen.SHAPE) if np.size(data) == screen.SHAPE[0] * screen.SHAPE[1] \
        else np.asarray(data).reshape(1, -1)
    vmin, vmax = np.percentile(full, [1, 99.9])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.5))
    a.imshow(full, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    outline(a, crop)
    a.set_title(f"whole frame {full.shape[0]} x {full.shape[1]}, crop outlined"
                + (f"; beam on the {', '.join(crop.edges)} edge" if crop.edges else ""), fontsize=9)
    if crop.image is not None:
        b.imshow(crop.image, cmap="viridis", interpolation="nearest")
        projections(b, crop.image, None)
    b.set_title(f"crop {screen.CROP} x {screen.CROP}, background-subtracted" if crop.image is not None else "no crop",
                fontsize=9)
    for ax in (a, b):
        ax.set_xlabel("column (time)")
        ax.set_ylabel("row (energy)")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def background(image: np.ndarray, brightest: np.ndarray, title: str = ""):
    """Left: a background, as subtracted from each frame. Right: the frame with the highest pixel, where beam would
    show. Each in grey from its own 1st to 99.9th percentile."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, im, name in zip(axes, (image, brightest), ("background", "brightest frame")):
        vmin, vmax = np.percentile(im, [1, 99.9])
        fig.colorbar(ax.imshow(im, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest"), ax=ax,
                     label="counts")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("column")
        ax.set_ylabel("row")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def peek(data: np.ndarray, crop: screen.Crop, widths: dict | None, title: str = ""):
    """Left: the whole frame with the crop outlined. Right: the crop as the reading gets it, with its time and energy
    projections and FWHMs."""
    fig = geometry(data, crop, title)
    if crop.image is not None:
        projections(fig.axes[1], crop.image, widths)
    return fig


def step(record: dict, medians: dict, updates: list):
    """One step (session.step's record and its capture's updates). Top left: the median of the kept crops, with its
    projections. Top right: each frame's widths against its time in the step, kept frames filled and rejected ones
    hollow, the step reading's as lines. Middle: every update of the six RF readbacks, each minus its median, with the
    setpoints' first and last values in the title. Bottom: every update of the BC1 and BC2 bunch-length signals, each
    as its change from its median in percent, exact zeros and NaN left out. Time from the first frame, by timestamp."""
    fig = plt.figure(figsize=(13, 15))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.3, 1, 1])
    title = step_panels(fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :]),
                        fig.add_subplot(grid[2, :]), record, medians, updates)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig


def step_panels(image, widths, rf, blen, record: dict, medians: dict, updates: list, legend_size: float = 8) -> str:
    """step()'s four panels, drawn on the axes given (monitor.dashboard() draws them smaller, with `legend_size`);
    returns the step's summary, step()'s title."""
    frames = record["per_frame"]
    t0 = frames["timestamp"][0]
    t = np.array(frames["timestamp"]) - t0
    if "kept" in medians:
        image.imshow(medians["kept"], cmap="viridis", interpolation="nearest")
        projections(image, medians["kept"], record["reading"])
    image.set_title(f"median of {record['kept']} kept crops of {record['frames']} read", fontsize=9)
    for key, (colour, marker, line) in WIDTH_STYLES.items():
        values = [np.nan if w is None else w[key] for w in frames["widths"]]
        kept = np.array([r is None for r in frames["rejected"]])
        widths.plot(t[kept], np.array(values)[kept], marker, color=colour, ls="none", label=key)
        widths.plot(t[~kept], np.array(values)[~kept], marker, color=colour, mfc="none", ls="none")
        if record["reading"]:
            widths.axhline(record["reading"][key], color=colour, ls=line, lw=1)
    widths.set_yscale("log")
    widths.set_xlabel("time from the first frame (s)")
    widths.set_ylabel("width (px)")
    widths.legend(fontsize=legend_size, ncol=2)
    widths.set_title(f"rejected: {record['rejected'] or 'none'}", fontsize=9)

    for kind, name in pvs.MONITOR["RF readbacks"].items():
        s = record["rf"].get(name, {"updates": 0})
        mine = [u for u in updates if u.name == name and np.isfinite(u.value)]
        if mine and s.get("median") is not None:
            label = f"{kind} readback: median {s['median']:.3f} {pvs.WRITE[kind]['unit']}, {s['updates']} updates"
            rf.plot([max(u.timestamp - t0, 0) for u in mine], [u.value - s["median"] for u in mine], ".", ms=4,
                    label=label)
    rf.axhline(0, color="0.5", lw=1)
    rf.set_xlabel("time from the first frame (s), by timestamp")
    rf.set_ylabel("RF readback minus its median")
    rf.legend(fontsize=legend_size, ncol=2)
    rf.set_title("; ".join(f"{kind} setpoint {changed(record['rf'].get(w['pv'], {'updates': 0}))}"
                           for kind, w in pvs.WRITE.items()), fontsize=8)

    for name in pvs.BLEN:
        s = record["drift"][name]
        mine = [u for u in updates if u.name == name and u.value != 0 and np.isfinite(u.value)]
        if mine and s.get("median"):
            blen.plot([max(u.timestamp - t0, 0) for u in mine], [100 * (u.value / s["median"] - 1) for u in mine],
                      ".", ms=4, label=f"{pvs.BLEN[name]}: median {median(s)}, {s['updates']} updates")
    blen.axhline(0, color="0.5", lw=1)
    blen.set_xlabel("time from the first frame (s), by timestamp")
    blen.set_ylabel("bunch length signal,\nchange from its median (%)")
    blen.legend(fontsize=legend_size)
    tcav = [f"{name.split(':')[1]} {median(s)}" for name, s in record["tcav"].items() if name in pvs.TCAV_AMPLITUDES]
    blen.set_title("XTCAV amplitude: " + "; ".join(tcav), fontsize=8)

    r = record["reading"]
    failed = [name for name, ok in record["checks"].items() if not ok]
    return (f"step: {'valid' if record['valid'] else 'invalid (' + '; '.join(failed) + ')'}\n"
            + ("no reading" if r is None else
               f"time FWHM {r['time_fwhm_px']:.1f} px, rms {r['time_rms_px']:.1f}; energy FWHM "
               f"{r['energy_fwhm_px']:.1f} px, rms {r['energy_rms_px']:.1f}"))


def median(summary: dict) -> str:
    """A PV over a capture (acquire.summarise): its median, "NaN" if every update was, or "no update"."""
    if not summary["updates"]:
        return "no update"
    return "NaN" if summary["median"] is None else f"{summary['median']:.6g}"


def changed(summary: dict) -> str:
    """A PV over a capture (acquire.summarise): its first value, "first -> last" if it changed, or "no update"."""
    if not summary["updates"]:
        return "no update"
    first, last = summary["first"], summary["last"]
    text = ["NaN" if v is None else f"{v:.3f}" for v in (first, last)]
    return text[0] if first == last else f"{text[0]} -> {text[1]}"


def phases(updates: list, names: list[str], start: float, seconds: float):
    """For session.monitor_test: every update of each PV in `names` against time from `start`, one panel per
    kind of PV (the part of the name after the last colon). An update from before `start` (a monitor's first update is
    the PV's current value) is drawn at 0; exact zeros (BSA dropouts) are off the axis, NaN isn't drawn."""
    kinds = {}
    for name in names:
        kinds.setdefault(name.rsplit(":", 1)[1], []).append(name)
    rows = (len(kinds) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(13, 2.5 * rows + 1), sharex=True, squeeze=False)
    for ax, members in zip(axes.flat, kinds.values()):
        for name in members:
            mine = [u for u in updates if u.name == name]
            ax.plot([max(u.timestamp - start, 0) for u in mine], [u.value for u in mine], ".-", ms=3, lw=0.6,
                    drawstyle="steps-post", label=f"{name}: {len(mine)} updates")
        nonzero = [u.value for u in updates if u.name in members and u.value != 0 and np.isfinite(u.value)]
        if nonzero:
            ax.set_ylim(min(nonzero) - 0.1, max(nonzero) + 0.1)
        ax.legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel(f"time from the start of the {seconds} s (s)")
    fig.suptitle(f"{len(names)} PVs over {seconds} s", fontsize=10)
    fig.tight_layout()
    return fig


def strip(images: list, per: list, t: list, title: str = "", columns: int = 8, most: int = 24):
    """For session.peek_strip: the newest `most` crops as small images in `columns` columns, each titled with its
    time and its rejection (or its time FWHM if kept); below, each kept frame's widths against time `t` (s)."""
    shown = list(range(len(images)))[-most:]
    rows = -(-len(shown) // columns)
    fig = plt.figure(figsize=(13, 1.8 * rows + 3))
    grid = fig.add_gridspec(rows + 1, columns, height_ratios=[1] * rows + [1.6])
    for k, i in enumerate(shown):
        ax = fig.add_subplot(grid[k // columns, k % columns])
        ax.imshow(images[i], cmap="viridis", aspect="auto", interpolation="nearest")
        note = per[i]["rejected"] or f"t FWHM {per[i]['widths']['time_fwhm_px']:.0f}"
        ax.set_title(f"{t[i]:.1f} s, {note}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    widths = fig.add_subplot(grid[rows, :])
    kept = [i for i in range(len(per)) if per[i]["rejected"] is None]
    for key, (colour, marker, _) in WIDTH_STYLES.items():
        widths.plot([t[i] for i in kept], [per[i]["widths"][key] for i in kept], marker, color=colour, ls="none",
                    label=key)
    widths.set_xlabel("time from the first frame (s), by timestamp")
    widths.set_ylabel("width (px)")
    widths.legend(fontsize=8, ncol=4)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
