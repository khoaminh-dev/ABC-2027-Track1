"""Generate the real-data figures for slides 6 and 7.

Both figures use train_01_0055 (Chute03).  EMA is evaluated continuously from
the stream start; the visible interval is cropped only after preprocessing.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
SLIDE_ROOT = Path(__file__).resolve().parents[1]
STREAM_PATH = ROOT / "data" / "streams" / "train" / "stream_01.h5"
EVENTS_PATH = ROOT / "data" / "streams_events.csv"
OUT_RANGE_BIN = SLIDE_ROOT / "assets" / "ema_range_bin_train_01_0055.png"
OUT_FRAME_DIFF = SLIDE_ROOT / "assets" / "frame_diff_train_01_0055_rms.png"

EVENT_ID = "train_01_0055"
FPS = 50.0
TAU_S = 3.0
PRE_S = 3.0
POST_S = 5.0


def read_event() -> dict[str, str]:
    with EVENTS_PATH.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["event_id"] == EVENT_ID:
                return row
    raise RuntimeError(f"Event not found: {EVENT_ID}")


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11.5,
            "axes.labelsize": 11.5,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )


def main() -> None:
    event = read_event()
    gt_start = float(event["t_start"])
    gt_end = float(event["t_end"])
    gt_duration = gt_end - gt_start
    display_start = gt_start - PRE_S
    display_end = gt_start + POST_S
    alpha = 1.0 - math.exp(-1.0 / (FPS * TAU_S))

    with h5py.File(STREAM_PATH, "r") as handle:
        time_s = handle["t"][:]
        radar_serials = handle["radar_serials"][:]
        last_index = int(np.searchsorted(time_s, display_end, side="right"))
        cir = handle["cir"][:, :last_index, :]

    shown = (time_s[:last_index] >= display_start) & (time_s[:last_index] <= display_end)
    shown_indices = np.flatnonzero(shown)
    relative_time = time_s[:last_index][shown] - gt_start

    background = cir[:, 0, :].copy()
    shown_background = np.empty((3, shown_indices.size, cir.shape[2]), dtype=np.float32)
    shown_residual = np.empty_like(shown_background)
    shown_cursor = 0
    shown_set = set(int(index) for index in shown_indices)
    for frame_index in range(1, cir.shape[1]):
        current = cir[:, frame_index, :]
        background += alpha * (current - background)
        if frame_index in shown_set:
            shown_background[:, shown_cursor] = background
            shown_residual[:, shown_cursor] = current - background
            shown_cursor += 1
    if shown_cursor != shown_indices.size:
        raise RuntimeError(f"Stored {shown_cursor} shown frames; expected {shown_indices.size}")

    shown_cir = cir[:, shown_indices, :]
    gt_mask = (relative_time >= 0.0) & (relative_time <= gt_duration)
    radar_index = int(np.flatnonzero(radar_serials == 29444)[0])
    peak_by_bin = np.max(np.abs(shown_residual[radar_index, gt_mask, :]), axis=0)
    range_bin = int(np.argmax(peak_by_bin))

    style()

    # Slide 6: actual X, B and R for the most responsive range bin of radar 29444.
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11.2, 4.1),
        dpi=220,
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0], "hspace": 0.10},
    )
    x = shown_cir[radar_index, :, range_bin]
    b = shown_background[radar_index, :, range_bin]
    r = shown_residual[radar_index, :, range_bin]
    for axis in axes:
        axis.axvspan(0.0, gt_duration, color="#F4D7D7", zorder=0)
        axis.axvline(0.0, color="#8B0000", linewidth=0.9, linestyle=":")
        axis.axvline(gt_duration, color="#8B0000", linewidth=0.9, linestyle=":")
        axis.grid(axis="y", color="#C9C9C9", linewidth=0.5)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].plot(relative_time, x, color="#C62828", linewidth=1.35, label=r"$X_t$ hiện tại")
    axes[0].plot(relative_time, b, color="#202020", linewidth=1.35, label=r"$B_t$ nền EMA")
    axes[0].set_ylabel("Biên độ CIR")
    axes[0].legend(loc="upper right", ncol=2, frameon=False)
    axes[0].text(
        gt_duration / 2,
        0.96,
        "Nhãn GT",
        transform=axes[0].get_xaxis_transform(),
        ha="center",
        va="top",
        color="#8B0000",
        fontweight="bold",
    )
    axes[1].plot(relative_time, r, color="#1565C0", linewidth=1.25)
    axes[1].axhline(0.0, color="#606060", linewidth=0.75)
    axes[1].fill_between(relative_time, 0.0, r, where=r >= 0, color="#1565C0", alpha=0.18)
    axes[1].fill_between(relative_time, 0.0, r, where=r < 0, color="#C62828", alpha=0.18)
    axes[1].set_ylabel(r"$R_t=X_t-B_t$")
    axes[1].set_xlabel("Thời gian so với thời điểm bắt đầu nhãn té (s)")
    axes[1].set_xlim(-PRE_S, POST_S)
    fig.tight_layout(pad=0.75)
    fig.savefig(OUT_RANGE_BIN, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Slide 7: instantaneous change, summarized as RMS across all 368 range bins.
    previous_indices = shown_indices - 1
    if np.any(previous_indices < 0):
        raise RuntimeError("Display interval starts at the first stream frame")
    difference = shown_cir - cir[:, previous_indices, :]
    # Signed difference at the same real range bin, for the compact three-slide explanation.
    fig, ax = plt.subplots(figsize=(11.4, 3.3), dpi=220)
    ax.axvspan(0, gt_duration, color="#F4D7D7", zorder=0)
    ax.plot(relative_time, difference[radar_index, :, range_bin] * 1000,
            color="#1565C0", linewidth=1.2)
    ax.axhline(0, color="#606060", linewidth=.7)
    ax.set_xlim(-PRE_S, POST_S)
    ax.set_xlabel("Thời gian so với bắt đầu nhãn té (s)")
    ax.set_ylabel(r"$D_t$ tại range bin 194 ($\times 10^{-3}$)")
    ax.text(gt_duration / 2, 0.97, "Nhãn té", transform=ax.get_xaxis_transform(),
            ha="center", va="top", color="#8B0000")
    ax.margins(y=.25)
    ax.grid(axis="y", color="#C9C9C9", linewidth=.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=.8)
    fig.savefig(SLIDE_ROOT / "assets" / "frame_diff_single_bin.png",
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    diff_rms = np.sqrt(np.mean(difference * difference, axis=2)) * 1_000.0

    fig, ax = plt.subplots(figsize=(11.4, 3.7), dpi=220)
    ax.axvspan(relative_time.min(), 0.0, color="#EEEEEE", zorder=0)
    ax.axvspan(0.0, gt_duration, color="#F4D7D7", zorder=0)
    ax.axvspan(gt_duration, relative_time.max(), color="#F7F7F7", zorder=0)
    colors = ["#202020", "#C62828", "#1565C0"]
    linestyles = ["-", "-", "--"]
    for index in range(3):
        ax.plot(
            relative_time,
            diff_rms[index],
            color=colors[index],
            linestyle=linestyles[index],
            linewidth=1.35,
        )
    ax.axvline(0.0, color="#8B0000", linewidth=0.9, linestyle=":")
    ax.axvline(gt_duration, color="#8B0000", linewidth=0.9, linestyle=":")
    ymax = float(np.nanmax(diff_rms))
    label_y = ymax * 1.035
    ax.text(-1.5, label_y, "Trước nhãn té", ha="center", va="bottom", fontweight="bold")
    ax.text(gt_duration / 2, label_y, "Trong nhãn té", ha="center", va="bottom", color="#8B0000", fontweight="bold")
    ax.text((gt_duration + relative_time.max()) / 2, label_y, "Sau nhãn té", ha="center", va="bottom", fontweight="bold")
    ax.set_xlim(-PRE_S, POST_S)
    ax.set_ylim(0.0, ymax * 1.15)
    ax.set_xlabel("Thời gian so với thời điểm bắt đầu nhãn té (s)")
    ax.set_ylabel(r"RMS của $D_t$ theo 368 range bins ($\times 10^{-3}$)")
    ax.grid(axis="y", color="#C9C9C9", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.8)
    fig.savefig(OUT_FRAME_DIFF, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Saved: {OUT_RANGE_BIN}")
    print(f"Saved: {OUT_FRAME_DIFF}")
    print(
        f"Event {EVENT_ID} | radar {int(radar_serials[radar_index])} | "
        f"selected range bin {range_bin} | peak |R|={float(peak_by_bin[range_bin]):.6g}"
    )


if __name__ == "__main__":
    main()
