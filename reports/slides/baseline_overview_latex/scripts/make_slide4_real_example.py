"""Create the real-data EMA-residual example used on slide 4.

The EMA is evaluated continuously from the beginning of the stream.  Only the
displayed eight-second interval is cropped afterwards, matching the baseline's
"no reset inside a window" preprocessing rule.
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
OUTPUT_PATH = SLIDE_ROOT / "assets" / "ema_tau3_train_01_0055_rms.png"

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


def main() -> None:
    event = read_event()
    gt_start = float(event["t_start"])
    gt_end = float(event["t_end"])
    display_start = gt_start - PRE_S
    display_end = gt_start + POST_S
    alpha = 1.0 - math.exp(-1.0 / (FPS * TAU_S))

    with h5py.File(STREAM_PATH, "r") as handle:
        time_s = handle["t"][:]
        radar_serials = handle["radar_serials"][:]
        last_index = int(np.searchsorted(time_s, display_end, side="right"))
        cir = handle["cir"][:, :last_index, :]

    # B_0 = X_0; subsequently B_t = alpha X_t + (1-alpha) B_{t-1}.
    background = cir[:, 0, :].copy()
    rms = np.empty((cir.shape[0], cir.shape[1]), dtype=np.float32)
    rms[:, 0] = 0.0
    for frame_index in range(1, cir.shape[1]):
        current = cir[:, frame_index, :]
        background += alpha * (current - background)
        residual = current - background
        rms[:, frame_index] = np.sqrt(np.mean(residual * residual, axis=1))

    shown = (time_s[:last_index] >= display_start) & (time_s[:last_index] <= display_end)
    relative_time = time_s[:last_index][shown] - gt_start
    shown_rms = rms[:, shown] * 1_000.0
    gt_duration = gt_end - gt_start

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
        }
    )
    fig, ax = plt.subplots(figsize=(11.4, 3.7), dpi=220)

    # Phase bands are deliberately subtle; the measured traces remain primary.
    ax.axvspan(relative_time.min(), 0.0, color="#EEEEEE", zorder=0)
    ax.axvspan(0.0, gt_duration, color="#F4D7D7", zorder=0)
    ax.axvspan(gt_duration, relative_time.max(), color="#F7F7F7", zorder=0)

    colors = ["#202020", "#C62828", "#1565C0"]
    linestyles = ["-", "-", "--"]
    for index, serial in enumerate(radar_serials):
        ax.plot(
            relative_time,
            shown_rms[index],
            color=colors[index],
            linestyle=linestyles[index],
            linewidth=1.45,
            zorder=3,
        )

    ax.axvline(0.0, color="#8B0000", linewidth=1.0, linestyle=":", zorder=2)
    ax.axvline(gt_duration, color="#8B0000", linewidth=1.0, linestyle=":", zorder=2)

    ymax = float(np.nanmax(shown_rms))
    phase_y = ymax * 1.035
    ax.text(-1.5, phase_y, "Trước nhãn té", ha="center", va="bottom", fontweight="bold")
    ax.text(gt_duration / 2, phase_y, "Trong nhãn té", ha="center", va="bottom", color="#8B0000", fontweight="bold")
    ax.text((gt_duration + relative_time.max()) / 2, phase_y, "Sau nhãn té", ha="center", va="bottom", fontweight="bold")
    ax.annotate(
        "Khoảng GT: 1,56 s",
        xy=(gt_duration / 2, ymax * 0.94),
        xytext=(gt_duration / 2, ymax * 0.94),
        ha="center",
        va="top",
        fontsize=9,
        color="#8B0000",
    )

    ax.set_xlim(-PRE_S, POST_S)
    ax.set_ylim(0, ymax * 1.15)
    ax.set_xlabel("Thời gian so với thời điểm bắt đầu nhãn té (s)")
    ax.set_ylabel(r"RMS phần dư theo 368 range bins ($\times 10^{-3}$)")
    ax.grid(axis="y", color="#BDBDBD", linewidth=0.55, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.8)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Saved: {OUTPUT_PATH}")
    print(f"Event: {EVENT_ID} | {event['fall_type']} | GT {gt_start:.2f}-{gt_end:.2f} s")
    print(f"alpha={alpha:.9f} | frames shown={int(shown.sum())}")


if __name__ == "__main__":
    main()
