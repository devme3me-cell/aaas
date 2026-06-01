#!/usr/bin/env python3
"""Render a seamless looping HD wave animation from a still ukiyo-e image."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates


def load_rgb(path: Path, width: int, height: int) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = img.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.float32)


def displace_frame(
    base: np.ndarray,
    t: float,
    surge: float,
    intensity: float,
) -> np.ndarray:
    h, w, _ = base.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    crest = np.clip((yy / h) * 1.15, 0.0, 1.0)

    flow = surge * intensity * t / (2 * np.pi)

    dx = intensity * (
        14.0 * np.sin((yy / 72.0) + t)
        + 8.0 * np.sin((yy / 38.0) - 2.0 * t)
        + 5.0 * np.sin((xx / 95.0) + 1.4 * t)
        + 6.0 * crest * np.sin((xx / 60.0) - 2.2 * t)
        - flow / max(intensity, 1e-6)
    )
    dy = intensity * (
        7.0 * np.sin((xx / 110.0) + 1.2 * t)
        + 5.0 * np.sin((yy / 55.0) - 1.7 * t)
        + 4.0 * crest * np.cos((xx / 70.0) + 1.9 * t)
        + 2.0 * np.cos((xx + yy) / 140.0 + 0.8 * t)
    )

    map_y = np.clip(yy + dy, 0, h - 1)
    map_x = np.clip(xx + dx, 0, w - 1)

    out = np.zeros_like(base)
    for c in range(3):
        out[..., c] = map_coordinates(
            base[..., c],
            [map_y, map_x],
            order=1,
            mode="nearest",
            prefilter=False,
        )

    luminance = out.mean(axis=2)
    foam = luminance > 185.0
    shimmer = 1.0 + 0.12 * np.sin(t * 2.0 + yy / 24.0 + xx / 40.0)
    out[foam] *= shimmer[foam, np.newaxis]

    spray = luminance > 220.0
    if np.any(spray):
        drift_x = 3.5 * intensity * np.sin(t + yy / 18.0)
        drift_y = 2.0 * intensity * np.cos(t * 1.3 + xx / 22.0)
        sy = np.clip(yy + drift_y, 0, h - 1)
        sx = np.clip(xx + drift_x, 0, w - 1)
        for c in range(3):
            out[..., c][spray] = map_coordinates(
                base[..., c],
                [sy[spray], sx[spray]],
                order=1,
                mode="nearest",
                prefilter=False,
            )

    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--surge", type=float, default=36.0)
    parser.add_argument("--intensity", type=float, default=1.35)
    args = parser.parse_args()

    base = load_rgb(args.input, args.width, args.height)
    frame_count = int(args.fps * args.seconds)
    frames = []
    for i in range(frame_count):
        t = 2.0 * np.pi * (i / frame_count)
        frames.append(
            displace_frame(base, t, surge=args.surge, intensity=args.intensity)
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(
        args.output,
        np.stack(frames, axis=0),
        fps=args.fps,
        codec="libx264",
        quality=9,
        pixelformat="yuv420p",
        output_params=["-crf", "16", "-preset", "slow", "-movflags", "+faststart"],
    )
    print(f"Wrote {args.output} ({frame_count} frames @ {args.fps} fps)")


if __name__ == "__main__":
    main()
