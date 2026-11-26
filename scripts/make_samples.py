#!/usr/bin/env python3
"""Render two deterministic simulated contact scans from an original scene."""
from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

WIDTH = 1390
HEIGHT = 440
FRAMES = 8
FIRST_GATE = 39
PITCH = 164
FRAME_TOP = 77
FRAME_BOTTOM = 324


def rounded_rect(x, y, cx, cy, width, height, radius):
    dx = np.abs(x - cx) - width / 2 + radius
    dy = np.abs(y - cy) - height / 2 + radius
    distance = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
    distance += np.minimum(np.maximum(dx, dy), 0) - radius
    return np.clip(0.5 - distance, 0, 1)


def scene(width, height, frame, variant):
    y, x = np.mgrid[0:height, 0:width].astype(float)
    nx, ny = x / width, y / height
    x = nx + 0.013 * np.sin(frame * 1.8)
    y = ny
    key = np.exp(-((x - 0.72) ** 2 / 0.16 + (y - 0.3) ** 2 / 0.24))
    vignette = np.clip(1.22 - np.hypot(nx - 0.55, (ny - 0.48) * 0.88), 0.52, 1)
    film = np.stack([18 + 57 * key, 23 + 51 * key, 27 + 30 * key], axis=-1)

    for cx, cy, rx, ry, strength in [(0.39, 0.32, 0.24, 0.36, 0.8), (0.86, 0.25, 0.2, 0.28, 1.0)]:
        arch = ((x - cx) / rx) ** 2 + ((np.minimum(y, cy) - cy) / ry) ** 2
        inner = (arch < 0.93) & (y < 0.80)
        trim = (arch < 1.14) & ~inner & (y < 0.82)
        panes = ((np.abs(x - cx) < 0.012) | (np.abs((y * 5) % 1 - .33) < .023))
        light = strength * (0.8 + 0.2 * np.cos(y * 5.8))
        film[inner] += (light[..., None] * np.array([69, 56, 30]))[inner]
        film[trim] *= 0.67
        film[panes & inner] *= 0.42
        reflection = np.exp(-(((x - cx) / rx * 1.45) ** 2 + ((y - 0.74) * 9) ** 2))
        film += reflection[..., None] * np.array([14, 11, 5])

    stairs = np.floor(np.maximum(y - 0.57 - 0.24 * x, 0) / 0.052)
    step_light = (y > 0.57 + 0.24 * x) & (stairs % 2 == 0)
    glaze = (y > 0.55) * (2 * np.cos(x * 36) + 3 * np.cos((x + y) * 24))
    film[step_light] += np.array([20, 17, 12])
    film += glaze[..., None]
    bannister = ((y - (0.72 - 0.5 * x)) > 0) & ((y - (0.733 - 0.5 * x)) < 0)
    bars = (np.mod(x * 10, 1) < 0.10) & (y > 0.72 - 0.5 * x) & (y < 0.61 + 0.24 * x)
    film[bannister | bars] *= 0.28

    lamp_x = 0.23 + 0.068 * frame
    lamp_y = 0.63 - 0.19 * frame / (FRAMES - 1) + 0.018 * np.sin(frame * 1.2)
    lantern = ((x - lamp_x) / 0.055) ** 2 + ((y - lamp_y) / 0.045) ** 2
    reflection = np.exp(-lantern * 0.15)
    film += reflection[..., None] * np.array([57, 29, 7])
    film[lantern < 1] += np.array([108, 74, 21])
    film[lantern < 0.36] += np.array([55, 57, 36])
    outline = np.asarray([13.0, 16, 19])
    head = ((x - lamp_x + .06) / .032) ** 2 + ((y - lamp_y + .11) / .032) ** 2 < 1
    coat = (abs(x - lamp_x + .06 + 0.09 * (y - lamp_y)) < .046) & (y > lamp_y - .082) & (y < lamp_y + .14)
    film[head | coat] = outline

    if variant == "lobby":
        film += np.stack([5 * np.sin(x * 4), 16 * np.cos(y * 4), 13 * np.sin((x + y) * 2)], axis=-1)
    exposure = [0.96, 0.91, 1.09, 1.0, 0.84, 0.99, 0.95, 1.12][frame]
    blurred = 0.55 + (frame == 5) * 0.95 + (variant == "lobby") * 0.3
    return gaussian_filter(film * vignette[..., None] * exposure, (blurred, blurred, 0))


def simulate(output, variant, seed):
    rng = np.random.default_rng(seed)
    shape = (HEIGHT, WIDTH)
    y, x = np.mgrid[:HEIGHT, :WIDTH].astype(float)
    variation = 4 * np.cos(x / 110) + 6 * np.sin(x / 243) + 2.3 * np.cos(y / 117)
    grain = rng.normal(0, 1.65, shape) + gaussian_filter(rng.normal(0, 12, shape), 2.6)
    outer_top = 15 + 1.5 * np.sin(x / 167) + 3.5 * np.exp(-((x - 927) / 133) ** 2)
    outer_bottom = 424 + 1.6 * np.sin(x / 173) - 1.6 * np.exp(-((x - 927) / 155) ** 2)
    film_alpha = np.clip(y - outer_top, 0, 1) * np.clip(outer_bottom - y, 0, 1)
    if variant == "lobby":
        film_alpha *= 1 - rounded_rect(x, y, 723, 15, 46, 17, 7)
    base = np.stack((61 + variation, 43 + variation * .82, 31 + variation * .70), axis=-1)
    rgb = (base - 17) * film_alpha[..., None] + 17
    for index in range(FRAMES):
        x0 = FIRST_GATE + index * PITCH + 5
        x1 = FIRST_GATE + (index + 1) * PITCH - 5
        panel = scene(x1 - x0, FRAME_BOTTOM - FRAME_TOP, index, variant)
        rgb[FRAME_TOP:FRAME_BOTTOM, x0:x1] = panel
    for x0 in np.arange(FIRST_GATE, FIRST_GATE + (FRAMES + 1) * PITCH, PITCH):
        mask = (np.abs(x - x0) <= 4) & (y >= FRAME_TOP - 3) & (y < FRAME_BOTTOM + 3)
        rgb[mask] = np.asarray([8.3, 7.2, 6.0])
    above = (y >= 69) & (y < FRAME_TOP) & (x > FIRST_GATE - 3) & (x < FIRST_GATE + FRAMES * PITCH + 4)
    below = (y >= FRAME_BOTTOM) & (y < FRAME_BOTTOM + 5) & (x > FIRST_GATE - 3) & (x < FIRST_GATE + FRAMES * PITCH + 4)
    rgb[above | below] *= 0.44

    # Buckle the visible image area while preserving realistic separation from rail holes.
    region_y = np.clip((y - FRAME_TOP) / (FRAME_BOTTOM - FRAME_TOP), 0, 1)
    curl = np.exp(-((x - 563) / 210) ** 2) * (15 * np.sin(region_y * 3.5) - 3 * region_y)
    curl += np.exp(-((x - 945) / 184) ** 2) * (6 * region_y - 3)
    if variant == "lobby":
        curl *= .18
    y_warp = 2.2 * np.sin(x / 180) * ((y >= 68) & (y <= 329))
    warped = np.empty_like(rgb)
    for channel in range(3):
        warped[:, :, channel] = map_coordinates(
            rgb[:, :, channel], [y - y_warp, x - curl * ((y >= 69) & (y < 329))], order=1
        )
    rgb = warped

    for row, cy, offset in [("A", 37, 0), ("B", 399, 2)]:
        for index in range(32):
            cx = 29 + 43 * index + offset + 1.1 * np.sin(index * 0.43)
            bump = (index >= 17) * 0.48 * (index - 17)
            cy_ref = cy + 1.3 * np.sin(index * 0.4) - (index // 13) * 0.7
            hole = rounded_rect(x, y, cx + bump, cy_ref, 19, 14, 4)
            if index == 13 and row == "A":
                chip = rounded_rect(x, y, cx + 6, cy_ref - 3, 11, 13, 3)
                hole *= 1 - chip * 0.96
            if index in (8, 19) and variant == "lobby":
                hole *= 0.17
            hi = np.stack((233 + variation, 215 + variation, 179 + variation), axis=-1)
            rgb = rgb * (1 - hole[..., None]) + hi * hole[..., None]

    for index in range(8):
        cx = 109 + index * 164
        for bar in range(6):
            if (index * 11 + bar * 19) % 7 in {1, 2, 3, 5}:
                mark = rounded_rect(x, y, cx + 3 * bar, 55 + 0.6 * np.cos(index), 1.8, 11 - (bar % 3), 0.4)
                rgb -= mark[..., None] * [27, 20, 13]
        slight = rounded_rect(x, y, cx + 28, 54, 16, 3, 1)
        rgb += slight[..., None] * [29, 22, 11]
    if variant == "stairwell":
        extra_hole = rounded_rect(x, y, 619, 38, 13, 10, 3)
        rgb += extra_hole[..., None] * [153, 129, 97]
    for i in range(7):
        wedge = (x >= 22 + i * 10) & (x < 32 + i * 10) & (y >= 49) & (y < 62)
        transmission = 0.77 * 10 ** (-i * .15) + .014
        rgb[wedge] = transmission * 255 + np.asarray([3, 0, -3])

    carrier = 356 + 2.6 * np.sin(x / 150) + 0.6 * np.cos(x / 41)
    phase = x / 27 + 0.012 * x * np.sin(x / 350)
    envelope = 4.4 + 2.2 * np.sin(x / 101)
    wave = 3.3 * np.sin(phase) + 2.6 * np.sin(x / 2.35) + 1.35 * np.sin(.69 * x)
    upper = 7.0 + wave * (0.45 + envelope / 7.6)
    lower = 7.4 + 0.84 * wave + np.sin(x / 19)
    if variant == "stairwell":
        lower = np.where((x > 658) & (x < 725), 4.9 + 2.5 * np.cos(x / 10), lower)
    zone = (x >= 15) & (x < WIDTH - 19) & (y > 337) & (y < 377)
    ink = (y >= carrier - upper) & (y <= carrier + lower) & zone
    rgb[zone] = np.asarray([38.0, 35.5, 33.0]) + variation[zone, None] * .5
    rgb[ink] = np.asarray([158.0, 149.0, 124.0]) + variation[ink, None] * 1.15
    for delta in (-17, 17):
        guide = zone & (np.abs(y - carrier + delta) < 0.57)
        rgb[guide] += [18, 17, 12]

    for cx, cy, radius, strength in [(291, 247, 4.6, 75), (580, 183, 6.2, -45), (736, 204, 2, 77), (868, 260, 5.7, -52), (1110, 126, 3.8, 85)]:
        speck = np.exp(-(((x - cx) * .94) ** 2 + ((y - cy) * 1.10) ** 2) / radius ** 2)
        rgb += speck[..., None] * [strength, strength * .92, strength * .81]
    scratch = np.exp(-((y - 146 - .19 * (x - 460)) * 1.15) ** 2)
    scratch *= (x > 449) & (x < 543) & ~((x > 494) & (x < 507))
    rgb += scratch[..., None] * [44, 38, 33]
    flare = np.exp(-((x - 805) / 16) ** 2 - ((y - 94) / 62) ** 2)
    rgb += flare[..., None] * [108, 71, 28]

    seam = 964 + 0.067 * (y - 229) + .000040 * (y - 229) ** 2
    if variant == "lobby":
        seam = 1008 - 0.047 * (y - 202)
    seam_material = (film_alpha > .85) & (abs(x - seam) < 11.4)
    rgb[seam_material] = rgb[seam_material] * .73 + [15.1, 11.3, 8.6]
    for position, strength in [(0, -31), (-10, 42), (10, 25)]:
        outline = np.exp(-((x - seam - position) / (1 + (position != 0) * .25)) ** 2)
        rgb += (outline * film_alpha)[..., None] * [strength, strength * .9, strength * .7]
    alpha = np.full(shape, 255, dtype=np.uint8)
    if variant == "stairwell":
        scuff = rounded_rect(x, y, 681, 352, 23, 13, 4)
        alpha[scuff > .55] = 0
        rgb[scuff > .55] = 0
    rgb = np.rint(np.clip(rgb + grain[..., None], 0, 255)).astype(np.uint8)
    rgba = np.dstack((rgb, alpha))
    Image.fromarray(rgba).save(output, compress_level=9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "samples")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    index = [
        {"key": "stairwell", "file": "R03-stairwell.png", "title": "R03 · Stairwell rehearsal",
         "issue": "Buckle in the middle frames, roof-light flare, and a scuffed sound band.",
         "tag": "Color contact scan", "seed": 128509},
        {"key": "lobby", "file": "R08-lobby.png", "title": "R08 · Lobby pass",
         "issue": "Missing transport holes and slight trim loss on the upper film edge.",
         "tag": "Color contact scan", "seed": 191877}
    ]
    for row in index:
        simulate(args.output / row["file"], row["key"], row["seed"])
    (args.output / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
