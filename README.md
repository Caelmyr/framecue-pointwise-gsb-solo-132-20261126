# FrameCue · Film inspection desk

FrameCue is a local browser workbench for horizontally oriented raster scans of film strips. It reads picture dividers, transport holes, visible joins, original tones and optical sound without changing the source image.

## Run

```sh
docker compose up --build -d --wait
```

Open [http://127.0.0.1:19936/](http://127.0.0.1:19936/). The Compose project uses the `work` volume for imported originals, settings and recorded inspections. `docker compose stop` stops the service; `docker compose up -d --wait` resumes it. The default published port binds to loopback. `FRAMECUE_PORT` changes that port. Set `FRAMECUE_PIP_INDEX` when the default PyPI endpoint is unavailable on your network.

For a development process on Python 3.11, install the exact versions in `requirements.txt` into a virtual environment and run `./start.sh`. The startup script reads `FRAMECUE_PYTHON`, `FRAMECUE_DATA` and `PORT`. It defaults to a local `data/` directory and loopback.

## Use a bundled original

**R03 · Stairwell rehearsal** has a curved picture band, a splice, a flare, directional marks and a locally masked sound band. **R08 · Lobby pass** has a flatter picture band, missing holes and a nicked outer edge. Both are explicitly simulated 1390 × 440 raster scans with known construction. Their exact source can be reproduced with `python scripts/make_samples.py --output <folder>` using the pinned environment. Neither sample is a photograph of an actual film roll. The generated left edge has a seven-step synthetic wedge at x 22, y 49, width 70 and height 13.

Start with **Transport → Picture gates**. The overlays and gate table use original coordinates. Select a row or click inside a gate and open **Preview Gxx**. Contact sheets preserve the pixel measurements and label each cut. **Sound → Optical sound** reads occupancy and supports gap-aware WAV audition. The track plays as an illustrative waveform at the chosen scan rate.

Each tool accepts an original-coordinate inspection box. Use **Draw box** or set its numeric bounds. Film bands can be moved independently for scans with different framing. For a line tool, enter exact A and B coordinates or pick them in the viewer. Display polarity and orientation change only the screen view. The plots, PNG crops and other evidence use the original pixels.

Use **Saved readings** to retain inputs, measurements and inspection notes. Adoption is per original and tool. Reopen a reading to work from the retained inputs, or run a new reading with current inputs. A saved reading can produce CSV and a ZIP evidence package. A docket PDF groups retained readings for the current original.

## Tools

| Area | Available operations |
| --- | --- |
| Transport | Straight picture-gate extraction and contact sheet; connected transport holes and launch pitch; film-edge width, shrinkage and original-column probe; visible splice indications and local response; edge-print grouping; leader and tail spans |
| Picture | Relative density and clipping by gate or box; line-spread and approximate MTF; endpoint-anchored motion trajectories across consecutive gates with step limits and neighborhood retests; picture-cadence comparisons; channel edge displacement; cross-section luma |
| Surface | High-pass spot and scratch map with mask; print-grain estimates over flat cells; base illumination profiles; pixel loupe with an exact nearest-pixel proof |
| Sound | Optical-width and density readings, confidence gaps, point samples and WAV audition |
| Calibration | Mapped two-original comparison and difference proof; RGB tone populations; step-wedge linearity and local slopes; film ruler with manual or measured scale |

## Formats and limits

Import single-frame PNG, JPEG, TIFF and WebP up to 32 MiB, 8192 pixels on either side and 12 million total pixels. Source bytes are immutable and identified by SHA-256. The analysis copy is EXIF-transposed to a canonical orientation and represented as 8-bit RGBA. Integer 16-bit inputs are mapped to the full 8-bit range. Alpha below 250 is unsupported for measurement; there is no interpolation across a transparent bilinear footprint.

The picture finder assumes mostly straight, approximately equally spaced dark divisions. Splice indications, localized high-pass marks, motion correlations and cadence labels require visual inspection. Relative density is numerical and has no certification against calibrated film measurements. The sound decoder serves variable-area or optical-density inspection and does not reconstruct a production audio format. Inspect horizontal film strips; orientation options change display, not the measurement axis. Establish a physical scale before using millimeter measurements. The aligned comparison tool accepts a supplied shift and scale and limits its shared box to 1.8 million source pixels. Large picture-cadence and contact-sheet work should be split into fewer than 50 and 120 visible gates, respectively.

`framecue/` holds raster, inspection, state and evidence logic. `static/` is the browser application. `samples/` contains the simulated originals. The backend line-count tool in `scripts/` excludes packaged assets and browser source.
