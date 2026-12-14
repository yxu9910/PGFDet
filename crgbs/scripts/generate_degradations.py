#!/usr/bin/env python3
"""Deterministic physical underwater degradation generator for the C-RGBS benchmark.

Reconstructs the exact C-RGBS degraded RGB (Level-1, Level-2, and unseen Level-3)
and degraded sonar (Level-1 and Level-2 on raw range-beam arrays, plus optional
Cartesian sonar re-rendering) strictly from the upstream UXO dataset recordings
(Dahn et al., OCEANS 2024; https://zenodo.org/records/13778485).

No target bounding boxes or masks are ever used during degradation synthesis.

Example:
    python crgbs/scripts/generate_degradations.py \
        --uxo-root /path/to/uxo_zenodo_export \
        --manifest crgbs/splits/frame_manifest.jsonl \
        --out-dir /path/to/crgbs_generated \
        --uxo-repo /path/to/uxo-dataset2024   # optional, needed for Cartesian .png rendering
"""
from __future__ import annotations

import argparse
import concurrent.futures
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Dict, List, Mapping, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

UWCNN_WATER_TYPES: Dict[str, Tuple[float, float, float]] = {
    "type_I": (0.85, 0.961, 0.982),
    "type_IA": (0.84, 0.955, 0.975),
    "type_IB": (0.83, 0.950, 0.968),
    "type_II": (0.80, 0.925, 0.940),
    "type_III": (0.75, 0.885, 0.890),
    "type_1": (0.75, 0.885, 0.875),
    "type_3": (0.71, 0.820, 0.800),
    "type_5": (0.67, 0.730, 0.670),
    "type_7": (0.62, 0.610, 0.500),
    "type_9": (0.55, 0.460, 0.290),
}


def stable_seed(base_seed: int, split: str, basename: str, tag: str) -> int:
    payload = f"{base_seed}|{split}|{basename}|{tag}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def _seeded_rngs(seed: int) -> Tuple[random.Random, np.random.Generator]:
    seed = int(seed) & 0xFFFFFFFFFFFFFFFF
    py_seed = seed & 0xFFFFFFFF
    np_seed = seed ^ 0x9E3779B97F4A7C15
    return random.Random(py_seed), np.random.default_rng(np_seed)


def _normalized_smooth_map(
    height: int,
    width: int,
    rng: np.random.Generator,
    grid_divisor: int,
    sigma_divisor: float,
) -> np.ndarray:
    grid_h = max(6, height // grid_divisor)
    grid_w = max(6, width // grid_divisor)
    field = rng.random((grid_h, grid_w), dtype=np.float32)
    field = cv2.resize(field, (width, height), interpolation=cv2.INTER_CUBIC)
    sigma = max(6.0, min(height, width) / sigma_divisor)
    field = cv2.GaussianBlur(field, (0, 0), sigma)
    field -= float(field.min())
    field /= float(field.max()) + 1e-6
    return field.astype(np.float32)


# ---------------------------------------------------------------------------
# RGB Degradations: Level-1 (Moderate), Level-2 (Severe), Level-3 (Unseen)
# ---------------------------------------------------------------------------

def _pseudo_depth_vertical_luminance(rgb: np.ndarray, np_rng: np.random.Generator) -> np.ndarray:
    h, w = rgb.shape[:2]
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    vertical = np.repeat(yy, w, axis=1)
    lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    inv_lum = cv2.GaussianBlur(1.0 - lum, (0, 0), max(5.0, min(h, w) / 90.0))

    gh, gw = max(8, h // 32), max(8, w // 32)
    low_freq = np_rng.random((gh, gw), dtype=np.float32)
    low_freq = cv2.resize(low_freq, (w, h), interpolation=cv2.INTER_CUBIC)
    low_freq = cv2.GaussianBlur(low_freq, (0, 0), max(8.0, min(h, w) / 28.0))
    low_freq -= float(low_freq.min())
    low_freq /= float(low_freq.max()) + 1e-6

    depth = 0.55 * vertical + 0.30 * inv_lum + 0.15 * low_freq
    depth -= float(depth.min())
    depth /= float(depth.max()) + 1e-6
    return np.clip(depth, 0.0, 1.0).astype(np.float32)


def degrade_rgb_level1(
    image_bgr: np.ndarray,
    seed: int,
    water_types: Sequence[str] = ("type_3",),
    water_weights: Sequence[float] = (1.0,),
    deep_range: Tuple[float, float] = (3.0, 5.0),
    horizon_range: Tuple[float, float] = (0.5, 15.0),
    veil_strength_range: Tuple[float, float] = (0.10, 0.30),
) -> np.ndarray:
    """Level-1 RGB: Beer-Lambert / Jaffe-McGlamery turbidity model with spatially varying veiling."""
    py_rng, np_rng = _seeded_rngs(seed)
    water_type = py_rng.choices(list(water_types), weights=list(water_weights), k=1)[0]
    deep = py_rng.uniform(deep_range[0], deep_range[1])
    horizon = py_rng.uniform(horizon_range[0], horizon_range[1])
    veil_strength = py_rng.uniform(veil_strength_range[0], veil_strength_range[1])

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    depth = _pseudo_depth_vertical_luminance(rgb, np_rng)
    type_rgb = np.asarray(UWCNN_WATER_TYPES[water_type], dtype=np.float32)

    ambient = 1.5 * (type_rgb ** deep)
    trans = type_rgb.reshape(1, 1, 3) ** (depth[..., None] * horizon)
    direct = ambient.reshape(1, 1, 3) * rgb * trans
    veil = (1.0 - trans) * ambient.reshape(1, 1, 3)

    h, w = depth.shape
    veil_noise = _normalized_smooth_map(h, w, np_rng, grid_divisor=20, sigma_divisor=18.0)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    veil_factor = (1.0 + veil_strength * (veil_noise - 0.5) * 2.0) * (0.92 + 0.16 * yy)
    veil_factor = np.clip(veil_factor, 0.35, 1.85)[..., None]
    degraded = np.clip(direct + veil * veil_factor, 0.0, 1.0)
    return cv2.cvtColor((degraded * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)


def degrade_rgb_level2(
    rgb_level1_bgr: np.ndarray,
    seed: int,
    severity_min: float = 0.55,
    severity_max: float = 0.95,
) -> np.ndarray:
    """Level-2 RGB: Non-uniform turbidity, forward-scattering blur, particle backscatter, and sensor noise."""
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
    severity = float(severity_min + (severity_max - severity_min) * float(rng.beta(2.2, 1.8)))

    image = rgb_level1_bgr.astype(np.float32) / 255.0
    h, w = image.shape[:2]
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    medium_field = _normalized_smooth_map(h, w, rng, grid_divisor=26, sigma_divisor=18.0)
    scatter_field = _normalized_smooth_map(h, w, rng, grid_divisor=34, sigma_divisor=24.0)

    radial = np.sqrt((xx - 0.50) ** 2 + (yy - 0.58) ** 2).astype(np.float32)
    radial /= float(radial.max()) + 1e-6
    cloud_alpha = np.clip(
        (0.045 + 0.055 * severity) + (0.13 + 0.24 * severity) * (0.50 * medium_field + 0.32 * yy + 0.18 * radial),
        0.0,
        0.42,
    )
    water_light_bgr = np.asarray([0.66, 0.70, 0.54], dtype=np.float32).reshape(1, 1, 3)
    image = image * (1.0 - cloud_alpha[..., None]) + water_light_bgr * cloud_alpha[..., None]

    scatter_sigma = 1.25 + 3.55 * severity
    scatter_mix = 0.31 + 0.45 * severity
    blurred = cv2.GaussianBlur(image, (0, 0), scatter_sigma)
    scatter_mask = scatter_mix * np.clip(0.30 + 0.42 * yy + 0.28 * scatter_field, 0.0, 1.0)
    image = image * (1.0 - scatter_mask[..., None]) + blurred * scatter_mask[..., None]

    plume_field = _normalized_smooth_map(h, w, rng, grid_divisor=18, sigma_divisor=13.0)
    plume_gate = np.clip((plume_field - 0.42) / 0.58, 0.0, 1.0)
    plume_mix = (0.20 + 0.34 * severity) * plume_gate
    wide_blur = cv2.GaussianBlur(image, (0, 0), scatter_sigma * 2.4)
    image = image * (1.0 - plume_mix[..., None]) + wide_blur * plume_mix[..., None]
    plume_light = (0.55 + 0.45 * scatter_field) * plume_mix
    image = image * (1.0 - 0.46 * plume_light[..., None]) + water_light_bgr * (0.46 * plume_light[..., None])

    illum = cv2.GaussianBlur(image, (0, 0), sigmaX=max(5.0, w / 95.0), sigmaY=max(5.0, h / 95.0))
    image = illum + (image - illum) * (0.70 - 0.29 * severity)

    illum_gain = (1.0 - (0.10 + 0.18 * severity) * radial) * (0.92 + 0.12 * (medium_field - 0.5))
    image *= illum_gain[..., None]

    # Particle backscatter
    megapixels = (h * w) / 1_000_000.0
    count = int(round(megapixels * (28.0 + 58.0 * severity)))
    if count > 0:
        particles = np.zeros((h, w), dtype=np.float32)
        amp_high = 0.09 + 0.08 * severity
        for _ in range(count):
            x = int(rng.integers(0, w))
            y = int(rng.integers(0, h))
            rad = int(rng.integers(1, 4 if severity < 0.85 else 5))
            amp = float(rng.uniform(0.035, amp_high))
            cv2.circle(particles, (x, y), rad, amp, thickness=-1, lineType=cv2.LINE_AA)
        particles = cv2.GaussianBlur(particles, (0, 0), 0.55 + 0.85 * severity)
        tint_bgr = np.asarray([0.78, 0.88, 0.72], dtype=np.float32).reshape(1, 1, 3)
        image = np.clip(image + particles[..., None] * tint_bgr, 0.0, 1.0)

    poisson_peak = max(120.0, 430.0 - 190.0 * severity)
    image = rng.poisson(np.clip(image, 0.0, 1.0) * poisson_peak).astype(np.float32) / poisson_peak
    image += rng.normal(0.0, (0.65 + 1.25 * severity) / 255.0, image.shape).astype(np.float32)
    return np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)


def degrade_rgb_level3(
    image_bgr: np.ndarray,
    seed: int,
    severity_min: float = 0.55,
    severity_max: float = 0.95,
) -> np.ndarray:
    """Level-3 RGB (unseen near-zero visibility): Dense turbidity + low-light sensor noise."""
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
    sev = float(severity_min + (severity_max - severity_min) * float(rng.beta(2.0, 2.0)))

    img = image_bgr.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    radial = np.sqrt((xx - 0.50) ** 2 + (yy - 0.56) ** 2).astype(np.float32)
    radial /= float(radial.max()) + 1e-6

    field_turb = _normalized_smooth_map(h, w, rng, grid_divisor=20, sigma_divisor=14.0)
    field_plume = _normalized_smooth_map(h, w, rng, grid_divisor=14, sigma_divisor=11.0)
    field_scat = _normalized_smooth_map(h, w, rng, grid_divisor=28, sigma_divisor=20.0)

    depth_field = 4.2 + 3.2 * sev + 1.6 * (0.45 * yy + 0.35 * field_turb + 0.20 * radial)
    c_bgr = np.array(
        [rng.uniform(0.30, 0.40), rng.uniform(0.22, 0.30), rng.uniform(0.42, 0.56)],
        dtype=np.float32,
    ).reshape(1, 1, 3)
    trans = np.clip(np.exp(-c_bgr * depth_field[..., None]).astype(np.float32), 0.05, 0.45)

    water_light_bgr = np.array(
        [rng.uniform(0.24, 0.36), rng.uniform(0.36, 0.48), rng.uniform(0.28, 0.40)],
        dtype=np.float32,
    ).reshape(1, 1, 3)
    img = img * trans + water_light_bgr * (1.0 - trans)

    scatter_sigma = 4.5 + 7.5 * sev
    blurred = cv2.GaussianBlur(img, (0, 0), scatter_sigma)
    scatter_mix = np.clip((0.55 + 0.35 * sev) * (0.45 + 0.35 * yy + 0.20 * field_scat), 0.0, 0.94)
    img = img * (1.0 - scatter_mix[..., None]) + blurred * scatter_mix[..., None]

    plume_gate = np.clip((field_plume - 0.28) / 0.72, 0.0, 1.0)
    plume_mix = np.clip((0.35 + 0.45 * sev) * plume_gate, 0.0, 0.85)
    wide_blur = cv2.GaussianBlur(img, (0, 0), scatter_sigma * 2.2)
    img = img * (1.0 - plume_mix[..., None]) + wide_blur * plume_mix[..., None]
    veil_plume = np.clip((0.40 + 0.38 * sev) * (0.40 + 0.60 * field_plume), 0.0, 0.82)
    img = img * (1.0 - veil_plume[..., None]) + water_light_bgr * veil_plume[..., None]

    illum = cv2.GaussianBlur(img, (0, 0), sigmaX=max(8.0, w / 70.0), sigmaY=max(8.0, h / 70.0))
    img = illum + (img - illum) * float(0.48 - 0.28 * sev)

    vignette = (1.0 - (0.18 + 0.22 * sev) * radial) * (0.88 + 0.18 * (field_turb - 0.5))
    img *= np.clip(vignette, 0.45, 1.05)[..., None]

    megapixels = (h * w) / 1_000_000.0
    p_count = int(round(megapixels * (110.0 + 180.0 * sev)))
    particles = np.zeros((h, w), dtype=np.float32)
    xs = rng.integers(0, w, size=p_count)
    ys = rng.integers(0, h, size=p_count)
    radii = rng.integers(1, 5, size=p_count)
    amps = rng.uniform(0.03, 0.11 + 0.08 * sev, size=p_count)
    for x, y, rad, amp in zip(xs, ys, radii, amps):
        cv2.circle(particles, (int(x), int(y)), int(rad), float(amp), thickness=-1, lineType=cv2.LINE_AA)
    particles = cv2.GaussianBlur(particles, (0, 0), 0.8 + 1.1 * sev)
    p_tint = np.array([0.68, 0.82, 0.74], dtype=np.float32).reshape(1, 1, 3)
    img = np.clip(img + particles[..., None] * p_tint, 0.0, 1.0)

    poisson_peak = max(22.0, 95.0 - 65.0 * sev)
    img = rng.poisson(np.clip(img, 0.0, 1.0) * poisson_peak).astype(np.float32) / poisson_peak
    img += rng.normal(0.0, (4.5 + 6.5 * sev) / 255.0, img.shape).astype(np.float32)
    return np.round(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Sonar Degradations on Native Range-Beam Arrays (Level-1 & Level-2)
# ---------------------------------------------------------------------------

def degrade_sonar_raw_pgm(
    raw_pgm: np.ndarray,
    profile: str,
    seed: int,
    frame_meta: Mapping | None = None,
) -> np.ndarray:
    """Degrade raw ARIS polar range-beam array (profile='medium' for Level-1, 'strong' for Level-2)."""
    py_rng, _ = _seeded_rngs(seed)
    if profile == "medium":
        p = {
            "speckle_shape": py_rng.uniform(12.0, 24.0),
            "gauss": py_rng.uniform(1.4, 4.0),
            "range_slope": py_rng.uniform(0.10, 0.28),
            "reverb": py_rng.uniform(0.05, 0.14),
            "band_reverb": py_rng.uniform(0.08, 0.18),
            "beam_stripe": py_rng.uniform(0.02, 0.07),
            "beam_bias": py_rng.uniform(0.5, 1.5),
            "dropout": py_rng.uniform(0.0, 0.03),
            "beam_drop_spans": py_rng.randint(1, 4),
            "beam_drop_width": py_rng.randint(5, 12),
            "beam_drop_strength": py_rng.uniform(0.22, 0.48),
            "ghost_strength": py_rng.uniform(0.06, 0.14),
            "ghost_shift": py_rng.randint(12, 28),
            "blob_count": py_rng.randint(2, 6),
            "blob_strength": py_rng.uniform(0.14, 0.28),
            "range_blur": py_rng.uniform(0.35, 1.1),
            "beam_blur": py_rng.uniform(0.08, 0.30),
            "gamma": py_rng.uniform(1.03, 1.11),
        }
    elif profile == "strong":
        p = {
            "speckle_shape": py_rng.uniform(6.0, 14.0),
            "gauss": py_rng.uniform(3.5, 7.5),
            "range_slope": py_rng.uniform(0.22, 0.42),
            "reverb": py_rng.uniform(0.12, 0.24),
            "band_reverb": py_rng.uniform(0.16, 0.30),
            "beam_stripe": py_rng.uniform(0.06, 0.12),
            "beam_bias": py_rng.uniform(1.2, 2.8),
            "dropout": py_rng.uniform(0.02, 0.07),
            "beam_drop_spans": py_rng.randint(2, 5),
            "beam_drop_width": py_rng.randint(8, 18),
            "beam_drop_strength": py_rng.uniform(0.10, 0.28),
            "ghost_strength": py_rng.uniform(0.12, 0.24),
            "ghost_shift": py_rng.randint(20, 42),
            "blob_count": py_rng.randint(4, 10),
            "blob_strength": py_rng.uniform(0.24, 0.42),
            "range_blur": py_rng.uniform(0.9, 1.8),
            "beam_blur": py_rng.uniform(0.20, 0.45),
            "gamma": py_rng.uniform(1.10, 1.20),
        }
    else:
        raise ValueError(f"Unsupported sonar profile: {profile}")

    py_rng, np_rng = _seeded_rngs(seed)
    gray = cv2.cvtColor(raw_pgm, cv2.COLOR_BGR2GRAY) if raw_pgm.ndim == 3 else raw_pgm
    img = gray.astype(np.float32) / 255.0
    h, w = img.shape[:2]

    if frame_meta is not None:
        try:
            speed = float(frame_meta["SoundSpeed"])
            sample_delay = float(frame_meta["SampleStartDelay"])
            sample_period = float(frame_meta["SamplePeriod"])
            idx = np.arange(h, dtype=np.float32)
            ranges_m = sample_delay * 1e-6 * speed / 2.0 + sample_period * (idx + 0.5) * 1e-6 * speed / 2.0
            rmin, rmax = float(ranges_m.min()), float(ranges_m.max())
            range_norm = ((ranges_m - rmin) / max(rmax - rmin, 1e-6)).astype(np.float32)[:, None]
        except Exception:
            range_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    else:
        range_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]

    img *= np.exp((range_norm - 0.5) * p["range_slope"]).astype(np.float32)

    beam_gain = 1.0 + np_rng.normal(0.0, p["beam_stripe"], (1, w)).astype(np.float32)
    img *= np.clip(beam_gain, 0.45, 1.85)
    img += np_rng.normal(0.0, p["beam_bias"] / 255.0, (1, w)).astype(np.float32)

    for _ in range(int(max(0, round(p["beam_drop_spans"])))):
        span_w = int(max(1, round(np_rng.integers(1, max(2, int(p["beam_drop_width"]) + 1)))))
        start = int(np_rng.integers(0, max(1, w - span_w + 1)))
        strength = float(np_rng.uniform(0.05, max(0.06, p["beam_drop_strength"])))
        img[:, start : start + span_w] *= strength

    speckle = np_rng.gamma(p["speckle_shape"], 1.0 / p["speckle_shape"], img.shape).astype(np.float32)
    img *= speckle

    haze = cv2.GaussianBlur(img, (0, 0), sigmaX=max(0.5, w / 42.0), sigmaY=max(2.5, h / 64.0))
    img = img * (1.0 - p["reverb"]) + haze * p["reverb"]

    for _ in range(2):
        band_h = int(np_rng.integers(max(4, h // 18), max(5, h // 7)))
        start = int(np_rng.integers(0, max(1, h - band_h + 1)))
        sl = slice(start, min(h, start + band_h))
        local_haze = cv2.GaussianBlur(img[sl], (0, 0), sigmaX=max(0.5, w / 28.0), sigmaY=max(1.2, band_h / 2.5))
        band_floor = float(np_rng.uniform(0.05, 0.20) * p["band_reverb"])
        img[sl] = img[sl] * (1.0 - p["band_reverb"]) + local_haze * p["band_reverb"] + band_floor

    img += np_rng.normal(0.0, p["gauss"] / 255.0, img.shape).astype(np.float32)

    shift = int(max(1, round(p["ghost_shift"])))
    if shift < h:
        ghost = np.zeros_like(img)
        bright = np.clip(img - np.quantile(img, 0.80), 0.0, None)
        ghost[shift:] = bright[:-shift]
        ghost = cv2.GaussianBlur(ghost, (0, 0), sigmaX=max(0.3, w / 120.0), sigmaY=max(0.8, shift / 6.0))
        img += ghost * p["ghost_strength"]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(int(round(p["blob_count"]))):
        cy, cx = float(np_rng.integers(0, h)), float(np_rng.integers(0, w))
        ry = float(np_rng.integers(max(2, h // 80), max(3, h // 18)))
        rx = float(np_rng.integers(max(1, w // 80), max(2, w // 18)))
        amp = float(np_rng.uniform(0.4, 1.0) * p["blob_strength"])
        img += np.exp(-(((yy - cy) / max(1.0, ry)) ** 2 + ((xx - cx) / max(1.0, rx)) ** 2) * 0.5).astype(np.float32) * amp

    if p["dropout"] > 0:
        cols = np_rng.random(w) < p["dropout"]
        if cols.any():
            img[:, cols] *= py_rng.uniform(0.05, 0.35)

    img = cv2.GaussianBlur(img, (0, 0), sigmaX=max(1e-6, p["beam_blur"]), sigmaY=max(1e-6, p["range_blur"]))
    img = np.power(np.clip(img, 0.0, 1.0), p["gamma"])
    return np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Optional Polar-to-Cartesian Rendering (requires dfki-ric/uxo-dataset2024)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _load_aris_defs(uxo_repo_str: str):
    scripts_dir = str((Path(uxo_repo_str) / "scripts").resolve())
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from common.aris_definitions import (  # type: ignore
        BeamWidthsAris3000_64,
        BeamWidthsAris3000_128,
        get_beamcount_from_pingmode,
    )
    return get_beamcount_from_pingmode, BeamWidthsAris3000_64, BeamWidthsAris3000_128


@lru_cache(maxsize=64)
def _build_polar2_lut(
    pingmode: int,
    bin_count: int,
    speed_of_sound: float,
    sample_start_delay: float,
    sample_period: float,
    frame_res: int,
    uxo_repo_str: str,
) -> Tuple[np.ndarray, int]:
    get_beamcount, beam_64, beam_128 = _load_aris_defs(uxo_repo_str)
    beam_count = int(get_beamcount(pingmode))
    beam_angles = beam_64 if beam_count == 64 else beam_128

    window_start = sample_start_delay * 1e-6 * speed_of_sound / 2.0
    window_length = sample_period * (bin_count + 1) * 1e-6 * speed_of_sound / 2.0
    range_end = window_start + window_length
    beam_range = beam_angles[-1][2] - beam_angles[0][1]
    frame_half_w = range_end * np.tan(np.deg2rad(beam_range / 2.0))

    frame_l_n = int(np.ceil(range_end * frame_res))
    frame_w_n = int(np.ceil(frame_half_w * 2.0 * frame_res))
    idx_map = np.zeros((frame_l_n, frame_w_n), dtype=np.int32)
    center = np.array([frame_w_n / 2.0, frame_l_n], dtype=np.float64)

    for b_idx in range(beam_count):
        sa = np.deg2rad(-beam_angles[b_idx][1] + 90.0)
        ca = np.deg2rad(-beam_angles[b_idx][0] + 90.0)
        ea = np.deg2rad(-beam_angles[b_idx][2] + 90.0)
        cs, ss = np.cos(sa) * frame_res, -np.sin(sa) * frame_res
        cc, sc = np.cos(ca) * frame_res, -np.sin(ca) * frame_res
        ce, se = np.cos(ea) * frame_res, -np.sin(ea) * frame_res
        for r_idx in range(bin_count):
            r0 = window_start + sample_period * r_idx * 1e-6 * speed_of_sound / 2.0
            r1 = window_start + sample_period * (r_idx + 1) * 1e-6 * speed_of_sound / 2.0
            pts = np.array(
                [
                    [int(np.floor(r1 * cs + center[0])), int(np.ceil(r1 * ss + center[1]))],
                    [int(np.round(r1 * cc + center[0])), int(np.ceil(r1 * sc + center[1]))],
                    [int(np.ceil(r1 * ce + center[0])), int(np.ceil(r1 * se + center[1]))],
                    [int(np.ceil(r0 * ce + center[0])), int(np.floor(r0 * se + center[1]))],
                    [int(np.round(r0 * cc + center[0])), int(np.floor(r0 * sc + center[1]))],
                    [int(np.floor(r0 * cs + center[0])), int(np.floor(r0 * ss + center[1]))],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(idx_map, [pts], int(r_idx * beam_count + b_idx + 1))

    return cv2.flip(idx_map, 1), beam_count


def render_polar_to_cartesian(raw_pgm: np.ndarray, frame_meta: Mapping, uxo_repo: Path, frame_res: int = 1000) -> np.ndarray:
    pingmode = int(frame_meta["PingMode"])
    bin_count = int(frame_meta["SamplesPerBeam"])
    idx_map, beam_count = _build_polar2_lut(
        pingmode, bin_count, float(frame_meta["SoundSpeed"]),
        float(frame_meta["SampleStartDelay"]), float(frame_meta["SamplePeriod"]),
        frame_res, str(uxo_repo.resolve()),
    )
    lut = np.empty(bin_count * beam_count + 1, dtype=np.uint8)
    lut[0] = 0
    lut[1:] = raw_pgm[:bin_count, :beam_count].reshape(-1)
    return lut[idx_map]


def _write_img(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suf = path.suffix.lower()
    if suf == ".jpg":
        ok, enc = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    elif suf == ".png":
        ok, enc = cv2.imencode(".png", arr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    elif suf == ".pgm":
        ok, enc = cv2.imencode(".pgm", arr)
    else:
        raise ValueError(f"Unsupported suffix: {suf}")
    if not ok:
        raise RuntimeError(f"Failed encoding {path}")
    path.write_bytes(enc.tobytes())


@lru_cache(maxsize=64)
def _load_frame_meta_csv(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path).set_index("FrameIndex", drop=False)


def _process_one(task: Tuple[dict, str, str, str | None, int, int]) -> str:
    cv2.setNumThreads(1)
    row, uxo_root_s, out_dir_s, uxo_repo_s, seed_v27, seed_lv3 = task
    uxo_root, out_dir = Path(uxo_root_s), Path(out_dir_s)
    uxo_repo = Path(uxo_repo_s) if uxo_repo_s else None

    sp, base = row["split"], row["basename"]
    rgb_clean = cv2.imread(str(uxo_root / row["uxo_rel_rgb"]), cv2.IMREAD_COLOR)
    if rgb_clean is None:
        raise FileNotFoundError(uxo_root / row["uxo_rel_rgb"])

    # RGB Level-1 & Level-2
    rgb_lv1 = degrade_rgb_level1(rgb_clean, stable_seed(seed_v27, sp, base, "rgb_uwcnn_type3"))
    _write_img(out_dir / "rgb_level1" / sp / f"{base}.jpg", rgb_lv1)
    rgb_lv2 = degrade_rgb_level2(rgb_lv1, stable_seed(seed_v27, sp, base, "rgb_composite_severe_v2"))
    _write_img(out_dir / "rgb_level2" / sp / f"{base}.jpg", rgb_lv2)

    # RGB Level-3 (held-out val/test only)
    if sp in ("val", "test"):
        rgb_lv3 = degrade_rgb_level3(rgb_clean, stable_seed(seed_lv3, sp, base, "rgb_extreme_blind_v1"))
        _write_img(out_dir / "rgb_level3" / sp / f"{base}.jpg", rgb_lv3)

    # Sonar Level-1 & Level-2 on raw polar arrays
    pgm_clean = cv2.imread(str(uxo_root / row["uxo_rel_sonar_raw"]), cv2.IMREAD_GRAYSCALE)
    if pgm_clean is None:
        raise FileNotFoundError(uxo_root / row["uxo_rel_sonar_raw"])
    meta_df = _load_frame_meta_csv(str(uxo_root / row["uxo_rel_frame_meta"]))
    fmeta = meta_df.loc[int(row["sonar_source_frame_index"])].to_dict()

    pgm_lv1 = degrade_sonar_raw_pgm(pgm_clean, "medium", stable_seed(seed_v27, sp, base, "sonar_raw_medium"), fmeta)
    _write_img(out_dir / "sonar_raw_level1" / sp / f"{base}.pgm", pgm_lv1)
    pgm_lv2 = degrade_sonar_raw_pgm(pgm_clean, "strong", stable_seed(seed_v27, sp, base, "sonar_raw_strong"), fmeta)
    _write_img(out_dir / "sonar_raw_level2" / sp / f"{base}.pgm", pgm_lv2)

    if uxo_repo is not None:
        _write_img(out_dir / "sonar_cartesian_level1" / sp / f"{base}.png", render_polar_to_cartesian(pgm_lv1, fmeta, uxo_repo))
        _write_img(out_dir / "sonar_cartesian_level2" / sp / f"{base}.png", render_polar_to_cartesian(pgm_lv2, fmeta, uxo_repo))

    return base


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate C-RGBS degraded RGB & sonar variants from upstream UXO.")
    parser.add_argument("--uxo-root", type=Path, required=True, help="Root directory containing UXO `recordings/`.")
    parser.add_argument("--manifest", type=Path, default=Path("crgbs/splits/frame_manifest.jsonl"))
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for generated degraded files.")
    parser.add_argument("--uxo-repo", type=Path, default=None, help="Optional path to `dfki-ric/uxo-dataset2024` for Cartesian rendering.")
    parser.add_argument("--seed-main", type=int, default=20261123, help="Base seed for Lv.1/Lv.2 RGB and Lv.1/Lv.2 Sonar.")
    parser.add_argument("--seed-lv3", type=int, default=20261124, help="Base seed for unseen Lv.3 RGB.")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = [r for r in rows if r["split"] in set(args.splits)]
    tasks = [
        (r, str(args.uxo_root), str(args.out_dir), str(args.uxo_repo) if args.uxo_repo else None, args.seed_main, args.seed_lv3)
        for r in rows
    ]
    print(f"Generating C-RGBS degradations for {len(tasks)} frames across splits={args.splits}...", flush=True)
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for _ in ex.map(_process_one, tasks, chunksize=8):
            done += 1
            if done % 250 == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)}", flush=True)
    print(f"Finished writing C-RGBS degraded assets to {args.out_dir}")


if __name__ == "__main__":
    main()
