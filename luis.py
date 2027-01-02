"""
luis.py — Studio-relit ASCII portrait & slow 3D orbital particle renderer.

Features:
- Ink-density calibrated monospace ASCII portrait with studio key-light sculpting
- Pure monochrome B&W / silver-white palette (default) and optional antique gold palette
- Zero-gravity double-layer 3D orbital particle ring with subtle trailing motes
- Tidal particle shedding & subtle cast light along the lower bust/shoulder crossing
- Gentle ambient starfield float & organic character morphing
- Minimalist live telemetry HUD

Usage:
    python luis.py --input portrait_cutout.png --output assets/hero-dark.gif --theme dark --palette bw
    python luis.py --input portrait_cutout.png --output assets/hero-light.gif --theme light --palette bw
    python luis.py --input portrait_cutout.png --output assets/hero-dark.gif --theme dark --palette gold
"""

import argparse
import math
import random
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import (
    sobel,
    gaussian_filter,
    distance_transform_edt,
    label,
    binary_fill_holes,
    binary_opening,
)

# Production canvas (1.35x retina for GitHub's ~896px README column)
W, H = 1200, 616
BG_DARK = (13, 17, 23)       # #0d1117 GitHub Dark seamless
BG_LIGHT = (7, 8, 11)        # #07080b Deep obsidian framed
HUD_DIM = (128, 136, 152)
HUD_MID = (202, 208, 220)

CANDIDATE_CHARS = " .'`^,:;-~=+*oaxecvunrztfIJLCUYZO0Qkbdpqwm#%&8B@WM$"

ColorStop = tuple[float, tuple[int, int, int]]

PALETTES: dict[str, dict] = {
    "bw": {
        "stops": {
            "dark": [
                (0.00, (24, 28, 36)),
                (0.14, (62, 68, 78)),
                (0.32, (118, 124, 134)),
                (0.54, (180, 186, 196)),
                (0.74, (224, 228, 235)),
                (0.88, (246, 248, 252)),
                (1.00, (255, 255, 255)),
            ],
            "light": [
                (0.00, (16, 18, 22)),
                (0.14, (54, 58, 66)),
                (0.32, (112, 118, 128)),
                (0.54, (176, 182, 192)),
                (0.74, (222, 226, 232)),
                (0.88, (245, 247, 250)),
                (1.00, (255, 255, 255)),
            ],
        },
        "border": (32, 36, 46),       # #20242e subtle viewport frame
        "accent_dot": (235, 238, 244),
        "timer": (235, 238, 244),
    },
    "gold": {
        "stops": {
            "dark": [
                (0.00, (18, 14, 9)),
                (0.14, (64, 46, 20)),
                (0.32, (132, 94, 38)),
                (0.54, (206, 156, 72)),
                (0.74, (240, 208, 144)),
                (0.88, (249, 241, 224)),
                (1.00, (255, 253, 248)),
            ],
            "light": [
                (0.00, (18, 14, 9)),
                (0.14, (64, 46, 20)),
                (0.32, (132, 94, 38)),
                (0.54, (206, 156, 72)),
                (0.74, (240, 208, 144)),
                (0.88, (249, 241, 224)),
                (1.00, (255, 253, 248)),
            ],
        },
        "border": (28, 32, 42),
        "accent_dot": (232, 188, 98),
        "timer": (238, 210, 150),
    },
}


def find_monospace_font() -> str:
    candidates = [
        r"C:\Windows\Fonts\CascadiaMono.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    raise FileNotFoundError("No monospace TTF font found.")


def build_calibrated_ramp(font_path: str, size: int = 24) -> str:
    """Order ASCII characters strictly by actual rendered pixel ink density."""
    f = ImageFont.truetype(font_path, size)
    densities = []
    for ch in CANDIDATE_CHARS:
        if ch == " ":
            densities.append((0.0, ch))
            continue
        im = Image.new("L", (size, size + 6), 0)
        d = ImageDraw.Draw(im)
        d.text((2, 2), ch, fill=255, font=f)
        densities.append((float(np.array(im).mean()), ch))
    densities.sort(key=lambda x: x[0])
    ramp = [" "]
    last_d = 0.0
    max_d = max(d for d, _ in densities) or 1.0
    for d, ch in densities[1:]:
        nd = d / max_d
        if nd - last_d >= 0.018 or ch in ".,:;~=+*o#%8@":
            ramp.append(ch)
            last_d = nd
    return "".join(ramp)


def color_from_lum(v: float, stops: list[ColorStop]) -> tuple[int, int, int]:
    """Interpolate RGB color along a luminance stop ramp."""
    v = max(0.0, min(1.0, v))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if v <= t1:
            f = (v - t0) / (t1 - t0 + 1e-8)
            return (
                int(c0[0] + (c1[0] - c0[0]) * f),
                int(c0[1] + (c1[1] - c0[1]) * f),
                int(c0[2] + (c1[2] - c0[2]) * f),
            )
    return stops[-1][1]


def clean_alpha_mask(rgba: Image.Image) -> Image.Image:
    """Remove disconnected segmentation specks & stray protruding slivers."""
    arr = np.array(rgba).copy()
    alpha = arr[:, :, 3].astype(np.float32) / 255.0

    y_k, x_k = np.ogrid[-4:5, -4:5]
    disk = (x_k * x_k + y_k * y_k) <= 16
    opened = binary_opening(alpha > 0.35, structure=disk)

    labeled, n = label(opened)
    if n >= 1:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        main_id = int(sizes.argmax())
        keep = binary_fill_holes(labeled == main_id)
        keep_soft = gaussian_filter(keep.astype(np.float32), sigma=2.0)
        alpha = alpha * np.clip(keep_soft * 1.35, 0.0, 1.0)

    arr[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def crop_editorial_bust(
    rgba: Image.Image,
    pad_top: float = 0.04,
    pad_side: float = 0.06,
    crop_bottom_ratio: float = 0.82,
    crop_left_trim: float = 0.14,
    crop_right_trim: float = 0.04,
) -> Image.Image:
    arr = np.array(rgba)
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 35)
    if len(xs) == 0:
        return rgba
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    sw, sh = x1 - x0, y1 - y0

    y1_eff = int(y0 + sh * crop_bottom_ratio)
    sh_eff = max(1, y1_eff - y0)
    ny0 = max(0, int(y0 - sh_eff * pad_top))
    ny1 = min(rgba.height, y1_eff)

    tx0 = int(x0 + sw * crop_left_trim)
    tx1 = int(x1 - sw * crop_right_trim)
    nx0 = max(0, int(tx0 - (tx1 - tx0) * pad_side))
    nx1 = min(rgba.width, int(tx1 + (tx1 - tx0) * pad_side))
    return rgba.crop((nx0, ny0, nx1, ny1))


def studio_relight_and_sculpt(rgba: Image.Image):
    """Studio key-light sculpting on the face + subtle rim backlight + organic bust dissolve."""
    arr = np.array(rgba).astype(np.float32) / 255.0
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    h, w = alpha.shape

    lum = 0.36 * rgb[:, :, 0] + 0.50 * rgb[:, :, 1] + 0.14 * rgb[:, :, 2]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / max(1, h - 1)
    xn = xx / max(1, w - 1)

    torso_t = np.clip((yn - 0.56) / 0.44, 0.0, 1.0)
    lum = lum * (1.0 - 0.46 * (torso_t ** 1.35))

    face_mask = (alpha > 0.35) & (yn < 0.72)
    p_lo, p_hi = np.percentile(lum[face_mask], [4, 98.5]) if face_mask.sum() > 50 else (0.0, 1.0)
    lum = np.clip((lum - p_lo) / (p_hi - p_lo + 1e-6), 0.0, 1.0)

    d_face = np.hypot((xn - 0.45) / 0.40, (yn - 0.44) / 0.42)
    lum = np.clip(lum * (0.78 + 0.28 * np.exp(-0.5 * (d_face ** 2.2))), 0.0, 1.0)

    blur1 = gaussian_filter(lum, sigma=1.0)
    blur2 = gaussian_filter(lum, sigma=3.6)
    lum = np.clip(lum + 0.46 * (lum - blur1) + 0.20 * (lum - blur2), 0.0, 1.0)

    lum = np.clip((lum - 0.48) * 1.16 + 0.48, 0.0, 1.0)
    lum = np.power(lum, 1.02)

    agx = sobel(alpha, axis=1)
    agy = sobel(alpha, axis=0)
    amag = np.hypot(agx, agy) + 1e-6
    nx_e, ny_e = -agx / amag, -agy / amag
    lx, ly = -0.75 / math.hypot(-0.75, -0.45), -0.45 / math.hypot(-0.75, -0.45)
    dir_f = np.clip(0.30 + 0.85 * (nx_e * lx + ny_e * ly), 0.12, 1.10)
    dist_in = distance_transform_edt(alpha > 0.35)
    rim = gaussian_filter(
        np.exp(-((dist_in - 1.3) ** 2) / (2.0 * (2.4 ** 2))) * (alpha > 0.20) * dir_f,
        sigma=0.85,
    )

    sculpted = np.clip(0.10 + 0.90 * lum + 0.13 * rim, 0.0, 1.0)

    curve_offset = 0.11 * ((xn - 0.5) * 2.0) ** 2
    fade_start = 0.63 - curve_offset
    y_fade = np.clip(
        1.0 - np.clip((yn - fade_start) / np.maximum(0.06, 0.97 - fade_start), 0.0, 1.0),
        0.0,
        1.0,
    ) ** 1.95
    x_fade = (np.clip(xn / 0.09, 0.0, 1.0) * np.clip((1.0 - xn) / 0.09, 0.0, 1.0)) ** 1.2

    final_alpha = np.clip(alpha * y_fade * x_fade, 0.0, 1.0)
    final_lum = sculpted * (final_alpha ** 0.85)
    return final_lum, final_alpha, dist_in


def draw_star_cross(draw: ImageDraw.ImageDraw, cx: int, cy: int, arm: int, color: tuple[int, int, int]):
    dim = (int(color[0] * 0.45), int(color[1] * 0.45), int(color[2] * 0.45))
    draw.line([(cx - arm, cy), (cx + arm, cy)], fill=dim, width=1)
    draw.line([(cx, cy - arm), (cx, cy + arm)], fill=dim, width=1)
    draw.rectangle([cx - 1, cy - 1, cx + 1, cy + 1], fill=color)


def add_cinema_bloom(img: Image.Image, strength: float = 0.29) -> Image.Image:
    arr = np.array(img).astype(np.float32) / 255.0
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    bright_mask = np.clip((lum - 0.36) / 0.64, 0.0, 1.0)[:, :, None]
    bright_img = Image.fromarray((arr * bright_mask * 255.0).astype(np.uint8))
    g1 = np.array(bright_img.filter(ImageFilter.GaussianBlur(radius=2.2))).astype(np.float32) / 255.0
    g2 = np.array(bright_img.filter(ImageFilter.GaussianBlur(radius=9.2))).astype(np.float32) / 255.0
    glow = np.clip(g1 * (strength * 0.86) + g2 * (strength * 0.48), 0.0, 1.0)
    out = 1.0 - (1.0 - arr) * (1.0 - glow)
    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8))


def generate_animated_hero(
    input_path: Path,
    output_gif: Path,
    n_frames: int = 75,
    frame_ms: int = 80,
    theme: str = "dark",
    palette: str = "bw",
) -> list[Image.Image]:
    """
    Render a slow, hypnotic, zero-gravity seamless ASCII loop.

    theme='dark'    -> borderless #0d1117 seamlessly blending into GitHub Dark Default.
    theme='light'   -> framed #07080b obsidian terminal viewport for GitHub Light mode.
    palette='bw'    -> pure monochrome silver-white editorial ramp (default).
    palette='gold'  -> obsidian-bronze to antique gold & champagne ivory ramp.
    """
    if theme not in ("dark", "light"):
        raise ValueError(f"Unsupported theme: {theme!r}")
    if palette not in PALETTES:
        raise ValueError(f"Unsupported palette: {palette!r}")

    seamless = (theme == "dark")
    bg_color = BG_DARK if seamless else BG_LIGHT
    pal_cfg = PALETTES[palette]
    stops: list[ColorStop] = pal_cfg["stops"][theme]
    border_color: tuple[int, int, int] = pal_cfg["border"]
    accent_dot: tuple[int, int, int] = pal_cfg["accent_dot"]
    timer_color: tuple[int, int, int] = pal_cfg["timer"]

    fps = 1000.0 / frame_ms
    font_path = find_monospace_font()
    ramp = build_calibrated_ramp(font_path, size=24)
    ramp_len = len(ramp)

    rgba = clean_alpha_mask(Image.open(input_path).convert("RGBA"))
    cropped = crop_editorial_bust(rgba)

    font_size = 7
    font = ImageFont.truetype(font_path, font_size)
    cell_w = max(4, int(round(font.getlength("M"))))
    cell_h = max(7, int(round(font_size * 1.15)))

    target_px_h = int((H - 64) * 0.90)
    rows = max(40, target_px_h // cell_h)
    aspect = cropped.width / cropped.height
    cols = max(40, int(round(rows * aspect * (cell_h / cell_w))))

    resized = cropped.resize((cols, rows), Image.Resampling.LANCZOS)
    lum_grid, alpha_grid, dist_in = studio_relight_and_sculpt(resized)

    port_w, port_h = cols * cell_w, rows * cell_h
    start_x = int(W * 0.50 - port_w / 2)
    start_y = int((H - 50 - port_h) / 2) + 8
    pcx, pcy = start_x + port_w / 2.0, start_y + port_h / 2.0

    # 3D tilted orbital ring geometry
    rx = port_w * 0.94
    ry = port_h * 0.24
    ring_cy = pcy + port_h * 0.08
    tilt = math.radians(-13)
    ct, st = math.cos(tilt), math.sin(tilt)

    def ring_pos_and_tangent(ang: float, rad_scale: float = 1.0):
        ox = rx * rad_scale * math.cos(ang)
        oz = math.sin(ang)
        oy = ry * rad_scale * oz
        x = pcx + ox * ct - oy * st
        y = ring_cy + ox * st + oy * ct
        dox = -rx * rad_scale * math.sin(ang)
        doy = ry * rad_scale * math.cos(ang)
        tx = dox * ct - doy * st
        ty = dox * st + doy * ct
        tn = math.hypot(tx, ty) + 1e-6
        return x, y, oz, tx / tn, ty / tn

    def dist_to_ring_band(x: float, y: float) -> float:
        dx = x - pcx
        dy = y - ring_cy
        ux = dx * ct + dy * st
        uy = -dx * st + dy * ct
        ex = ux / rx
        ey = uy / ry
        return abs(math.hypot(ex, ey) - 1.0)

    bayer = np.array(
        [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
        dtype=np.float32,
    ) / 16.0 - 0.5

    rng = random.Random(101)

    # 1. Precompute portrait cells — keep the entire FACE (ny < 0.62) 100% razor-clean
    portrait_cells = []
    shed_sources = []

    for r in range(rows):
        y = start_y + r * cell_h
        if y < 18 or y > H - 56:
            continue
        for c in range(cols):
            a = float(alpha_grid[r, c])
            if a < 0.05:
                continue
            dither_val = float(bayer[r % 4, c % 4]) * 0.14
            if a + dither_val < 0.11:
                continue
            v = float(lum_grid[r, c])
            if v + dither_val * 0.35 < 0.04:
                continue

            x = start_x + c * cell_w
            nx = c / max(1, cols - 1)
            ny = r / max(1, rows - 1)
            is_edge = (a < 0.38)
            cell_phase = rng.uniform(0.0, 2.0 * math.pi)
            morph_freq = rng.choice([1, 1, 2])

            ring_d = dist_to_ring_band(x, y)
            # Cast ring light strictly along lower neck/shoulders where the ring sweeps past
            ring_prox = math.exp(-((ring_d / 0.18) ** 2)) if ny >= 0.60 else 0.0

            portrait_cells.append((
                x, y, v, dither_val, nx, ny, is_edge, cell_phase, morph_freq, ring_prox
            ))

            # Collect tidal-pull anchor points strictly along lower shoulders/bust crossing (ny >= 0.64)
            if ny >= 0.64 and (dist_in[r, c] < 5.5 or ny >= 0.74) and ring_d < 0.34:
                out_sign = -1.0 if x < pcx else 1.0
                dx_out = out_sign * ct
                dy_out = out_sign * st + 0.14
                dn = math.hypot(dx_out, dy_out) + 1e-6
                shed_sources.append((x, y, v, dx_out / dn, dy_out / dn))

    base_char_count = len(portrait_cells)

    # 2. Subtle tidal shedding strictly from lower shoulders/mist outward into the ring
    shed_particles = []
    if shed_sources:
        rng.shuffle(shed_sources)
        for i in range(48):
            sx, sy, sv, vx, vy = shed_sources[i % len(shed_sources)]
            u0 = rng.random()
            travel_px = rng.uniform(44.0, 120.0)
            curl_amp = rng.uniform(-10.0, 10.0)
            char_seq = rng.choice([
                ["%", "*", "+", ":", "·", "."],
                ["#", "o", "~", ";", "·", "."],
                ["w", "x", "=", ":", "`", "."],
                ["+", "-", ":", "·", ".", "."],
            ])
            shed_particles.append((sx, sy, sv, vx, vy, u0, travel_px, curl_amp, char_seq))

    # 3. Double-layer zero-gravity 3D orbital ring (luminous core stream + trailing motes + outer dust)
    orbit_particles = []
    for i in range(245):
        is_core = (i < 160)
        ang_start = rng.uniform(0, 2 * math.pi)
        arc_span = rng.uniform(0.45, 0.68) if is_core else rng.uniform(0.26, 0.42)
        u0 = rng.random()
        rad_jit = rng.gauss(1.0, 0.036) if is_core else rng.gauss(1.04, 0.095)
        y_jit = rng.gauss(0.0, 3.2) if is_core else rng.gauss(0.0, 8.5)
        base_lum = rng.uniform(0.42, 0.94) if is_core else rng.uniform(0.18, 0.54)
        ch = rng.choice([".", "·", ":", "*", "+", "`"]) if is_core else rng.choice([".", "`", "·"])
        has_trail = is_core and (base_lum > 0.62) and (rng.random() < 0.55)
        orbit_particles.append((ang_start, arc_span, u0, rad_jit, y_jit, base_lum, ch, has_trail))

    # 4. Loose ambient particles & distant stars with ultra-gentle zero-gravity float
    stars = []
    for _ in range(175):
        x0 = rng.randint(40, W - 40)
        y0 = rng.randint(56, H - 78)
        if x0 < 265 and y0 > H - 155:
            continue
        if x0 > W - 255 and y0 < 78:
            continue
        if math.hypot((x0 - pcx) / (port_w * 0.50), (y0 - pcy) / (port_h * 0.50)) < 0.88:
            continue
        base_b = rng.uniform(0.18, 0.86)
        p_phase = rng.uniform(0, 2 * math.pi)
        kind = "dot" if rng.random() < 0.78 else ("mote" if rng.random() < 0.58 else "cross")
        arm = rng.choice([2, 3, 5, 6])
        drx = rng.uniform(1.5, 4.2) if kind != "cross" else rng.uniform(0.8, 1.8)
        dry = rng.uniform(1.2, 3.2) if kind != "cross" else rng.uniform(0.6, 1.6)
        ddir = rng.choice([-1, 1])
        stars.append((x0, y0, base_b, p_phase, kind, arm, drx, dry, ddir))

    font_dust = ImageFont.truetype(font_path, 8)
    font_hud = ImageFont.truetype(font_path, 16)
    font_hud_sm = ImageFont.truetype(font_path, 14)
    font_bar = ImageFont.truetype(font_path, 16)

    frames: list[Image.Image] = []
    duration_sec = (n_frames * frame_ms) / 1000.0

    for fi in range(n_frames):
        u_global = fi / n_frames
        phase = 2.0 * math.pi * u_global
        t_sec = (fi * frame_ms) / 1000.0

        canvas = Image.new("RGB", (W, H), bg_color)
        draw = ImageDraw.Draw(canvas)

        # 1. Ambient floating stars & loose dust
        for (x0, y0, base_b, sp, kind, arm, drx, dry, ddir) in stars:
            x = int(round(x0 + drx * math.cos(ddir * phase + sp)))
            y = int(round(y0 + dry * math.sin(ddir * phase + sp * 1.3)))
            tw = 0.70 + 0.30 * math.sin(phase + sp)
            col = color_from_lum(min(0.96, base_b * tw), stops)
            if kind == "dot":
                draw.point((x, y), fill=col)
            elif kind == "mote":
                draw.rectangle([x, y, x + 1, y + 1], fill=col)
            else:
                draw_star_cross(draw, x, y, arm, col)

        # 2. Slow-motion 3D orbital ring (back half behind portrait)
        front_particles = []
        for (ang_start, arc_span, u0, rad_jit, y_jit, base_lum, ch, has_trail) in orbit_particles:
            u = (u0 + u_global) % 1.0
            life_env = math.sin(math.pi * u) ** 0.75
            if life_env < 0.08:
                continue
            ang = ang_start + arc_span * u
            x, y, z, tx, ty = ring_pos_and_tangent(ang, rad_jit)
            y += y_jit
            ix, iy = int(round(x)), int(round(y))
            if not (34 < ix < W - 34 and 54 < iy < H - 72):
                continue
            depth_b = base_lum * life_env * (0.48 + 0.52 * ((z + 1.0) * 0.5))
            if depth_b < 0.08:
                continue
            if z < 0:
                if math.hypot((ix - pcx) / (port_w * 0.44), (iy - pcy) / (port_h * 0.47)) >= 0.88:
                    draw.text((ix, iy), ch, fill=color_from_lum(depth_b, stops), font=font_dust)
            else:
                front_particles.append((ix, iy, depth_b, ch, has_trail, tx, ty))

        # 3. Crisp ASCII portrait with living character morphing & subtle cast light on lower shoulders
        for (x, y, v, dither_val, nx, ny, is_edge, c_phase, m_freq, ring_prox) in portrait_cells:
            wave = math.sin(phase - (nx * 2.4 + ny * 1.6))
            shimmer = 0.052 * wave * (0.35 + 0.65 * v)

            ring_pulse = 0.55 + 0.45 * math.sin(phase + nx * 3.5)
            ring_glow = 0.13 * ring_prox * ring_pulse

            morph_signal = math.sin(phase * m_freq + c_phase)
            thresh = 0.56 if ring_prox > 0.35 else 0.68
            glyph_shift = 1 if morph_signal > thresh else (-1 if morph_signal < -thresh else 0)
            if is_edge:
                shimmer += 0.07 * math.sin(phase * 2.0 + c_phase)
                if morph_signal > 0.45:
                    glyph_shift = 2
                elif morph_signal < -0.45:
                    glyph_shift = -2

            v_eff = max(0.03, min(1.0, v + shimmer + ring_glow))
            v_d = max(0.0, min(1.0, v_eff + dither_val * 0.35))
            base_idx = int(v_d * (ramp_len - 1))
            idx = max(1, min(ramp_len - 1, base_idx + glyph_shift))
            ch = ramp[idx]
            if ch != " ":
                draw.text((x, y), ch, fill=color_from_lum(v_eff, stops), font=font)

        # 4. Subtle tidal shedding strictly peeling outward from lower shoulders/mist into the orbit
        active_shed = 0
        for (sx, sy, sv, vx, vy, u0, travel_px, curl_amp, char_seq) in shed_particles:
            u = (u0 + u_global) % 1.0
            ease = 1.0 - (1.0 - u) ** 1.65
            px_s, py_s = -vy, vx
            curl = math.sin(u * math.pi * 1.5) * curl_amp * u
            x = int(round(sx + vx * travel_px * ease + px_s * curl))
            y = int(round(sy + vy * travel_px * ease + py_s * curl))
            if not (34 < x < W - 34 and 54 < y < H - 72):
                continue
            env = (math.sin(math.pi * min(1.0, u / 0.18)) if u < 0.09 else 1.0) * ((1.0 - u) ** 1.2)
            lum_s = min(0.92, (0.40 + 0.52 * sv) * env * 1.08)
            if lum_s < 0.09:
                continue
            seq_idx = min(len(char_seq) - 1, int(u * len(char_seq)))
            draw.text((x, y), char_seq[seq_idx], fill=color_from_lum(lum_s, stops), font=font)
            if lum_s > 0.42 and u > 0.14:
                draw.point(
                    (int(round(x - vx * 5.0)), int(round(y - vy * 5.0))),
                    fill=color_from_lum(lum_s * 0.45, stops),
                )
            active_shed += 1

        # 5. Slow-motion 3D orbital ring (front half + delicate trailing dust motes)
        for (ix, iy, depth_b, ch, has_trail, tx, ty) in front_particles:
            in_face = (abs(ix - pcx) < port_w * 0.40) and (iy < start_y + port_h * 0.72)
            if not in_face:
                b_front = min(0.98, depth_b * 1.08)
                draw.text((ix, iy), ch, fill=color_from_lum(b_front, stops), font=font_dust)
                if has_trail:
                    for step, mult in [(4.5, 0.50), (8.5, 0.24)]:
                        bx = int(round(ix - tx * step))
                        by = int(round(iy - ty * step))
                        if 34 < bx < W - 34 and 54 < by < H - 72:
                            draw.point((bx, by), fill=color_from_lum(b_front * mult, stops))

        # 6. Corner reticles + legible production HUD (scaled cleanly for ~836px GitHub README width)
        tick_col = (52, 58, 70)
        for (tx, ty) in [(18, 18), (W - 18, 18), (18, H - 72), (W - 18, H - 72)]:
            draw.line([(tx - 5, ty), (tx + 5, ty)], fill=tick_col, width=1)
            draw.line([(tx, ty - 5), (tx, ty + 5)], fill=tick_col, width=1)

        draw.text((38, 26), "lima, pe · 12.04°S", fill=(144, 150, 166), font=font_hud_sm)

        timer_str = f"t {t_sec:05.2f}s"
        tb = draw.textbbox((0, 0), timer_str, font=font_hud)
        tw = tb[2] - tb[0]
        sx = W - 38 - tw
        sy = 24
        dot_pulse = 0.78 + 0.22 * math.sin(phase)
        dot_col = (
            int(accent_dot[0] * dot_pulse),
            int(accent_dot[1] * dot_pulse),
            int(accent_dot[2] * dot_pulse),
        )
        draw.ellipse([sx - 18, sy + 5, sx - 10, sy + 13], fill=dot_col)
        draw.text((sx, sy), timer_str, fill=timer_color, font=font_hud)

        lum_readout = 1.92 + 0.04 * math.sin(phase)
        meta_y = H - 144
        draw.text((38, meta_y), "@luisumina", fill=HUD_MID, font=font_hud)
        draw.text((38, meta_y + 24), f"pull {active_shed:02d}  lum {lum_readout:.2f}", fill=HUD_DIM, font=font_hud_sm)
        draw.text((38, meta_y + 44), f"chars {base_char_count + active_shed:,}", fill=HUD_DIM, font=font_hud_sm)

        bar_y = H - 56
        draw.line([(0, bar_y), (W, bar_y)], fill=(32, 37, 48), width=1)
        cursor = "_" if ((fi // 10) % 2 == 0) else ""
        draw.text((38, bar_y + 18), f"$ py luis.py{cursor}", fill=(214, 220, 232), font=font_bar)

        right_bar = f"running · {fps:.1f} fps"
        rb = draw.textbbox((0, 0), right_bar, font=font_bar)
        draw.text((W - 38 - (rb[2] - rb[0]), bar_y + 18), right_bar, fill=(142, 150, 166), font=font_bar)

        if not seamless:
            draw.rounded_rectangle([1, 1, W - 2, H - 2], radius=12, outline=border_color, width=2)

        canvas = add_cinema_bloom(canvas, strength=0.29)

        arr = np.array(canvas).copy()
        if seamless:
            arr[:8, :, :] = bg_color
            arr[-8:, :, :] = bg_color
            arr[:, :8, :] = bg_color
            arr[:, -8:, :] = bg_color
            for x in range(38):
                f = x / 38.0
                arr[bar_y - 1:bar_y + 2, x, :] = (
                    arr[bar_y - 1:bar_y + 2, x, :] * f + np.array(bg_color) * (1.0 - f)
                ).astype(np.uint8)
                rx_i = W - 1 - x
                arr[bar_y - 1:bar_y + 2, rx_i, :] = (
                    arr[bar_y - 1:bar_y + 2, rx_i, :] * f + np.array(bg_color) * (1.0 - f)
                ).astype(np.uint8)
        dist = np.abs(arr.astype(np.int16) - np.array(bg_color, dtype=np.int16)).sum(axis=2)
        arr[dist <= 6] = bg_color
        frames.append(Image.fromarray(arr))

    sample_strip = Image.new("RGB", (W, H * 3))
    sample_strip.paste(frames[0], (0, 0))
    sample_strip.paste(frames[n_frames // 3], (0, H))
    sample_strip.paste(frames[(2 * n_frames) // 3], (0, H * 2))
    pal_tmp = sample_strip.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal_img = Image.new("P", (1, 1))
    pal_img.putpalette(list(bg_color) + list(pal_tmp.getpalette()[:255 * 3]))
    q_frames = [f.quantize(palette=pal_img, dither=Image.Dither.NONE) for f in frames]

    output_gif.parent.mkdir(parents=True, exist_ok=True)
    q_frames[0].save(
        output_gif,
        save_all=True,
        append_images=q_frames[1:],
        optimize=True,
        duration=frame_ms,
        loop=0,
        disposal=2,
    )
    size_mb = output_gif.stat().st_size / (1024 * 1024)
    print(
        f"Saved hero ({palette}/{theme}): {output_gif} "
        f"({W}x{H}, {n_frames} frames @ {fps:.1f}fps, {duration_sec:.2f}s, {size_mb:.2f} MB, shed_sources={len(shed_sources)})"
    )
    return frames


def main():
    parser = argparse.ArgumentParser(description="Generate animated monochrome B&W or gold ASCII portrait hero.")
    parser.add_argument("--input", required=True, type=Path, help="Input portrait PNG with alpha cutout")
    parser.add_argument("--output", default=Path("assets/hero-dark.gif"), type=Path, help="Output animated GIF path")
    parser.add_argument("--theme", choices=["dark", "light"], default="dark", help="dark (borderless #0d1117) or light (framed #07080b)")
    parser.add_argument("--palette", choices=["bw", "gold"], default="bw", help="Color palette: bw (pure monochrome, default) or gold")
    parser.add_argument("--frames", default=75, type=int, help="Number of frames in seamless loop")
    parser.add_argument("--frame-ms", default=80, type=int, help="Milliseconds per frame (multiple of 10)")
    parser.add_argument("--check-dir", default=None, type=Path, help="Optional dir to dump keyframe checks")
    args = parser.parse_args()

    frames = generate_animated_hero(
        args.input,
        args.output,
        n_frames=args.frames,
        frame_ms=args.frame_ms,
        theme=args.theme,
        palette=args.palette,
    )
    if args.check_dir:
        args.check_dir.mkdir(parents=True, exist_ok=True)
        for idx in [0, 25, 50]:
            if idx < len(frames):
                frames[idx].save(args.check_dir / f"hero_{args.palette}_{args.theme}_frame_{idx:02d}.png")


if __name__ == "__main__":
    main()
