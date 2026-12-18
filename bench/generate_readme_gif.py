"""Generate an animated GIF comparing pytest-xdist vs fast-pytest for README.md.

Uses real measured timings from the 1,000-test Windows Excel benchmark suite (v0.2.0):
- pytest (sequential): 42.77s (1.00x)
- pytest-xdist -n 4 (+ serial): 27.03s (1.58x) | -n 8: 23.69s (1.81x)
- fast-pytest -j 4 (cold, auto -> dynamic): 22.21s (1.93x)
- fast-pytest -j 4 (warm, auto -> static): 19.73s (2.17x) | -j 8: 16.21s (2.64x)
- fast-pytest --changed (bizapp/rules.py): 3.19s (13.41x)
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Logical size (rendered at 2x and downscaled with LANCZOS for crisp anti-aliasing)
W, H = 980, 560
S = 2

# GitHub Dark palette
BG = (13, 17, 23)
CARD = (22, 27, 34)
CARD_ALT = (28, 33, 41)
BORDER = (48, 54, 61)
TRACK = (33, 38, 45)
TEXT = (230, 237, 243)
MUTED = (139, 148, 158)
DIM = (110, 118, 129)

RED = (248, 81, 73)
RED_DIM = (110, 38, 36)
AMBER = (210, 153, 34)
AMBER_DIM = (92, 68, 22)
BLUE = (88, 166, 255)
BLUE_DIM = (36, 72, 116)
PURPLE = (188, 140, 255)
PURPLE_DIM = (78, 56, 114)
GREEN = (63, 185, 80)
GREEN_DIM = (28, 82, 38)
CYAN = (57, 197, 207)

FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"
FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"
FONT_MONO = r"C:\Windows\Fonts\consola.ttf"
FONT_MONO_B = r"C:\Windows\Fonts\consolab.ttf"


def load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    return {
        "title": ImageFont.truetype(FONT_BOLD, 24 * S),
        "subtitle": ImageFont.truetype(FONT_REG, 13 * S),
        "panel_title": ImageFont.truetype(FONT_MONO_B, 16 * S),
        "panel_sub": ImageFont.truetype(FONT_REG, 12 * S),
        "label": ImageFont.truetype(FONT_MONO_B, 12 * S),
        "tag": ImageFont.truetype(FONT_MONO, 11 * S),
        "small": ImageFont.truetype(FONT_REG, 11 * S),
        "timer": ImageFont.truetype(FONT_MONO_B, 15 * S),
        "badge": ImageFont.truetype(FONT_BOLD, 13 * S),
        "footer": ImageFont.truetype(FONT_MONO, 12 * S),
    }


def rrect(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    radius: float,
    fill: tuple[int, int, int] | None = None,
    outline: tuple[int, int, int] | None = None,
    width: int = 1,
) -> None:
    scaled = (box[0] * S, box[1] * S, box[2] * S, box[3] * S)
    draw.rounded_rectangle(scaled, radius=radius * S, fill=fill, outline=outline, width=width * S)


def text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    msg: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    anchor: str = "la",
) -> None:
    draw.text((pos[0] * S, pos[1] * S), msg, font=font, fill=fill, anchor=anchor)


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def draw_segmented_bar(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    w: float,
    h: float,
    t: float,
    max_t: float,
    segments: list[tuple[float, float, tuple[int, int, int]]],
) -> None:
    """Draw a time-proportional segmented progress bar up to current time `t`."""
    rrect(draw, (x, y, x + w, y + h), radius=5, fill=TRACK)
    for start, end, color in segments:
        if t <= start:
            continue
        vis_end = min(t, end)
        sx = x + (start / max_t) * w
        ex = x + (vis_end / max_t) * w
        if ex - sx >= 2:
            rrect(draw, (sx, y, ex, y + h), radius=4, fill=color)


def render_frame(t: float, fonts: dict[str, ImageFont.FreeTypeFont]) -> Image.Image:
    """Render one frame at simulated wall-clock time `t` (0.0 .. 27.5s)."""
    img = Image.new("RGB", (W * S, H * S), BG)
    draw = ImageDraw.Draw(img)

    # Top header
    text(draw, (24, 18), "pytest-xdist  vs  fast-pytest", fonts["title"], TEXT)
    text(
        draw,
        (24, 48),
        "1,000-test Excel suite (Polars, Pandas, openpyxl, unit) · Windows · v0.2.0 · 72 files",
        fonts["subtitle"],
        MUTED,
    )

    # Live timer pill (top right)
    timer_x, timer_y, timer_w, timer_h = W - 156, 20, 132, 36
    rrect(draw, (timer_x, timer_y, timer_x + timer_w, timer_y + timer_h), 8, fill=CARD, outline=BORDER)
    xdist_end = 27.03
    fast_end = 19.73
    shown_t = min(t, xdist_end)
    text(
        draw,
        (timer_x + timer_w / 2, timer_y + timer_h / 2),
        f"t = {shown_t:5.2f}s",
        fonts["timer"],
        CYAN if t < xdist_end else TEXT,
        anchor="mm",
    )

    # Panel geometry
    py = 78
    ph = 412
    pw = 456
    lx = 24
    rx = lx + pw + 20
    max_t = 27.5

    # ==================== LEFT PANEL: pytest-xdist ====================
    xdist_done = t >= xdist_end
    rrect(draw, (lx, py, lx + pw, py + ph), 12, fill=CARD, outline=BORDER)
    text(draw, (lx + 16, py + 16), "pytest-xdist -n 4", fonts["panel_title"], RED)
    text(
        draw,
        (lx + 16, py + 39),
        "Every worker collects all 72 files & imports all heavy libs",
        fonts["panel_sub"],
        MUTED,
    )

    # Legend pill inside left panel
    rrect(draw, (lx + 16, py + 62, lx + pw - 16, py + 88), 6, fill=CARD_ALT)
    rrect(draw, (lx + 24, py + 70, lx + 34, py + 80), 2, fill=RED)
    text(draw, (lx + 40, py + 69), "Full collect + 4x pandas/polars/openpyxl", fonts["small"], MUTED)
    rrect(draw, (lx + 286, py + 70, lx + 296, py + 80), 2, fill=AMBER)
    text(draw, (lx + 302, py + 69), "Mixed tests", fonts["small"], MUTED)

    xdist_workers = [
        ("Worker 0", 0.0, 6.2, 20.4),
        ("Worker 1", 0.0, 6.5, 20.9),
        ("Worker 2", 0.0, 6.3, 20.1),
        ("Worker 3", 0.0, 6.6, 20.8),
    ]
    row_y = py + 104
    bar_x = lx + 16
    bar_w = pw - 32
    for name, s0, s1, s2 in xdist_workers:
        if t < s1:
            status = "importing heavy libs..."
            st_col = RED
        elif t < s2:
            status = "running mixed tests"
            st_col = AMBER
        else:
            status = f"done {s2:.1f}s"
            st_col = MUTED
        text(draw, (bar_x, row_y), name, fonts["label"], TEXT)
        text(draw, (bar_x + bar_w, row_y), status, fonts["tag"], st_col, anchor="ra")
        draw_segmented_bar(
            draw,
            bar_x,
            row_y + 18,
            bar_w,
            18,
            t,
            max_t,
            [(s0, s1, RED), (s1, s2, AMBER)],
        )
        row_y += 50

    # Manual serial pass row
    serial_s, serial_e = 20.89, xdist_end
    s_status = "waiting..." if t < serial_s else ("running -m serial" if t < serial_e else f"done {xdist_end:.2f}s")
    text(draw, (bar_x, row_y + 4), "2nd pass (-m serial)", fonts["label"], MUTED)
    text(draw, (bar_x + bar_w, row_y + 4), s_status, fonts["tag"], AMBER if t >= serial_s else DIM, anchor="ra")
    draw_segmented_bar(
        draw,
        bar_x,
        row_y + 22,
        bar_w,
        16,
        t,
        max_t,
        [(serial_s, serial_e, AMBER)],
    )

    # Left footer badge
    fy = py + ph - 48
    rrect(
        draw,
        (lx + 16, fy, lx + pw - 16, fy + 34),
        8,
        fill=RED_DIM if xdist_done else CARD_ALT,
        outline=RED if xdist_done else BORDER,
    )
    left_msg = "27.03s (1.58x) · 23.69s at -n 8 (1.81x)" if xdist_done else f"Running... {shown_t:.1f}s (4x heavy import tax)"
    text(
        draw,
        (lx + pw / 2, fy + 17),
        left_msg,
        fonts["badge"],
        TEXT if xdist_done else MUTED,
        anchor="mm",
    )

    # ==================== RIGHT PANEL: fast-pytest ====================
    fast_done = t >= fast_end
    rrect(
        draw,
        (rx, py, rx + pw, py + ph),
        12,
        fill=CARD,
        outline=GREEN if fast_done else BORDER,
        width=2 if fast_done else 1,
    )
    text(draw, (rx + 16, py + 16), "fast-pytest -j 4", fonts["panel_title"], GREEN)
    text(
        draw,
        (rx + 16, py + 39),
        "Auto scheduler: dynamic (cold) -> LPT static (warm)",
        fonts["panel_sub"],
        MUTED,
    )

    # Rust scan banner
    scan_done = t >= 0.08
    rrect(
        draw,
        (rx + 16, py + 62, rx + pw - 16, py + 88),
        6,
        fill=GREEN_DIM if scan_done else CARD_ALT,
        outline=GREEN if scan_done else BORDER,
    )
    scan_txt = "Rust scan: 31ms (0 Python) -> 4 static shards + serial"
    text(draw, (rx + 24, py + 69), scan_txt, fonts["tag"], TEXT if scan_done else MUTED)

    fast_shards = [
        ("Shard 0  pandas + unit", 0.05, 2.1, 14.9, BLUE, BLUE_DIM, "only pandas"),
        ("Shard 1  pandas + unit", 0.05, 2.1, 14.8, BLUE, BLUE_DIM, "only pandas"),
        ("Shard 2  pandas + unit", 0.05, 2.1, 15.3, BLUE, BLUE_DIM, "only pandas"),
        ("Shard 3  polars ETL", 0.05, 2.1, 13.0, PURPLE, PURPLE_DIM, "only polars"),
    ]
    row_y = py + 104
    rbar_x = rx + 16
    for name, s0, s1, s2, col, col_dim, tag in fast_shards:
        if t < s1:
            st = tag
            st_col = col
        elif t < s2:
            st = f"{tag} · running"
            st_col = col
        else:
            st = f"done {s2:.1f}s ({tag})"
            st_col = GREEN
        text(draw, (rbar_x, row_y), name, fonts["label"], TEXT)
        text(draw, (rbar_x + bar_w, row_y), st, fonts["tag"], st_col, anchor="ra")
        draw_segmented_bar(
            draw,
            rbar_x,
            row_y + 18,
            bar_w,
            18,
            t,
            max_t,
            [(s0, s1, col_dim), (s1, s2, col)],
        )
        row_y += 50

    # Built-in serial lane row
    fs_s, fs_e = 15.3, fast_end
    fs_st = "queued after shards" if t < fs_s else ("running safely..." if t < fs_e else f"done {fast_end:.2f}s (zero races)")
    text(draw, (rbar_x, row_y + 4), "Serial lane (auto)", fonts["label"], TEXT)
    text(
        draw,
        (rbar_x + bar_w, row_y + 4),
        fs_st,
        fonts["tag"],
        GREEN if t >= fs_e else (AMBER if t >= fs_s else DIM),
        anchor="ra",
    )
    draw_segmented_bar(
        draw,
        rbar_x,
        row_y + 22,
        bar_w,
        16,
        t,
        max_t,
        [(fs_s, fs_e, GREEN)],
    )

    # Right footer badge
    rrect(
        draw,
        (rx + 16, fy, rx + pw - 16, fy + 34),
        8,
        fill=GREEN_DIM if fast_done else CARD_ALT,
        outline=GREEN if fast_done else BORDER,
    )
    right_msg = (
        "DONE 19.73s (2.17x) · 16.21s at -j 8 (2.64x)"
        if fast_done
        else f"Running shards... {shown_t:.1f}s"
    )
    text(
        draw,
        (rx + pw / 2, fy + 17),
        right_msg,
        fonts["badge"],
        TEXT if fast_done else MUTED,
        anchor="mm",
    )

    # ==================== BOTTOM --changed CALLOUT ====================
    by = py + ph + 16
    bh = 40
    highlight = t >= fast_end
    rrect(
        draw,
        (24, by, W - 24, by + bh),
        10,
        fill=CARD_ALT if highlight else CARD,
        outline=CYAN if highlight else BORDER,
    )
    text(
        draw,
        (W / 2, by + bh / 2),
        "cold -j 4: 22.21s (beats xdist -n 8)   ·   --changed unit edit: 3.19s (13.4x faster than 42.77s pytest)",
        fonts["footer"],
        CYAN if highlight else MUTED,
        anchor="mm",
    )

    return img.resize((W, H), Image.Resampling.LANCZOS)


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "assets" / "how-it-works.gif"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fonts = load_fonts()
    frames: list[Image.Image] = []
    durations: list[int] = []

    # Animate t = 0.0 -> 27.5s across 80 frames (~5.6s playback + 2.8s hold)
    steps = 80
    for i in range(steps + 1):
        t = (i / steps) * 27.5
        frames.append(render_frame(t, fonts))
        durations.append(70)

    # Hold final frame for 2.8 seconds so viewers can read the summary numbers
    durations[-1] = 2800

    # Quantize with a shared palette derived from the final frame (which has all colors)
    palette_src = frames[-1].quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    quantized = [f.quantize(palette=palette_src, dither=Image.Dither.NONE) for f in frames]

    quantized[0].save(
        out_path,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )

    size_kb = out_path.stat().st_size / 1024
    print(f"Wrote {out_path} ({len(frames)} frames, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
