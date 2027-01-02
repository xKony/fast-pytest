"""Generate an animated 3-way GIF comparing pytest vs pytest-xdist vs fast-pytest for README.md.

Uses freshly measured timings, peak RAM, and CPU metrics from the 1,000-test Windows
Excel benchmark suite (v0.3.0, AMD Ryzen 7 5700X 8C/16T, Python 3.13.5, pytest 9.2.0,
pytest-xdist 3.9.0):
- pytest (sequential, 1,000 tests): 15.02s (1.00x) | 130.0 MB peak RAM | 15.94s CPU
- pytest-xdist -n 4 (+ serial):      9.78s (1.54x) | 552.7 MB peak RAM | 30.78s CPU
- fast-pytest -j 4 (cold, dynamic):  7.39s (2.03x) | 404.1 MB peak RAM | 27.13s CPU
- fast-pytest -j 4 (warm, static):   6.84s (2.19x) | 388.5 MB peak RAM | 25.41s CPU
- pytest-xdist -n 8 (+ serial):      8.07s (1.86x) | 1044.9 MB peak RAM | 38.75s CPU
- fast-pytest -j 8 (warm, static):   4.36s (3.45x) | 742.5 MB peak RAM | 28.45s CPU
- fast-pytest --changed (rules.py):  0.88s (17.01x) | 168.8 MB peak RAM |  2.53s CPU
- fast-pytest --changed (polars):    2.83s (5.31x) | 300.0 MB peak RAM | 10.23s CPU
"""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Logical size (rendered at 2x and downscaled with LANCZOS for crisp anti-aliasing)
W, H = 1040, 646
S = 2

# GitHub Dark palette
BG = (13, 17, 23)
CARD = (22, 27, 34)
CARD_ALT = (28, 33, 41)
BORDER = (48, 54, 61)
GRID = (36, 42, 50)
TRACK = (33, 38, 45)
TEXT = (230, 237, 243)
MUTED = (139, 148, 158)
DIM = (110, 118, 129)

SLATE = (139, 148, 158)
SLATE_DIM = (74, 82, 92)
RED = (248, 81, 73)
RED_DIM = (110, 38, 36)
AMBER = (210, 153, 34)
AMBER_DIM = (92, 68, 22)
BLUE = (88, 166, 255)
BLUE_DIM = (36, 72, 116)
PURPLE = (188, 140, 255)
PURPLE_DIM = (78, 56, 114)
GREEN = (63, 185, 80)
GREEN_DIM = (26, 76, 36)
CYAN = (57, 197, 207)

FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"
FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"
FONT_MONO = r"C:\Windows\Fonts\consola.ttf"
FONT_MONO_B = r"C:\Windows\Fonts\consolab.ttf"

# Shared timeline bounds (seconds)
SEQ_END = 15.02
XDIST_END = 9.78
FAST_END = 6.84
MAX_T = 15.20


def load_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    return {
        "title": ImageFont.truetype(FONT_BOLD, 23 * S),
        "subtitle": ImageFont.truetype(FONT_REG, 12.5 * S),
        "lane_title": ImageFont.truetype(FONT_MONO_B, 15 * S),
        "lane_sub": ImageFont.truetype(FONT_REG, 11.5 * S),
        "label": ImageFont.truetype(FONT_MONO_B, 11.5 * S),
        "label_dim": ImageFont.truetype(FONT_MONO, 10.5 * S),
        "axis": ImageFont.truetype(FONT_MONO, 10.5 * S),
        "small": ImageFont.truetype(FONT_REG, 11 * S),
        "timer": ImageFont.truetype(FONT_MONO_B, 15 * S),
        "pill": ImageFont.truetype(FONT_MONO_B, 11.5 * S),
        "footer": ImageFont.truetype(FONT_MONO, 11.5 * S),
        "footer_b": ImageFont.truetype(FONT_MONO_B, 11.5 * S),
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
    draw.rounded_rectangle(
        scaled, radius=radius * S, fill=fill, outline=outline, width=width * S
    )


def line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    fill: tuple[int, int, int],
    width: int = 1,
) -> None:
    draw.line(
        [(p0[0] * S, p0[1] * S), (p1[0] * S, p1[1] * S)],
        fill=fill,
        width=width * S,
    )


def dashed_vline(
    draw: ImageDraw.ImageDraw,
    x: float,
    y0: float,
    y1: float,
    fill: tuple[int, int, int],
    dash: float = 5,
    gap: float = 4,
    width: int = 1,
) -> None:
    y = y0
    while y < y1:
        y_end = min(y + dash, y1)
        line(draw, (x, y), (x, y_end), fill, width=width)
        y += dash + gap


def text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    msg: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    anchor: str = "la",
) -> None:
    draw.text((pos[0] * S, pos[1] * S), msg, font=font, fill=fill, anchor=anchor)


def t_to_x(t: float, bar_x: float, bar_w: float) -> float:
    return bar_x + (min(max(t, 0.0), MAX_T) / MAX_T) * bar_w


def draw_segmented_bar(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    w: float,
    h: float,
    t: float,
    segments: list[tuple[float, float, tuple[int, int, int]]],
) -> None:
    """Draw a time-proportional segmented bar on the shared 0..MAX_T axis."""
    rrect(draw, (x, y, x + w, y + h), radius=4, fill=TRACK)
    for start, end, color in segments:
        if t <= start:
            continue
        vis_end = min(t, end)
        sx = t_to_x(start, x, w)
        ex = t_to_x(vis_end, x, w)
        if ex - sx >= 2:
            rrect(draw, (sx, y, ex, y + h), radius=3.5, fill=color)


def draw_status_pill(
    draw: ImageDraw.ImageDraw,
    right_x: float,
    y: float,
    h: float,
    msg: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    txt_col: tuple[int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), msg, font=font)
    tw = (bbox[2] - bbox[0]) / S
    pw = tw + 20
    x0 = right_x - pw
    rrect(draw, (x0, y, right_x, y + h), radius=6, fill=fill, outline=outline)
    text(draw, (x0 + pw / 2, y + h / 2), msg, font, txt_col, anchor="mm")


def render_frame(t: float, fonts: dict[str, ImageFont.FreeTypeFont]) -> Image.Image:
    """Render one frame at simulated wall-clock time `t` (0.0 .. SEQ_END)."""
    img = Image.new("RGB", (W * S, H * S), BG)
    draw = ImageDraw.Draw(img)

    margin = 22
    card_x0 = margin
    card_x1 = W - margin
    label_x = card_x0 + 16
    bar_x = card_x0 + 216
    bar_w = (card_x1 - 16) - bar_x

    # ==================== TOP HEADER ====================
    text(draw, (margin, 15), "pytest  vs  pytest-xdist  vs  fast-pytest", fonts["title"], TEXT)
    text(
        draw,
        (margin, 44),
        "1,000-test Excel suite (Polars, Pandas, openpyxl, unit) · Windows · v0.3.0 · 72 files · shared timeline",
        fonts["subtitle"],
        MUTED,
    )

    # Live timer pill (top right)
    timer_w, timer_h = 132, 34
    timer_x = W - margin - timer_w
    timer_y = 18
    shown_t = min(t, SEQ_END)
    rrect(
        draw,
        (timer_x, timer_y, timer_x + timer_w, timer_y + timer_h),
        8,
        fill=CARD,
        outline=CYAN if t < SEQ_END else BORDER,
    )
    text(
        draw,
        (timer_x + timer_w / 2, timer_y + timer_h / 2),
        f"t = {shown_t:5.2f}s",
        fonts["timer"],
        CYAN if t < SEQ_END else TEXT,
        anchor="mm",
    )

    # ==================== SHARED TIME AXIS + LEGEND ====================
    axis_y = 74
    legend_items = [
        (RED, "Full collect + all heavy libs"),
        (AMBER, "Mixed tests"),
        (BLUE, "pandas / openpyxl shard"),
        (PURPLE, "polars / openpyxl shard"),
        (GREEN, "Built-in serial"),
    ]
    lx = margin + 2
    for col, lbl in legend_items:
        rrect(draw, (lx, axis_y - 4, lx + 10, axis_y + 6), 2, fill=col)
        text(draw, (lx + 15, axis_y + 1), lbl, fonts["small"], MUTED, anchor="lm")
        bbox = draw.textbbox((0, 0), lbl, font=fonts["small"])
        lx += 15 + (bbox[2] - bbox[0]) / S + 16

    # Time ruler ticks directly above bar column
    ruler_y = 95
    for sec in (0, 3, 6, 9, 12, 15):
        tx = t_to_x(float(sec), bar_x, bar_w)
        text(draw, (tx, ruler_y), f"{sec}s", fonts["axis"], DIM, anchor="mb")

    # Card vertical layout
    c1_y, c1_h = 102, 74
    c2_y, c2_h = 186, 178
    c3_y, c3_h = 374, 190
    cards_bottom = c3_y + c3_h

    # ==================== CARD 1: pytest (sequential) ====================
    seq_done = t >= SEQ_END
    rrect(draw, (card_x0, c1_y, card_x1, c1_y + c1_h), 10, fill=CARD, outline=BORDER)
    for sec in (3, 6, 9, 12, 15):
        gx = t_to_x(float(sec), bar_x, bar_w)
        line(draw, (gx, c1_y + 38), (gx, c1_y + c1_h - 8), GRID, width=1)
    text(draw, (label_x, c1_y + 11), "pytest (sequential)", fonts["lane_title"], TEXT)
    text(
        draw,
        (label_x + 194, c1_y + 14),
        "1 process · imports all libs once, runs 1,000 tests one by one",
        fonts["lane_sub"],
        MUTED,
    )
    seq_pill = (
        "15.02s (1.00x) · 130 MB RAM · 15.9s CPU"
        if seq_done
        else f"Running... {shown_t:.1f}s · 130 MB RAM"
    )
    draw_status_pill(
        draw,
        card_x1 - 14,
        c1_y + 9,
        24,
        seq_pill,
        fonts["pill"],
        CARD_ALT,
        SLATE if seq_done else BORDER,
        TEXT if seq_done else MUTED,
    )

    row_y = c1_y + 44
    text(draw, (label_x, row_y + 8), "Main", fonts["label"], TEXT, anchor="lm")
    text(draw, (bar_x - 12, row_y + 8), "125 MB", fonts["label_dim"], MUTED, anchor="rm")
    draw_segmented_bar(
        draw,
        bar_x,
        row_y,
        bar_w,
        16,
        t,
        [(0.0, 1.35, RED), (1.35, 14.55, SLATE), (14.55, SEQ_END, AMBER)],
    )

    # ==================== CARD 2: pytest-xdist -n 4 ====================
    xdist_done = t >= XDIST_END
    rrect(draw, (card_x0, c2_y, card_x1, c2_y + c2_h), 10, fill=CARD, outline=BORDER)
    for sec in (3, 6, 9, 12, 15):
        gx = t_to_x(float(sec), bar_x, bar_w)
        line(draw, (gx, c2_y + 38), (gx, c2_y + c2_h - 8), GRID, width=1)
    text(draw, (label_x, c2_y + 11), "pytest-xdist -n 4", fonts["lane_title"], RED)
    text(
        draw,
        (label_x + 178, c2_y + 14),
        "4x full collection & heavy imports + manual 2nd pass (-m serial)",
        fonts["lane_sub"],
        MUTED,
    )
    if xdist_done:
        xdist_pill = "9.78s (1.54x) · 553 MB RAM · 30.8s CPU"
    elif t < 2.2:
        xdist_pill = f"Importing all libs... {t:.1f}s"
    elif t < 7.34:
        xdist_pill = f"Running mixed tests... {t:.1f}s"
    else:
        xdist_pill = f"2nd pass (-m serial)... {t:.1f}s"
    draw_status_pill(
        draw,
        card_x1 - 14,
        c2_y + 9,
        24,
        xdist_pill,
        fonts["pill"],
        RED_DIM if xdist_done else CARD_ALT,
        RED if xdist_done else BORDER,
        TEXT if xdist_done else MUTED,
    )

    xdist_workers = [
        ("Worker 0", "123 MB", 0.0, 2.05, 7.22),
        ("Worker 1", "122 MB", 0.0, 2.15, 7.34),
        ("Worker 2", "122 MB", 0.0, 2.10, 7.16),
        ("Worker 3", "121 MB", 0.0, 2.20, 7.30),
    ]
    wy = c2_y + 44
    for name, mem, s0, s1, s2 in xdist_workers:
        text(draw, (label_x, wy + 7), name, fonts["label"], TEXT, anchor="lm")
        text(draw, (bar_x - 12, wy + 7), mem, fonts["label_dim"], RED, anchor="rm")
        draw_segmented_bar(draw, bar_x, wy, bar_w, 14, t, [(s0, s1, RED), (s1, s2, AMBER)])
        wy += 24

    # 2nd pass (-m serial)
    sy = wy + 4
    text(draw, (label_x, sy + 7), "2nd pass (-m serial)", fonts["label"], MUTED, anchor="lm")
    draw_segmented_bar(
        draw,
        bar_x,
        sy,
        bar_w,
        14,
        t,
        [(7.34, 8.85, RED), (8.85, XDIST_END, AMBER)],
    )
    if t >= 7.34:
        recollect_x = t_to_x(XDIST_END, bar_x, bar_w) + 10
        text(
            draw,
            (recollect_x, sy + 7),
            "re-collects all 72 files" if xdist_done else "re-collecting...",
            fonts["label_dim"],
            MUTED if xdist_done else RED,
            anchor="lm",
        )

    # ==================== CARD 3: fast-pytest -j 4 ====================
    fast_done = t >= FAST_END
    rrect(
        draw,
        (card_x0, c3_y, card_x1, c3_y + c3_h),
        10,
        fill=CARD,
        outline=GREEN if fast_done else BORDER,
        width=2 if fast_done else 1,
    )
    for sec in (3, 6, 9, 12, 15):
        gx = t_to_x(float(sec), bar_x, bar_w)
        line(draw, (gx, c3_y + 38), (gx, c3_y + c3_h - 8), GRID, width=1)
    text(draw, (label_x, c3_y + 11), "fast-pytest -j 4", fonts["lane_title"], GREEN)
    text(
        draw,
        (label_x + 170, c3_y + 14),
        "Rust scan 9.6ms (0 Python) · import-affinity shards · auto serial",
        fonts["lane_sub"],
        MUTED,
    )
    fast_pill = (
        "DONE 6.84s (2.19x) · 389 MB (-30%) · 25.4s CPU"
        if fast_done
        else f"Running shards... {min(t, FAST_END):.1f}s"
    )
    draw_status_pill(
        draw,
        card_x1 - 14,
        c3_y + 9,
        24,
        fast_pill,
        fonts["pill"],
        GREEN_DIM if fast_done else CARD_ALT,
        GREEN if fast_done else BORDER,
        TEXT if fast_done else MUTED,
    )

    fast_shards = [
        ("Shard 0  pandas", "93 MB", 0.01, 0.95, 5.42, BLUE, BLUE_DIM),
        ("Shard 1  pandas", "93 MB", 0.01, 0.95, 5.50, BLUE, BLUE_DIM),
        ("Shard 2  pandas+xl", "93 MB", 0.01, 1.10, 6.02, BLUE, BLUE_DIM),
        ("Shard 3  polars+xl", "88 MB", 0.01, 0.85, 6.26, PURPLE, PURPLE_DIM),
    ]
    fy = c3_y + 45
    for name, mem, s0, s1, s2, col, col_dim in fast_shards:
        text(draw, (label_x, fy + 7.5), name, fonts["label"], TEXT, anchor="lm")
        text(draw, (bar_x - 12, fy + 7.5), mem, fonts["label_dim"], col, anchor="rm")
        draw_segmented_bar(draw, bar_x, fy, bar_w, 15, t, [(s0, s1, col_dim), (s1, s2, col)])
        fy += 26

    # Built-in serial lane
    fsy = fy + 4
    text(draw, (label_x, fsy + 7.5), "Serial lane (auto)", fonts["label"], TEXT, anchor="lm")
    text(draw, (bar_x - 12, fsy + 7.5), "2 files", fonts["label_dim"], GREEN, anchor="rm")
    draw_segmented_bar(draw, bar_x, fsy, bar_w, 15, t, [(6.26, FAST_END, GREEN)])

    # ==================== VERTICAL FINISH MARKERS & PLAYHEAD ====================
    bar_bands = [
        (c1_y + 40, c1_y + c1_h - 10),
        (c2_y + 40, c2_y + c2_h - 10),
        (c3_y + 41, c3_y + c3_h - 10),
    ]
    if fast_done:
        fx = t_to_x(FAST_END, bar_x, bar_w)
        for y0, y1 in bar_bands:
            dashed_vline(draw, fx, y0, y1, GREEN, width=1)
    if xdist_done:
        xx = t_to_x(XDIST_END, bar_x, bar_w)
        for y0, y1 in bar_bands:
            dashed_vline(draw, xx, y0, y1, RED, width=1)

    if fast_done:
        done_x = t_to_x(FAST_END, bar_x, bar_w) + 10
        done_msg = "2.94s faster than xdist · 8.18s faster than pytest"
        bbox = draw.textbbox((0, 0), done_msg, font=fonts["label_dim"])
        dw = (bbox[2] - bbox[0]) / S
        rrect(draw, (done_x - 4, fsy, done_x + dw + 6, fsy + 15), 3, fill=TRACK)
        text(
            draw,
            (done_x, fsy + 7.5),
            done_msg,
            fonts["label_dim"],
            GREEN,
            anchor="lm",
        )

    if t < SEQ_END:
        px = t_to_x(t, bar_x, bar_w)
        for y0, y1 in bar_bands:
            line(draw, (px, y0), (px, y1), CYAN, width=2)

    # ==================== BOTTOM SUMMARY CALLOUT ====================
    by = cards_bottom + 12
    bh = 56
    rrect(
        draw,
        (card_x0, by, card_x1, by + bh),
        10,
        fill=CARD_ALT if fast_done else CARD,
        outline=CYAN if fast_done else BORDER,
    )
    text(
        draw,
        (W / 2, by + 18),
        "cold -j 4: 7.39s / 404 MB (beats xdist -n 8: 8.07s / 1,045 MB)   ·   warm -j 8: 4.36s (3.45x) / 743 MB",
        fonts["footer_b"],
        CYAN if fast_done else MUTED,
        anchor="mm",
    )
    text(
        draw,
        (W / 2, by + 39),
        "--changed (bizapp/rules.py): 0.88s (17.0x faster, 169 MB, 0 pandas/polars)   ·   --changed (polars): 2.83s (5.3x)",
        fonts["footer"],
        TEXT if fast_done else DIM,
        anchor="mm",
    )

    return img.resize((W, H), Image.Resampling.LANCZOS)


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "assets" / "how-it-works.gif"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fonts = load_fonts()
    frames: list[Image.Image] = []
    durations: list[int] = []

    # Animate t = 0.0 -> 15.20s across 76 frames (~5.3s playback + 3.2s final hold)
    steps = 76
    for i in range(steps + 1):
        t = (i / steps) * MAX_T
        frames.append(render_frame(t, fonts))
        durations.append(70)

    # Hold final frame for 3.2 seconds so viewers can read the numbers
    durations[-1] = 3200

    # Quantize with a shared palette derived from a frame containing all colors
    palette_src = frames[-1].quantize(
        colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE
    )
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
