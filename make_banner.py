#!/usr/bin/env python3
"""
GitHub Profile Banner Generator (Master Prompt pipeline)

Builds dark.svg and light.svg: a 1180x610 terminal window titled
"profile.sh --live". Left ~38% is a portrait frame (VISUAL.MAP) built from
your photo via: head+shoulders crop -> 300x340 grid -> contrast 1.3x ->
autocontrast(cutoff=1) -> UnsharpMask(radius=3, percent=140) ->
1-bit Floyd-Steinberg dither (serpentine). Right is SYSTEM.INFO with dotted
leaders, pulsing red LIVE badge, and a coloured pill with your handle.

Dark mode: background segmented out (colour-distance threshold, binary closing,
fill holes, largest component), dots draw the lit subject.
Light mode: background kept, dots draw the dark parts of the photo.
Single hue — all tone from dot density.

Run:  python3 make_banner.py
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageFilter, ImageDraw

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PHOTO_PATH = Path(
    "/home/pranjal/Pictures/photo_6264795733999424084_y (1).jpg"
)
OUT_DIR = Path(__file__).resolve().parent

W, H = 1180, 610          # banner size
PORTRAIT_W, PORTRAIT_H = 300, 340   # dither grid
PORTRAIT_PX = 300         # px wide on screen
PORTRAIT_PY = 340         # px tall on screen

# Palette — Dark Red theme
PORTRAIT_DARK = "#DC2626"    # portrait hue, dark mode (bright red)
PORTRAIT_LIGHT = "#B91C1C"   # portrait hue, light mode (deep red)
UI_CHROME_DARK = "#7F1D1D"   # UI chrome, dark mode (dark maroon)
UI_CHROME_LIGHT = "#DC2626"  # UI chrome, light mode (red)
ACCENT = "#EF4444"           # accent (bright red)
BG_DARK = "#180707"          # background dark (near-black dark red)
BG_LIGHT = "#FFF1F2"         # background light (off-white light red)
TERMINAL_BORDER_DARK = "#450A0A"
TERMINAL_BORDER_LIGHT = "#FECACA"

# Your details (from resume)
NAME = "Pranjal Saini"
ROLE = "AI/ML Engineer | NLP Engineer | LLM Engineer"
ORIGIN = "Barabanki, Uttar Pradesh, India"
EDUCATION = "Diploma CSE, Govt Polytechnic Unnao"
STATUS = "Building + Learning + Shipping"
TOOLCHAIN = "PyTorch, FastAPI, React, Git, Linux"
CORE_LANG = "Python, JavaScript"
CORE_FRONTEND = "React, Tailwind"
CORE_BACKEND = "FastAPI, Pydantic"
CORE_DATABASE = "SQLite, ChromaDB, FAISS"
CORE_INFRA = "Docker, Vercel, Hugging Face"
GRID_MAIL = "pranjalsaini05858@gmail.com"
GRID_PORTFOLIO = "pranjal-saini.vercel.app"
GRID_LINKEDIN = "linkedin.com/in/pranjal-saini"
GRID_GITHUB = "github.com/avan-codes"
GRID_FACEBOOK = "x.com/advait_pranjal"

FONT_SIZE_LABEL = 13
FONT_SIZE_VALUE = 14
FONT_SIZE_LIVE = 12
FONT_SIZE_PILL = 14
ROW_SPACING = 23
LINE_HEIGHT = 17

# ---------------------------------------------------------------------------
# Photo pipeline
# ---------------------------------------------------------------------------

def load_and_crop_portrait(path: Path, out_w: int, out_h: int) -> Image.Image:
    """Head + shoulders crop (not tight face), then resize to grid."""
    im = Image.open(path).convert("RGB")
    iw, ih = im.size
    # Head-and-shoulders: center crop, slightly wider than tall
    crop_w = int(iw * 0.85)
    crop_h = int(ih * 0.85)
    left = (iw - crop_w) // 2
    top = (ih - crop_h) // 2 - int(ih * 0.05)  # bias up for headroom
    top = max(0, min(top, ih - crop_h))
    im = im.crop((left, top, left + crop_w, top + crop_h))
    im = im.resize((out_w, out_h), Image.LANCZOS)
    return im


def apply_contrast_sharpen(im: Image.Image) -> Image.Image:
    """Contrast 1.3x, autocontrast(cutoff=1), UnsharpMask(radius=3, percent=140)."""
    from PIL import ImageEnhance
    im = ImageOps.autocontrast(im, cutoff=1)
    im = ImageEnhance.Contrast(im).enhance(1.3)
    im = im.filter(ImageFilter.UnsharpMask(radius=3, percent=140, threshold=3))
    return im


def floyd_steinberg_dither(gray: np.ndarray, target_density: float = 0.34) -> np.ndarray:
    """1-bit Floyd-Steinberg dither, serpentine order.
    Calibrates threshold so dot density lands near target_density (~17k/102k cells).
    Returns bool array (True=dot)."""
    h, w = gray.shape
    arr = gray.astype(np.float32) / 255.0

    def render(thr):
        out = np.zeros((h, w), dtype=bool)
        a = arr.copy()
        for y in range(h):
            x_range = range(w) if y % 2 == 0 else range(w - 1, -1, -1)
            for x in x_range:
                old = a[y, x]
                new = 1.0 if old >= thr else 0.0
                out[y, x] = new > 0.5
                err = old - new
                if x + 1 < w:
                    a[y, x + 1] += err * 7 / 16
                if y + 1 < h:
                    if x - 1 >= 0:
                        a[y + 1, x - 1] += err * 3 / 16
                    a[y + 1, x] += err * 5 / 16
                    if x + 1 < w:
                        a[y + 1, x + 1] += err * 1 / 16
        return out

    # Binary search threshold for target density
    lo, hi = 0.05, 0.95
    best = render(0.5)
    for _ in range(24):
        mid = (lo + hi) / 2
        out = render(mid)
        d = out.mean()
        if abs(d - target_density) < abs(best.mean() - target_density):
            best = out
        if d > target_density:
            lo = mid  # need higher threshold -> fewer dots
        else:
            hi = mid
    return best


def segment_background(rgb: np.ndarray) -> np.ndarray:
    """
    Background mask for dark mode.
    Sample 4 corners as background, threshold on colour distance,
    binary closing, fill holes, keep largest component.
    Returns True where subject (foreground) is.
    """
    from scipy import ndimage
    h, w, _ = rgb.shape
    # Sample corners (10px deep) as background
    corner = np.concatenate([
        rgb[:10, :10].reshape(-1, 3), rgb[:10, -10:].reshape(-1, 3),
        rgb[-10:, :10].reshape(-1, 3), rgb[-10:, -10:].reshape(-1, 3),
    ], axis=0)
    bg_color = corner.mean(axis=0)
    dist = np.linalg.norm(rgb.astype(np.float32) - bg_color, axis=2)
    # Subject = far from background colour
    fg = dist > 55
    # Binary closing to fill small gaps inside subject
    fg = ndimage.binary_closing(fg, structure=np.ones((5, 5)), iterations=2)
    # Fill holes
    fg = ndimage.binary_fill_holes(fg)
    # Keep largest component
    labeled, n = ndimage.label(fg)
    if n == 0:
        return fg
    sizes = ndimage.sum(fg, labeled, range(1, n + 1))
    largest = int(np.argmax(sizes)) + 1
    fg = labeled == largest
    return fg


def dots_to_paths(dots: np.ndarray, px: float, py: float,
                  dot_size: float = 0.72) -> str:
    """Convert bool dot grid to SVG <path> runs (shape-rendering crispEdges)."""
    h, w = dots.shape
    paths = []
    # Group adjacent dots in each row into runs for compactness
    for y in range(h):
        run_start = None
        for x in range(w):
            if dots[y, x]:
                if run_start is None:
                    run_start = x
            else:
                if run_start is not None:
                    x0 = run_start * px
                    x1 = (x - 1) * px + px * dot_size
                    yy = y * py + py * (1 - dot_size) / 2
                    dd = py * dot_size
                    paths.append(f"M{x0:.2f},{yy:.2f}h{(x1-x0):.2f}v{dd:.2f}h-{(x1-x0):.2f}Z")
                    run_start = None
        if run_start is not None:
            x0 = run_start * px
            x1 = (w - 1) * px + px * dot_size
            yy = y * py + py * (1 - dot_size) / 2
            dd = py * dot_size
            paths.append(f"M{x0:.2f},{yy:.2f}h{(x1-x0):.2f}v{dd:.2f}h-{(x1-x0):.2f}Z")
    return " ".join(paths)


# ---------------------------------------------------------------------------
# SVG assembly
# ---------------------------------------------------------------------------

def rect(x, y, w_, h_, fill, rx=0, stroke=None, stroke_width=None):
    s = f'<rect x="{x}" y="{y}" width="{w_}" height="{h_}" fill="{fill}"'
    if rx:
        s += f' rx="{rx}"'
    if stroke:
        s += f' stroke="{stroke}"'
    if stroke_width is not None:
        s += f' stroke-width="{stroke_width}"'
    s += " />"
    return s


def circle(cx, cy, r, fill):
    return f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" />'


def text(x, y, content, fill, size, font_family="Courier New, Courier, monospace",
         weight=None, text_length=None, length_adjust=None):
    s = f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" font-family="{font_family}"'
    if weight:
        s += f' font-weight="{weight}"'
    if text_length is not None:
        s += f' textLength="{text_length}"'
    if length_adjust:
        s += f' lengthAdjust="{length_adjust}"'
    s += f">{content}</text>"
    return s


def path(d, fill, class_=None):
    s = f'<path d="{d}" fill="{fill}" shape-rendering="crispEdges"'
    if class_:
        s += f' class="{class_}"'
    s += " />"
    return s


def build_banner(dots: np.ndarray, fg_mask: np.ndarray, dark: bool) -> str:
    if dark:
        portrait_color = PORTRAIT_DARK
        ui_chrome = UI_CHROME_DARK
        bg = BG_DARK
        border = TERMINAL_BORDER_DARK
        prompt_color = ACCENT
        cmd_color = "#FCA5A5"
        header_fill = "#450A0A"
        text_color = "#FCA5A5"
        role_color = "#F87171"
        name_color = "#F87171"
        dot_color = portrait_color
        # Dark mode: dots draw the lit subject on cleared panel
        dot_grid = dots & fg_mask
        panel_bg = BG_DARK
    else:
        portrait_color = PORTRAIT_LIGHT
        ui_chrome = UI_CHROME_LIGHT
        bg = BG_LIGHT
        border = TERMINAL_BORDER_LIGHT
        prompt_color = "#B91C1C"
        cmd_color = "#7F1D1D"
        header_fill = "#FECACA"
        text_color = "#7F1D1D"
        role_color = "#B91C1C"
        name_color = "#DC2626"
        dot_color = portrait_color
        # Light mode: dots draw dark parts of photo; keep background
        dot_grid = dots & (~fg_mask)
        panel_bg = BG_LIGHT

    px = PORTRAIT_PX / PORTRAIT_W
    py = PORTRAIT_PY / PORTRAIT_H

    # ---- Layout ----
    pad = 24
    terminal_x, terminal_y = pad, pad
    terminal_w, terminal_h = W - 2 * pad, H - 2 * pad
    header_h = 34

    # Portrait frame: left ~38%
    frame_w = int(terminal_w * 0.38) - 20
    frame_x = terminal_x + 20
    frame_y = terminal_y + header_h + 16
    frame_h = terminal_h - header_h - 32

    # Portrait centered in frame
    portrait_x = frame_x + (frame_w - PORTRAIT_PX) / 2
    portrait_y = frame_y + (frame_h - PORTRAIT_PY) / 2

    # Info panel: right side
    info_x = terminal_x + terminal_w * 0.44
    info_w = terminal_w - 20 - (info_x - terminal_x)

    # ---- Build SVG ----
    lines = []
    lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    lines.append('  <defs>')
    lines.append(f'    <style>')
    lines.append(f'      .terminal {{ fill: {bg}; stroke: {border}; stroke-width: 2; rx: 8; }}')
    lines.append(f'      .header {{ fill: {header_fill}; }}')
    lines.append(f'      .dot {{ fill: {dot_color}; }}')
    lines.append(f'      .text {{ fill: {text_color}; font-family: "Courier New", Courier, monospace; }}')
    lines.append(f'      .name {{ fill: {name_color}; font-weight: bold; }}')
    lines.append(f'      .role {{ fill: {role_color}; }}')
    lines.append(f'      .prompt {{ fill: {prompt_color}; font-weight: bold; }}')
    lines.append(f'      .cmd {{ fill: {cmd_color}; }}')
    lines.append(f'      .live {{ fill: #ef4444; animation: pulse 2s infinite; }}')
    lines.append(f'      @keyframes pulse {{ 0%,50% {{ opacity: 1; }} 51%,100% {{ opacity: 0.4; }} }}')
    lines.append(f'      .cursor {{ fill: {ui_chrome}; animation: blink 1s infinite; }}')
    lines.append(f'      @keyframes blink {{ 0%,50% {{ opacity: 1; }} 51%,100% {{ opacity: 0; }} }}')
    lines.append(f'    </style>')
    lines.append(f'  </defs>')

    # Terminal window
    lines.append(rect(terminal_x, terminal_y, terminal_w, terminal_h, bg, rx=8,
                      stroke=border, stroke_width=2))
    lines.append(rect(terminal_x, terminal_y, terminal_w, header_h, header_fill,
                      rx=8))
    # Header dots
    lines.append(circle(terminal_x + 24, terminal_y + 17, 6, "#EF4444"))
    lines.append(circle(terminal_x + 44, terminal_y + 17, 6, "#DC2626"))
    lines.append(circle(terminal_x + 64, terminal_y + 17, 6, "#7F1D1D"))

    # Portrait frame border
    lines.append(rect(frame_x, frame_y, frame_w, frame_h, "none",
                      stroke=border, stroke_width=1))
    lines.append(text(frame_x + 10, frame_y + 22, "VISUAL.MAP", ui_chrome, 11, weight="bold"))

    # Portrait dots
    dot_paths = dots_to_paths(dot_grid, px, py)
    if dot_paths:
        lines.append(f'  <g transform="translate({portrait_x:.1f},{portrait_y:.1f})">')
        lines.append(f'    {path(dot_paths, dot_color)}')
        lines.append(f'  </g>')

    # ---- Info panel ----
    cx = info_x
    cy = terminal_y + header_h + 20

    # Title
    lines.append(text(cx, cy, "profile.sh --live", ui_chrome, 16, weight="bold"))
    cy += ROW_SPACING

    # LIVE badge (pulsing red)
    lines.append(text(cx, cy, "\u25cf LIVE", "#ef4444", FONT_SIZE_LIVE))
    # pill with handle
    pill_text = f"@{NAME.split()[0].lower()}-codes"
    lines.append(text(cx + 90, cy, pill_text, ui_chrome, FONT_SIZE_PILL, weight="bold"))
    cy += ROW_SPACING + 4

    def kv(label, value, color=None, value_color=None):
        nonlocal cy
        c = color or ui_chrome
        vc = value_color or text_color
        # Compute dotted leader
        label_w = len(label) * 6.2
        val_w = len(value) * 6.8
        leader_len = max(40, info_w - label_w - val_w - 30)
        dots_leader = "." * int(leader_len / 7)
        lines.append(text(cx, cy, label, c, FONT_SIZE_LABEL,
                          text_length=label_w, length_adjust="spacingAndGlyphs"))
        lines.append(text(cx + label_w + 8, cy, dots_leader, "#6b7280", FONT_SIZE_VALUE))
        lines.append(text(cx + label_w + 10 + leader_len, cy, value, vc,
                          FONT_SIZE_VALUE, text_length=val_w,
                          length_adjust="spacingAndGlyphs"))
        cy += ROW_SPACING

    kv("Subject", NAME)
    kv("Role", ROLE)
    kv("Origin", ORIGIN)
    kv("Education", EDUCATION)
    kv("Status", STATUS, value_color=ACCENT)
    kv("ToolChain", TOOLCHAIN)
    cy += 6
    kv("Core.Lang", CORE_LANG)
    kv("Core.Frontend", CORE_FRONTEND)
    kv("Core.Backend", CORE_BACKEND)
    kv("Core.Database", CORE_DATABASE)
    kv("Core.Infra", CORE_INFRA)
    cy += 6
    kv("Grid.Mail", GRID_MAIL)
    kv("Grid.Portfolio", GRID_PORTFOLIO)
    kv("Grid.LinkedIn", GRID_LINKEDIN)
    kv("Grid.GitHub", GRID_GITHUB)
    kv("Grid.Facebook", GRID_FACEBOOK)

    # Prompt line at bottom
    py_ = terminal_y + terminal_h - 30
    lines.append(text(terminal_x + 20, py_, "$", prompt_color, 14))
    lines.append(text(terminal_x + 40, py_, "cat ~/banner.txt _", cmd_color, 14))
    lines.append(text(terminal_x + 200, py_, "\u2588", ui_chrome, 14))  # cursor

    lines.append("</svg>")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    from PIL import ImageEnhance  # noqa
    print(f"Loading photo: {PHOTO_PATH}")
    im = load_and_crop_portrait(PHOTO_PATH, PORTRAIT_W, PORTRAIT_H)
    print(f"Cropped+resized to {im.size}")

    print("Applying contrast + sharpen...")
    im = apply_contrast_sharpen(im)

    gray = np.array(im.convert("L"), dtype=np.float32)
    rgb = np.array(im)

    print("Running Floyd-Steinberg dither (serpentine)...")
    dots = floyd_steinberg_dither(gray)
    ink = dots.mean()
    print(f"Dot density: {ink:.3f} ({dots.sum()} dots)")

    print("Segmenting background...")
    fg_mask = segment_background(rgb)
    print(f"Foreground (subject) coverage: {fg_mask.mean():.3f}")

    # Evenness metric (Master Prompt): check dots are scattered, not patchy
    # Divide into 5x5 blocks, measure density variance
    block_densities = []
    bh, bw = dots.shape[0] // 5, dots.shape[1] // 5
    for by in range(5):
        for bx in range(5):
            blk = dots[by*bh:(by+1)*bh, bx*bw:(bx+1)*bw]
            block_densities.append(blk.mean())
    evenness = float(np.std(block_densities)) if block_densities else 0
    print(f"Evenness metric (lower=better, ~0.05 good): {evenness:.3f}")

    for dark, name in [(False, "light"), (True, "dark")]:
        svg = build_banner(dots, fg_mask, dark=dark)
        out = OUT_DIR / f"{name}.svg"
        out.write_text(svg)
        size_kb = out.stat().st_size / 1024
        print(f"Wrote {out} ({size_kb:.1f} KB)")

    print("\nDone. Now push dark.svg and light.svg to the profile repo root.")


if __name__ == "__main__":
    main()
