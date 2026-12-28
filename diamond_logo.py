"""
iDiamond logo: a classic cut diamond whose whole surface is drawn as brain folds.

- The only outer outline is the diamond silhouette (table, crown, girdle, pointed pavilion).
- Every interior line is a meandering gyrus curve (smooth cubic Béziers) that follows the
  gem geometry: it runs down the crown, bends at the girdle and converges on the bottom point.
- A vertical fissure from the table to the point splits the gem into two "hemispheres".

Palette: soft lavender folds, pastel ice-blue folds, pearl-white fill and highlights,
deep slate outline and fissure.

Usage:
    from diamond_logo import diamond_brain_svg, LOGO_CSS
    st.markdown(f"<style>{LOGO_CSS}</style>", unsafe_allow_html=True)
    st.markdown(diamond_brain_svg(220, draw=True), unsafe_allow_html=True)

Run this file to export assets/logo.svg (used as the favicon):
    python diamond_logo.py
"""

# ----------------------------------------------------------------------------------
# Imports
# ----------------------------------------------------------------------------------
import math
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------------
# Palette and geometry (viewBox 0 0 200 200)
# ----------------------------------------------------------------------------------
LAVENDER, ICE_BLUE, PEARL, SLATE = "#7C6EE6", "#A5D8FF", "#FFFFFF", "#2E3440"   # soothing pastel palette

TABLE_L, TABLE_R = (62, 30), (138, 30)          # flat top
GIRDLE_L, GIRDLE_R = (18, 72), (182, 72)        # widest line
CULET = (100, 184)                              # pointed bottom
MID_X = 100                                     # longitudinal fissure
SILHOUETTE = (f"M{TABLE_L[0]},{TABLE_L[1]} L{TABLE_R[0]},{TABLE_R[1]} L{GIRDLE_R[0]},{GIRDLE_R[1]} "
              f"L{CULET[0]},{CULET[1]} L{GIRDLE_L[0]},{GIRDLE_L[1]} Z")

CENTRE = (100, 78)    # nested contours shrink towards this point
LEVELS = [0.15, 0.27, 0.39, 0.51, 0.63, 0.75, 0.87, 0.97]   # contour sizes (1.0 = the silhouette)


# ----------------------------------------------------------------------------------
# Fold geometry helpers
# ----------------------------------------------------------------------------------
def _lerp(a, b, t):
    # Point between a and b
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _sample(poly, a=0.0, b=1.0, n=46):
    """n points along a polyline between fractions a..b of its length."""
    seg = [math.dist(p, q) for p, q in zip(poly, poly[1:])]
    total = sum(seg)
    pts = []
    for s in np.linspace(a * total, b * total, n):
        for (p, q), L in zip(zip(poly, poly[1:]), seg):
            if s <= L or (p, q) == (poly[-2], poly[-1]):
                t = min(1.0, s / L) if L else 0.0
                x, y = _lerp(p, q, t)
                pts.append((x, y, (q[0] - p[0]) / L, (q[1] - p[1]) / L))   # point + direction
                break
            s -= L
    return pts


def _smooth_path(pts):
    """Catmull-Rom through the points, written as cubic Bézier segments."""
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for i in range(len(pts) - 1):
        p0, p1, p2 = pts[max(i - 1, 0)], pts[i], pts[i + 1]
        p3 = pts[min(i + 2, len(pts) - 1)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
    return d


def _mirror(d):
    """Mirror a path string around the fissure (x -> 200 - x)."""
    out, nums = [], d.replace("M", " M ").replace("C", " C ").split()
    for tok in nums:
        if "," in tok:
            x, y = tok.split(",")
            out.append(f"{2 * MID_X - float(x):.1f},{y}")
        else:
            out.append(tok)
    return " ".join(out).replace("M ", "M").replace("C ", "C")


def _round_corners(poly, iterations=3):
    """Chaikin smoothing: cuts every corner so the contour bends in a soft curve (ends kept)."""
    for _ in range(iterations):
        new = [poly[0]]
        for p, q in zip(poly, poly[1:]):
            new += [(p[0] * .75 + q[0] * .25, p[1] * .75 + q[1] * .25),
                    (p[0] * .25 + q[0] * .75, p[1] * .25 + q[1] * .75)]
        new.append(poly[-1])
        poly = new
    return poly


def _gyrus(poly, amp_scale, wavelength, phase, a=0.0, b=1.0, harmonic=0.18, n=90):
    """Irregular gyral undulation along a contour; amplitude follows the local spacing."""
    out = []
    pts = _sample(poly, a, b, n=n)
    length = sum(math.dist(p, q) for p, q in zip(poly, poly[1:])) * (b - a)
    for i, (x, y, dx, dy) in enumerate(pts):
        s = i / (len(pts) - 1) * length
        amp = amp_scale * math.dist((x, y), CENTRE)                  # wider gaps -> deeper folds
        amp *= min(1.0, (MID_X - x) / 6)                              # flatten near the fissure
        wave = math.sin(2 * math.pi * s / wavelength + phase) + harmonic * math.sin((4.6 if harmonic > 0.3 else 3) * math.pi * s / wavelength + 2 * phase)
        px, py = x - dy * amp * wave, y + dx * amp * wave
        out.append((min(px, MID_X - 3.2), py))                        # never cross the fissure
    return out


def _angular(poly, amp_scale, wavelength, phase, a, b, style):
    """Fold made only of straight segments with sharp corners.

    style "zigzag":  crisp V-shaped teeth (like gem cuts)
    style "circuit": flat-topped steps (trapezoid wave), a geometric maze look
    """
    length = sum(math.dist(p, q) for p, q in zip(poly, poly[1:])) * (b - a)
    per = wavelength / (2 if style == "zigzag" else 4)                # distance between corners
    n = max(2, round(length / per))
    shift = int(phase * 10) % 4
    out = []
    for i, (x, y, dx, dy) in enumerate(_sample(poly, a, b, n=n + 1)):
        amp = amp_scale * math.dist((x, y), CENTRE) * min(1.0, (MID_X - x) / 6)
        if style == "zigzag":
            sign = 1 if (i + shift) % 2 else -1
        else:
            sign = 1 if (i + shift) % 4 < 2 else -1
        if i in (0, n):
            sign *= 0.4                                                # calmer ends
        out.append((min(x - dy * amp * sign, MID_X - 3.2), y + dx * amp * sign))
    return out


def _straight_path(pts):
    """Polyline with straight segments (no curves)."""
    return "M" + " L ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _build_folds(style="smooth"):
    """Nested, meandering diamond contours (left half), each split into two sulci, then mirrored."""
    rng = np.random.default_rng(5)
    half = [(MID_X, TABLE_L[1]), TABLE_L, GIRDLE_L, CULET]          # left half of the silhouette
    step = LEVELS[1] - LEVELS[0]                                   # regular spacing between contours
    left = []
    for k, sc in enumerate(LEVELS):
        poly = [(CENTRE[0] + sc * (x - CENTRE[0]), CENTRE[1] + sc * (y - CENTRE[1])) for x, y in half]
        if style == "smooth":
            poly = _round_corners(poly)                                # soft bends only for the smooth style
        cut = 0.42 + 0.16 * ((k * 7) % 3) / 2 + rng.uniform(-.04, .04)   # where the contour splits in two
        gap = 0.025
        wl_orig = 25 + (wl_raw := rng.uniform(0, 1)) * 6               # original wavelength range 25-31
        wl = 36 + wl_raw * 8
        ph = rng.uniform(0, 6.3)
        colour, width = (LAVENDER, rng.uniform(2.4, 3.0)) if k % 2 == 0 else (ICE_BLUE, rng.uniform(1.8, 2.4))
        for j, (a, b) in enumerate([(0.0, cut - gap), (cut + gap, 1.0)]):
            amp = 0.40 * step * (0.45 if sc > 0.95 else 1.0)
            if style == "smooth":
                d = _smooth_path(_gyrus(poly, amp, wl, ph + j * 1.7, a, b))
            elif style == "original":                                  # the approved brain-in-diamond folds
                d = _smooth_path(_gyrus(poly, 0.42 * step * (0.45 if sc > 0.95 else 1.0), wl_orig, ph + j * 1.7,
                                        a, b, harmonic=0.45, n=70))
            else:
                pts = _angular(poly, amp * 0.9, wl * (0.42 if style == "zigzag" else 0.55), ph + j * 1.7, a, b, style)
                d = _straight_path(pts)
            pts = [tuple(map(float, t.split(","))) for t in d.replace("M", "").replace("L", " ").replace("C", " ").split()]
            left.append((d, colour, round(width, 1), min(y for _, y in pts),
                         "long" if k % 2 == 0 else "gyrus", k))
    right = [(_mirror(d), c, w, y, kind, k) for d, c, w, y, kind, k in left]
    folds = []
    for pair in zip(left, right):                               # interleave left / right for the draw-in
        folds += pair
    return [f[:5] for f in sorted(folds, key=lambda f: f[5])]   # grow from the centre outwards


def _build_cubes(edge=17.0, centre=(100.0, 84.0)):
    """Isometric cube pattern (tumbling blocks) covering the diamond.

    Each cube is a pointy-top hexagon split into 3 faces (top / left / right) by a "Y".
    Returns a list of cubes: (faces, lines, top_y); faces = [(d, fill), ...], lines = [d, ...].
    """
    w = edge * math.sqrt(3)                                    # hexagon width
    cubes = []
    for row in range(-5, 6):
        cy = centre[1] + row * 1.5 * edge
        for col in range(-5, 6):
            cx = centre[0] + col * w + (w / 2 if row % 2 else 0)
            if not (8 < cx < 192 and 18 < cy < 196):
                continue                                         # far outside the gem
            top, bottom = (cx, cy - edge), (cx, cy + edge)
            ul, ur = (cx - w / 2, cy - edge / 2), (cx + w / 2, cy - edge / 2)
            ll, lr = (cx - w / 2, cy + edge / 2), (cx + w / 2, cy + edge / 2)
            c = (cx, cy)
            P = lambda *pts: "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + " Z"
            faces = [(P(top, ur, c, ul), "#FFFFFF"),             # top face: pearl white
                     (P(ul, c, bottom, ll), "#DCD5FF"),           # left face: soft lavender
                     (P(c, ur, lr, bottom), "#CDE9FF")]           # right face: ice blue
            lines = [P(top, ur, lr, bottom, ll, ul),             # cube outline (hexagon)
                     "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in (ul, c, ur)),   # the "Y" ...
                     f"M{cx:.1f},{cy:.1f} L{bottom[0]:.1f},{bottom[1]:.1f}"]        # ... and its stem
            cubes.append((faces, lines, cy - edge))
    return sorted(cubes, key=lambda cb: (math.dist((cb[0][0][0] and 0, cb[2]), (0, centre[1]))))


CUBES = _build_cubes()
CUBES_SMALL = _build_cubes(edge=30.0, centre=(100.0, 92.0))   # fewer, bigger cubes for the 36 px logo

# Classic cut diamond: 5 crown facets (between table and girdle) + 3 pavilion facets (down to the point)
_T = [(62, 30), (100, 30), (138, 30)]                 # table corners
_G = [(18, 72), (81, 72), (119, 72), (182, 72)]       # girdle points
_C = (100, 184)                                       # culet (bottom point)
CLASSIC_FACETS = [                                    # (polygon, fill): soft gem shading
    ([_G[0], _T[0], _G[1]], "#EFEBFF"),
    ([_T[0], _G[1], _T[1]], "#FFFFFF"),
    ([_T[1], _G[1], _G[2]], "#CDE9FF"),
    ([_T[1], _G[2], _T[2]], "#FFFFFF"),
    ([_T[2], _G[2], _G[3]], "#DCD5FF"),
    ([_G[0], _G[1], _C], "#B9AEF5"),
    ([_G[1], _G[2], _C], "#E6F4F8"),
    ([_G[2], _G[3], _C], "#A5D8FF"),
]
CLASSIC_LINES = [                                     # inner facet edges (drawn in on load)
    f"M{_G[0][0]},{_G[0][1]} L{_G[3][0]},{_G[3][1]}",                     # girdle
    "M{},{} L{},{} L{},{} L{},{} L{},{}".format(*_T[0], *_G[1], *_T[1], *_G[2], *_T[2]),   # crown zigzag
    "M{},{} L{},{} L{},{}".format(*_G[1], *_C, *_G[2]),                    # pavilion lines (inner)
]

FOLD_STYLE = "bright"    # "bright" (glowing, no inner lines), "original" (approved brain-in-diamond), "classic" (normal diamond), "cubes" (isometric cube lines), "zigzag" / "circuit" (straight) or "smooth" (curves)
FOLDS_BY_STYLE = {st: _build_folds(st) for st in ("original", "smooth", "zigzag", "circuit")}   # computed once
FOLDS = FOLDS_BY_STYLE.get(FOLD_STYLE, FOLDS_BY_STYLE["zigzag"])
# Fissure: a straight centre line (gently wavy only in the smooth style)
FISSURES = {"original": _smooth_path([(MID_X + 1.1 * math.sin(i * 0.9), 30 + i * 154 / 22) for i in range(23)]),
            "smooth": _smooth_path([(MID_X + 1.1 * math.sin(i * 0.9), 30 + i * 154 / 22) for i in range(23)]),
            "zigzag": f"M{MID_X},30 L{MID_X},184", "circuit": f"M{MID_X},30 L{MID_X},184"}
FISSURE = FISSURES.get(FOLD_STYLE, "")


# ----------------------------------------------------------------------------------
# CSS: draw-in, light sweep, sparkle twinkle, neural glow on hover, reduced motion
# ----------------------------------------------------------------------------------
LOGO_CSS = """
.dbrain { display: inline-block; vertical-align: middle; overflow: visible; }
.dbrain .db-fold, .dbrain .db-outline { stroke-dasharray: 1; stroke-dashoffset: 0; }
/* 1) on load: folds draw themselves in (staggered, ~1.5 s), then the outline closes */
.dbrain.db-draw .db-fold { animation: dbDraw .5s ease-out calc(var(--i) * 25ms) both; }
.dbrain.db-draw .db-outline { animation: dbDraw .45s ease-in-out 1.15s both; }
.dbrain.db-draw .db-fill { animation: dbFade .6s ease-out both; }
.dbrain.db-draw .db-face { animation: dbFade .5s ease-out calc(var(--i) * 30ms) both; }
@keyframes dbDraw { from { stroke-dashoffset: 1; } to { stroke-dashoffset: 0; } }
@keyframes dbFade { from { opacity: 0; } }
/* 2) idle: diagonal light sweep every ~4 s + twinkling crown sparkle */
.dbrain .db-sweep { animation: dbSweep 4s ease-in-out infinite; }
@keyframes dbSweep { 0%, 45% { transform: translate(-170px, -170px); } 100% { transform: translate(170px, 170px); } }
.dbrain .db-spark { transform-box: fill-box; transform-origin: center; animation: dbTwinkle 2.2s ease-in-out infinite; }
@keyframes dbTwinkle { 0%, 100% { transform: scale(.3) rotate(0deg); opacity: .35; }
                       50% { transform: scale(1.1) rotate(45deg); opacity: 1; } }
/* 3) hover: folds glow like neural activity, travelling from top to bottom */
.dbrain:hover .db-fold { animation: dbNeural 1.6s ease-in-out calc(var(--y) * 1s) infinite; }
.dbrain.db-draw:hover .db-fold { animation: dbDraw .5s ease-out calc(var(--i) * 25ms) both,
                                            dbNeural 1.6s ease-in-out calc(var(--y) * 1s) infinite; }
@keyframes dbNeural { 0%, 100% { stroke: var(--c); filter: none; }
                      50% { stroke: #9B8CFF; filter: drop-shadow(0 0 2.5px #A5D8FF); } }
/* 4) people who prefer less motion get the finished logo, without animation */
@media (prefers-reduced-motion: reduce) {
  .dbrain *, .dbrain:hover * { animation: none !important; }
  .dbrain .db-sweep { display: none; }
}
"""

_COUNTER = [0]      # unique ids: several logos can be on one page


# ----------------------------------------------------------------------------------
# SVG builder
# ----------------------------------------------------------------------------------
def diamond_brain_svg(size=36, draw=False, title="iDiamond", uid=None, style=None):
    """Inline SVG of the logo. draw=True plays the draw-in animation (use for the big logo).

    uid: fixed id for this placement (keeps the HTML identical between reruns, so the
    animation does not restart); without it a unique counter id is used.
    """
    _COUNTER[0] += 1
    u = f"db-{uid}" if uid else f"db{_COUNTER[0]}"
    y_min, y_max = 26, 120
    small = size < 64                       # tiny logo: only the long folds, drawn bolder
    scale = 2.6 if small else 1.0
    folds = "".join(
        f'<path class="db-fold" pathLength="1" d="{d}" stroke="{LAVENDER if small else c}" '
        f'stroke-width="{w * scale:.1f}" style="--i:{i};--y:{max(0.0, (y - y_min) / (y_max - y_min)):.2f};--c:{c}"/>'
        for i, (d, c, w, y, kind) in enumerate(FOLDS_BY_STYLE.get(style or FOLD_STYLE, [])) if not (small and kind == "gyrus"))
    style = style or FOLD_STYLE
    fissure = ""
    bright = style == "bright"
    if bright:
        # Bright diamond: luminous gradient body + classic facet lines (girdle, crown, pavilion) that draw in
        folds = "".join(f'<path class="db-fold" pathLength="1" d="{d}" stroke="{LAVENDER}" '
                        f'stroke-width="{2.2 * (1.8 if small else 1):.1f}" style="--i:{i * 5};--y:{i / 2:.2f};--c:{LAVENDER}"/>'
                        for i, d in enumerate(CLASSIC_LINES))
    elif style == "classic":
        # Normal diamond: shaded facets (fade in) + slate facet edges (draw in)
        faces = "".join(f'<path class="db-face" d="M{" L".join(f"{x},{y}" for x, y in poly)} Z" fill="{f}" style="--i:{i}"/>'
                        for i, (poly, f) in enumerate(CLASSIC_FACETS))
        lines = "".join(f'<path class="db-fold" pathLength="1" d="{d}" stroke="{SLATE}" '
                        f'stroke-width="{2.4 * (1.8 if small else 1):.1f}" style="--i:{i * 4};--y:{i / 2:.2f};--c:{SLATE}"/>'
                        for i, d in enumerate(CLASSIC_LINES))
        folds = faces + lines
    elif style == "cubes":
        # Cube lines: shaded faces (fade in) + crisp lavender edges (draw in), centre cubes first
        cubes = CUBES_SMALL if small else CUBES
        faces = "".join(f'<path class="db-face" d="{d}" fill="{f}" style="--i:{i}"/>'
                        for i, (fs, _, _) in enumerate(cubes) for d, f in fs)
        lines = "".join(f'<path class="db-fold" pathLength="1" d="{d}" stroke="{LAVENDER}" '
                        f'stroke-width="{(1.5 if k == 0 else 1.2) * (2.6 if small else 1):.1f}" '
                        f'style="--i:{i};--y:{max(0.0, (y - y_min) / (y_max - y_min)):.2f};--c:{LAVENDER}"/>'
                        for i, (_, ls, y) in enumerate(cubes) for k, d in enumerate(ls))
        folds = faces + lines
    elif not bright:
        fissure = (f'<path class="db-fold" pathLength="1" d="{FISSURES[style]}" stroke="{SLATE}" '
                   f'stroke-width="{2.6 * scale:.1f}" style="--i:0;--y:0;--c:{SLATE}"/>')
    star = "M0,-6 L1.3,-1.3 L6,0 L1.3,1.3 L0,6 L-1.3,1.3 L-6,0 L-1.3,-1.3 Z"
    return _no_blank_lines(f'''<svg class="dbrain{' db-draw' if draw else ''}" width="{size}" height="{size}" viewBox="0 0 200 200"
     role="img" aria-label="{title} logo" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="{u}-clip"><path d="{SILHOUETTE}"/></clipPath>
    <linearGradient id="{u}-pearl" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#FFFFFF"/><stop offset=".55" stop-color="#F3EEFF"/><stop offset="1" stop-color="#E6F4F8"/></linearGradient>
    <linearGradient id="{u}-bright" x1="0" y1="0" x2="0.6" y2="1">
      <stop offset="0" stop-color="#FFFFFF"/><stop offset=".3" stop-color="#C9BFFF"/>
      <stop offset=".62" stop-color="#8FD0FF"/><stop offset="1" stop-color="#7C6EE6"/></linearGradient>
    <radialGradient id="{u}-glow" cx=".38" cy=".3" r=".55">
      <stop offset="0" stop-color="#FFFFFF" stop-opacity=".95"/><stop offset="1" stop-color="#FFFFFF" stop-opacity="0"/></radialGradient>
    <linearGradient id="{u}-sweep" x1="0" y1="0" x2="1" y2="1">
      <stop offset=".35" stop-color="#FFFFFF" stop-opacity="0"/><stop offset=".5" stop-color="#FFFFFF" stop-opacity=".7"/>
      <stop offset=".65" stop-color="#FFFFFF" stop-opacity="0"/></linearGradient>
  </defs>
  <path class="db-fill" d="{SILHOUETTE}" fill="url(#{u}-{'bright' if bright else 'pearl'})"/>
  {f'<path d="{SILHOUETTE}" fill="url(#{u}-glow)"/>' if bright else ''}
  <g clip-path="url(#{u}-clip)" fill="none" stroke-linecap="round" stroke-linejoin="{'round' if style == 'smooth' else 'miter'}">
    {folds}
    {fissure}
  </g>
  <path class="db-outline" pathLength="1" d="{SILHOUETTE}" fill="none" stroke="{LAVENDER if bright else SLATE}" stroke-width="{(3.6 if bright else 4.2) * (2.2 if small else 1):.1f}"
        stroke-linejoin="round"/>
  <!-- gem sparkle: pearl-white highlight along the top-left crown edge -->
  <path d="M60,32.5 L21,70" stroke="{PEARL}" stroke-width="{1.6 * (2.2 if small else 1):.1f}" stroke-linecap="round" fill="none" opacity=".95"/>
  <g transform="translate(70,40)"><path class="db-spark" d="{star}" fill="{PEARL}" stroke="{LAVENDER}" stroke-width=".9"/></g>
  {f'<g transform="translate(150,58) scale(.7)"><path class="db-spark" d="{star}" fill="{PEARL}" stroke="{LAVENDER}" stroke-width=".9" style="animation-delay:1.1s"/></g>' if bright else ''}
</svg>''')


def _no_blank_lines(svg):
    """Remove empty lines (Streamlit markdown would otherwise show the SVG code as text)."""
    return "\n".join(line for line in svg.splitlines() if line.strip())


def export_logo(path):
    """Standalone logo.svg (static finished logo + its own CSS) for the favicon."""
    svg = diamond_brain_svg(200, draw=False)
    svg = svg.replace("<defs>", f"<style>{LOGO_CSS}</style><defs>", 1)
    Path(path).write_text(svg, encoding="utf-8")
    return path


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "assets" / "logo.svg"
    print("written", export_logo(out), "| style:", FOLD_STYLE)
