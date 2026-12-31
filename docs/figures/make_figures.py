"""Draw the figures used in the README and the methods (SVG, English and Spanish, light and dark).

  python docs/figures/make_figures.py          # from the repository root; writes docs/figures/*.svg

The model scores are the walk-forward results reported in docs/methods.md (the data behind them is not part of
this repository). The price paths come from fvmm.sim.stress runs with a fixed seed.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fvmm.quoting import STYLES  # noqa: E402
from fvmm.sim.stress import run  # noqa: E402
from fvmm.sim.walk import WalkParams  # noqa: E402

OUT = Path(__file__).resolve().parent
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"

# GitHub page surfaces: light #ffffff, dark #0d1117. Series colors validated against both.
THEMES = {
    "light": dict(ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2", muted="#bdbdbd",
                  blue="#257de0", orange="#f47230", surface="#ffffff"),
    "dark": dict(ink="#e6edf3", ink2="#9198a1", grid="#262c36", axis="#3d444d", muted="#4d5561",
                 blue="#338ced", orange="#e76624", surface="#0d1117"),
}

S = {
    "en": dict(
        kpi=[("80%", "of next valuations:", "direction called right"),
             ("16%", "less absolute error", "than “no change”"),
             ("0.58", "correlation of forecast", "and outcome")],
        kpi_note="Players worth at least €10m · walk-forward test years 2024–2026",
        acc_title="Wikipedia attention adds to every test",
        acc_sub="Less absolute error than predicting “no change”, walk-forward by calendar year",
        acc_legend=("Value history only", "Plus Wikipedia attention"),
        acc_rows=[("Players ≥ €10m", "test years 2019–2026"), ("Players ≥ €10m", "test years 2024–2026"),
                  ("Players ≥ €50m", "test years 2019–2026"), ("Players ≥ €50m", "test years 2024–2026")],
        decay_title="The forecast fades four months after a valuation",
        decay_sub="Less error than “no change” by days since the last valuation (≥ €10m, with attention, 2019–2026)",
        decay_x=["< 30 days", "30–60 days", "60–120 days", "120–240 days"],
        path_title="Smooth toward a forecast, fast after a revaluation",
        path_sub="Simulated price paths (stress simulator, fixed seed), % from the starting reference",
        path_legend=("Price center", "Mark price"),
        path_a="A −7% forecast", path_b="A +20% revaluation at minute 0",
        ref0="reference", ref_fc="0.75 × forecast", ref_old="old reference", ref_new="new reference",
        hours="h", minutes="min",
        skew_title="Inventory moves every quote against the position",
        skew_sub="Quote-center shift for the Model style: 60 bps per soft limit (1 D), up to the hard limit (2.5 D)",
        skew_x="inventory, multiples of D (long →)", skew_y="shift (bps)",
        skew_wide=("adding side", "quoted wider"), skew_pull=("adding side", "pulled"),
        styles_title="Six styles: how much they trust the forecast, how fast they move",
        styles_sub="Reaction half-life of the price center against the weight on the forecast",
        styles_x="reaction half-life (minutes, log scale)", styles_y="trust",
        half_spread="half spread",
        style_names={"anchor": "Anchor", "model": "Model", "fast": "Fast", "trend": "Trend",
                     "contra": "Contrarian", "mood": "Mood"},
    ),
    "es": dict(
        kpi=[("80 %", "de las próximas tasaciones:", "dirección acertada"),
             ("16 %", "menos error absoluto", "que «sin cambio»"),
             ("0,58", "correlación entre", "pronóstico y resultado")],
        kpi_note="Jugadores de al menos 10 M€ · evaluación año a año, años de prueba 2024–2026",
        acc_title="La atención en Wikipedia mejora todas las pruebas",
        acc_sub="Menos error absoluto que predecir «sin cambio», evaluación año a año",
        acc_legend=("Solo historial de valores", "Más atención en Wikipedia"),
        acc_rows=[("Jugadores ≥ 10 M€", "años de prueba 2019–2026"), ("Jugadores ≥ 10 M€", "años de prueba 2024–2026"),
                  ("Jugadores ≥ 50 M€", "años de prueba 2019–2026"), ("Jugadores ≥ 50 M€", "años de prueba 2024–2026")],
        decay_title="El pronóstico se apaga cuatro meses después de una tasación",
        decay_sub="Menos error que «sin cambio» según los días desde la última tasación (≥ 10 M€, con atención, 2019–2026)",
        decay_x=["< 30 días", "30–60 días", "60–120 días", "120–240 días"],
        path_title="Suave hacia el pronóstico, rápido tras una revisión",
        path_sub="Trayectorias simuladas (simulador de estrés, semilla fija), % desde la referencia inicial",
        path_legend=("Precio central", "Precio de marca"),
        path_a="Un pronóstico de −7 %", path_b="Una revisión de +20 % en el minuto 0",
        ref0="referencia", ref_fc="0,75 × pronóstico", ref_old="referencia anterior", ref_new="nueva referencia",
        hours="h", minutes="min",
        skew_title="El inventario mueve todas las cotizaciones en contra de la posición",
        skew_sub="Desplazamiento del centro de cotización, estilo Model: 60 pb por límite blando (1 D), hasta el duro (2,5 D)",
        skew_x="inventario, múltiplos de D (largo →)", skew_y="desplazamiento (pb)",
        skew_wide=("lado que suma:", "más lejos"), skew_pull=("lado que suma:", "retirado"),
        styles_title="Seis estilos: cuánto confían en el pronóstico y a qué velocidad se mueven",
        styles_sub="Vida media de reacción del precio central frente al peso del pronóstico",
        styles_x="vida media de reacción (minutos, escala log)", styles_y="confianza",
        half_spread="medio diferencial",
        style_names={"anchor": "Anchor", "model": "Model", "fast": "Fast", "trend": "Trend",
                     "contra": "Contrarian", "mood": "Mood"},
    ),
}


def num(v: float, lang: str, digits: int = 1, unit: str = "%", sign: bool = False) -> str:
    s = f"{abs(v):.{digits}f}"
    if lang == "es":
        s = s.replace(".", ",")
    pre = "−" if v < 0 else ("+" if sign and v > 0 else "")
    if unit == "%":
        return pre + s + (" %" if lang == "es" else "%")
    return pre + s + unit


class Svg:
    def __init__(self, w: int, h: int, t: Dict[str, str], title: str, desc: str):
        self.w, self.h, self.t = w, h, t
        self.parts: List[str] = [f"<title>{escape(title)}</title>", f"<desc>{escape(desc)}</desc>"]

    def text(self, x: float, y: float, s: str, size: float = 13, color: str = "ink2", weight: int = 400,
             anchor: str = "start") -> None:
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
                          f'fill="{self.t[color]}" text-anchor="{anchor}">{escape(s)}</text>')

    def line(self, x1: float, y1: float, x2: float, y2: float, color: str = "grid", width: float = 1,
             dash: bool = False) -> None:
        d = ' stroke-dasharray="6 4"' if dash else ""
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                          f'stroke="{self.t[color]}" stroke-width="{width}"{d}/>')

    def poly(self, pts: Sequence[Tuple[float, float]], color: str, width: float = 2) -> None:
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.parts.append(f'<polyline points="{d}" fill="none" stroke="{self.t[color]}" stroke-width="{width}" '
                          f'stroke-linejoin="round" stroke-linecap="round"/>')

    def hbar(self, x0: float, x1: float, y: float, h: float, color: str, r: float = 4) -> None:
        """Horizontal bar from baseline x0 to data end x1, rounded only at the data end."""
        if abs(x1 - x0) < 0.5:
            return
        r = min(r, abs(x1 - x0), h / 2)
        if x1 >= x0:
            d = (f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} A{r},{r} 0 0 1 {x1:.1f},{y + r:.1f} V{y + h - r:.1f} "
                 f"A{r},{r} 0 0 1 {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z")
        else:
            d = (f"M{x0:.1f},{y:.1f} H{x1 + r:.1f} A{r},{r} 0 0 0 {x1:.1f},{y + r:.1f} V{y + h - r:.1f} "
                 f"A{r},{r} 0 0 0 {x1 + r:.1f},{y + h:.1f} H{x0:.1f} Z")
        self.parts.append(f'<path d="{d}" fill="{self.t[color]}"/>')

    def vbar(self, x: float, w: float, y0: float, y1: float, color: str, r: float = 4) -> None:
        """Column from baseline y0 up to data end y1 (y1 < y0), rounded only at the top."""
        r = min(r, abs(y0 - y1), w / 2)
        d = (f"M{x:.1f},{y0:.1f} V{y1 + r:.1f} A{r},{r} 0 0 1 {x + r:.1f},{y1:.1f} H{x + w - r:.1f} "
             f"A{r},{r} 0 0 1 {x + w:.1f},{y1 + r:.1f} V{y0:.1f} Z")
        self.parts.append(f'<path d="{d}" fill="{self.t[color]}"/>')

    def dot(self, x: float, y: float, color: str, r: float = 5) -> None:
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{self.t[color]}" '
                          f'stroke="{self.t["surface"]}" stroke-width="2"/>')

    def swatch(self, x: float, y: float, color: str, label: str, kind: str = "box") -> float:
        if kind == "line":
            self.line(x, y - 4, x + 18, y - 4, color, 2.5)
            self.text(x + 24, y, label, 13, "ink")
            return x + 24 + 7.2 * len(label) + 22
        self.parts.append(f'<rect x="{x:.1f}" y="{y - 10:.1f}" width="12" height="12" rx="3" fill="{self.t[color]}"/>')
        self.text(x + 18, y, label, 13, "ink")
        return x + 18 + 7.2 * len(label) + 22

    def save(self, path: Path) -> None:
        body = "\n".join(self.parts)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
               f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}" role="img">\n{body}\n</svg>\n')
        path.write_bytes(svg.encode("utf-8"))


def heading(g: Svg, title: str, sub: str) -> None:
    g.text(0, 22, title, 17, "ink", 600)
    g.text(0, 44, sub, 13, "ink2")


# ---------------------------------------------------------------------------------------------- figures

def kpis(lang: str, t: Dict[str, str]) -> Svg:
    s = S[lang]
    g = Svg(800, 150, t, s["kpi_note"], " · ".join(f"{v} {a} {b}" for v, a, b in s["kpi"]))
    for i, (value, l1, l2) in enumerate(s["kpi"]):
        x = 8 + i * 270
        if i:
            g.line(x - 20, 14, x - 20, 112, "grid")
        g.text(x, 58, value, 46, "ink", 600)
        g.text(x, 86, l1, 14, "ink2")
        g.text(x, 105, l2, 14, "ink2")
    g.text(8, 140, s["kpi_note"], 12, "ink2")
    return g


ACC = [(7.8, 11.3), (12.5, 16.3), (-0.2, 4.3), (4.2, 10.4)]


def accuracy(lang: str, t: Dict[str, str]) -> Svg:
    s = S[lang]
    rows = s["acc_rows"]
    x0, x1, vmin, vmax = 210, 730, -1.0, 20.0
    top, gh, bh = 104, 58, 14
    h = top + gh * len(ACC) + 34
    desc = "; ".join(f"{a} {b}: {num(v0, lang)} / {num(v1, lang)}" for (a, b), (v0, v1) in zip(rows, ACC))
    g = Svg(800, h, t, s["acc_title"], desc)
    heading(g, s["acc_title"], s["acc_sub"])
    nx = g.swatch(0, 76, "muted", s["acc_legend"][0])
    g.swatch(nx, 76, "blue", s["acc_legend"][1])

    def X(v: float) -> float:
        return x0 + (v - vmin) / (vmax - vmin) * (x1 - x0)

    bottom = top + gh * len(ACC) - 10
    for v in (5, 10, 15, 20):
        g.line(X(v), top - 6, X(v), bottom, "grid")
        g.text(X(v), bottom + 20, num(v, lang, 0), 12, "ink2", anchor="middle")
    g.line(X(0), top - 6, X(0), bottom, "axis")
    g.text(X(0), bottom + 20, num(0, lang, 0), 12, "ink2", anchor="middle")
    for i, ((l1, l2), (v0, v1)) in enumerate(zip(rows, ACC)):
        y = top + i * gh
        g.text(0, y + 13, l1, 14, "ink", 600)
        g.text(0, y + 31, l2, 12.5, "ink2")
        for j, (v, color) in enumerate(((v0, "muted"), (v1, "blue"))):
            yy = y + j * (bh + 2)
            g.hbar(X(0), X(v), yy, bh, color)
            lx = (max(X(v), X(0)) + 6)
            g.text(lx, yy + 11.5, num(v, lang), 12.5, "ink" if j else "ink2", 600 if j else 400)
    return g


DECAY = [10.1, 14.2, 12.7, 1.6]


def decay(lang: str, t: Dict[str, str]) -> Svg:
    s = S[lang]
    w, x0, x1, top, base, vmax = 800, 48, 790, 84, 260, 16.0
    g = Svg(w, 300, t, s["decay_title"], "; ".join(f"{a}: {num(v, lang)}" for a, v in zip(s["decay_x"], DECAY)))
    heading(g, s["decay_title"], s["decay_sub"])

    def Y(v: float) -> float:
        return base - v / vmax * (base - top)

    for v in (5, 10, 15):
        g.line(x0, Y(v), x1, Y(v), "grid")
        g.text(x0 - 8, Y(v) + 4, num(v, lang, 0), 12, "ink2", anchor="end")
    g.line(x0, base, x1, base, "axis")
    g.text(x0 - 8, base + 4, num(0, lang, 0), 12, "ink2", anchor="end")
    band = (x1 - x0) / len(DECAY)
    for i, (lab, v) in enumerate(zip(s["decay_x"], DECAY)):
        cx = x0 + band * (i + 0.5)
        g.vbar(cx - 12, 24, base, Y(v), "blue")
        g.text(cx, Y(v) - 8, num(v, lang), 13, "ink", 600, "middle")
        g.text(cx, base + 22, lab, 13, "ink2", anchor="middle")
    return g


def sim_paths() -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """(hours, center %, mark %) for a -7% forecast and (minutes after update, center %, mark %) for a +20%
    revaluation."""
    ref = 180000.0
    a: List[Tuple[float, float, float]] = []

    def obs_a(now, center, qc, mark, mine):
        if not a or now - a[-1][0] * 3600 >= 300:
            a.append((now / 3600, (center / ref - 1) * 100, (mark / ref - 1) * 100))
    run(24, 100000, ref, ref, 1, WalkParams(), 2.0, 2.0, center_kind="fair", view=-0.07, quiet=True, observe=obs_a)

    b: List[Tuple[float, float, float]] = []

    def obs_b(now, center, qc, mark, mine):
        m = now / 60 - 60
        if m >= -10 and (not b or m - b[-1][0] >= 1):
            b.append((m, (center / ref - 1) * 100, (mark / ref - 1) * 100))
    run(2.6, 100000, ref, ref, 1, WalkParams(), 2.0, 2.0, major_at=1.0, major_to=ref * 1.2, center_kind="fair",
        view=0.0, quiet=True, observe=obs_b)
    return a, b


def paths(lang: str, t: Dict[str, str], a, b) -> Svg:
    s = S[lang]
    g = Svg(800, 340, t, s["path_title"], s["path_sub"])
    heading(g, s["path_title"], s["path_sub"])
    nx = g.swatch(0, 76, "blue", s["path_legend"][0], "line")
    g.swatch(nx, 76, "orange", s["path_legend"][1], "line")
    top, base = 128, 296

    def panel(px0, px1, xs, ys, data, title, xunit, refs, xticks, yticks):
        (xa, xb), (ya, yb) = xs, ys
        X = lambda v: px0 + (v - xa) / (xb - xa) * (px1 - px0)  # noqa: E731
        Y = lambda v: base - (v - ya) / (yb - ya) * (base - top)  # noqa: E731
        g.text(px0, top - 16, title, 14, "ink", 600)
        for v in yticks:
            g.line(px0, Y(v), px1, Y(v), "grid")
            g.text(px0 - 8, Y(v) + 4, num(v, lang, 0, sign=True), 12, "ink2", anchor="end")
        g.line(px0, base, px1, base, "axis")
        for v in xticks:
            g.text(X(v), base + 18, f"{v:g} {xunit}", 12, "ink2", anchor="middle")
        for v, label, where in refs:
            g.line(px0, Y(v), px1, Y(v), "ink2", 1.5, dash=True)
            digits = 0 if float(v).is_integer() else 1 if float(v * 10).is_integer() else 2
            txt = f"{label} {num(v, lang, digits, sign=True)}"
            if where == "right":
                g.text(px1 - 2, Y(v) - 6, txt, 12, "ink2", anchor="end")
            elif where == "key-bottom":
                g.line(px0 + 6, Y(ya) - 14, px0 + 26, Y(ya) - 14, "ink2", 1.5, dash=True)
                g.text(px0 + 32, Y(ya) - 10, txt, 12, "ink2")
            elif where == "right-below":
                g.text(px1 - 2, Y(v) + 16, txt, 12, "ink2", anchor="end")
            else:
                g.text(px0 + 4, Y(v) - 6, txt, 12, "ink2")
        g.poly([(X(x), Y(m)) for x, _, m in data], "orange")
        g.poly([(X(x), Y(c)) for x, c, _ in data], "blue")

    panel(52, 372, (0, 24), (-8, 1), a, s["path_a"], s["hours"],
          [(0, s["ref0"], "right"), (-5.25, s["ref_fc"], "key-bottom")], (0, 6, 12, 18, 24), (-8, -6, -4, -2, 0))
    panel(462, 768, (-10, 90), (-2, 22), b, s["path_b"], s["minutes"],
          [(0, s["ref_old"], "right"), (20, s["ref_new"], "left")], (0, 30, 60, 90), (0, 5, 10, 15, 20))
    return g


def skew(lang: str, t: Dict[str, str]) -> Svg:
    s = S[lang]
    st = STYLES["model"]
    soft, hard, k = st.inv_soft_mult, st.inv_hard_mult, st.skew_bps
    x0, x1, top, base = 70, 740, 92, 272
    g = Svg(800, 330, t, s["skew_title"], s["skew_sub"])
    heading(g, s["skew_title"], s["skew_sub"])
    X = lambda v: x0 + (v + 3) / 6 * (x1 - x0)  # noqa: E731
    Y = lambda v: base - (v + 180) / 360 * (base - top)  # noqa: E731
    for v in (-150, -75, 75, 150):
        g.line(x0, Y(v), x1, Y(v), "grid")
    for v in (-150, -75, 0, 75, 150):
        g.text(x0 - 8, Y(v) + 4, num(v, lang, 0, "", sign=True), 12, "ink2", anchor="end")
    g.line(x0, Y(0), x1, Y(0), "axis")
    g.line(X(0), top, X(0), base, "axis")
    for v in (-3, -2, -1, 0, 1, 2, 3):
        g.text(X(v), base + 18, num(v, lang, 0, " D" if v else "", sign=True) if v else "0", 12, "ink2", anchor="middle")
    g.text(x1, base + 38, s["skew_x"], 12.5, "ink2", anchor="end")
    g.text(0, top - 12, s["skew_y"], 12.5, "ink2")
    for v in (0.7 * hard, hard):
        for sgn in (-1, 1):
            g.line(X(sgn * v), top, X(sgn * v), base, "ink2", 1.5, dash=True)
    for v, (l1, l2), anchor, dx in ((0.7 * hard, s["skew_wide"], "end", -6), (hard, s["skew_pull"], "start", 6)):
        g.text(X(v) + dx, top + 12, l1, 12, "ink2", anchor=anchor)
        g.text(X(v) + dx, top + 27, l2, 12, "ink2", anchor=anchor)
    pts = []
    for i in range(0, 241):
        q = -3 + i * 6 / 240
        pts.append((X(q), Y(-k * max(-hard / soft, min(hard / soft, q / soft)))))
    g.poly(pts, "blue", 2.5)
    return g


def styles(lang: str, t: Dict[str, str]) -> Svg:
    s = S[lang]
    x0, x1, top, base = 70, 770, 84, 300
    g = Svg(800, 350, t, s["styles_title"], "; ".join(
        f"{s['style_names'][k]}: trust {st.trust}, {st.react_min:g} min, {st.half_spread_bps:g} bps" for k, st in STYLES.items()))
    heading(g, s["styles_title"], s["styles_sub"])
    la, lb = math.log(6), math.log(400)
    X = lambda v: x0 + (math.log(v) - la) / (lb - la) * (x1 - x0)  # noqa: E731
    Y = lambda v: base - (v - 0.2) / 0.8 * (base - top)  # noqa: E731
    for v in (0.25, 0.5, 0.75, 1.0):
        g.line(x0, Y(v), x1, Y(v), "grid")
        g.text(x0 - 8, Y(v) + 4, num(v, lang, 2, ""), 12, "ink2", anchor="end")
    g.line(x0, base, x1, base, "axis")
    for v in (10, 30, 60, 120, 240):
        g.line(X(v), top, X(v), base, "grid")
        g.text(X(v), base + 18, f"{v}", 12, "ink2", anchor="middle")
    g.text(x1, base + 38, s["styles_x"], 12.5, "ink2", anchor="end")
    g.text(0, top - 12, s["styles_y"], 12.5, "ink2")
    place = {"anchor": "left", "fast": "right", "trend": "below", "mood": "right", "model": "right", "contra": "right"}
    for k, st in STYLES.items():
        x, y = X(st.react_min), Y(st.trust)
        g.dot(x, y, "blue")
        name = s["style_names"][k]
        sub = f"{s['half_spread']} {st.half_spread_bps:g} {'bps' if lang == 'en' else 'pb'}"
        where = place[k]
        if where == "left":
            g.text(x - 12, y - 2, name, 14, "ink", 600, "end")
            g.text(x - 12, y + 15, sub, 12, "ink2", anchor="end")
        elif where == "below":
            g.text(x, y + 22, name, 14, "ink", 600, "middle")
            g.text(x, y + 38, sub, 12, "ink2", anchor="middle")
        else:
            g.text(x + 12, y - 2, name, 14, "ink", 600)
            g.text(x + 12, y + 15, sub, 12, "ink2")
    return g


def main() -> None:
    a, b = sim_paths()
    made = 0
    for lang in ("en", "es"):
        for mode, t in THEMES.items():
            figs = {"kpis": kpis(lang, t), "accuracy": accuracy(lang, t), "decay": decay(lang, t),
                    "paths": paths(lang, t, a, b), "skew": skew(lang, t),
                    "styles": styles(lang, t)}
            for name, fig in figs.items():
                fig.save(OUT / f"{name}-{lang}-{mode}.svg")
                made += 1
    print(f"wrote {made} figures to {OUT}")


if __name__ == "__main__":
    main()
