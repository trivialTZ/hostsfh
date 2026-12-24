"""Draw assets/logo-light.svg, assets/logo-dark.svg and assets/icon.svg.

    python assets/make_logo.py [--out DIR]

An hourglass: stars form in the galaxy above, and fall as supernovae below after a delay.
"""
import argparse
import math
from pathlib import Path

SANS = "ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
THEMES = {
    "light": dict(rim="#334155", host="#2563EB", sfh="#0F172A", tag="#475569", bar=("#2563EB", "#D97706")),
    "dark": dict(rim="#475569", host="#60A5FA", sfh="#F1F5F9", tag="#94A3B8", bar=("#60A5FA", "#FBBF24")),
}


def star(x, y, long, short, n=4, turn=0.0):
    """Path of a star with n long points."""
    pts = []
    for k in range(2 * n):
        r, a = (long if k % 2 == 0 else short), turn + math.pi * k / n - math.pi / 2
        pts.append(f"{x + r * math.cos(a):.1f} {y + r * math.sin(a):.1f}")
    return "M" + "L".join(pts) + "Z"


def emblem(theme):
    c = THEMES[theme]
    glass = ("M78 50H178C178 92 160 110 137 124C134 126 134 130 137 132C160 146 178 164 178 206H78"
             "C78 164 96 146 119 132C122 130 122 126 119 124C96 110 78 92 78 50Z")
    grains = "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{f}"/>' for x, y, r, f in (
        (124, 106, 1.9, "#BFDBFE"), (131, 111, 1.7, "#93C5FD"), (127.5, 117, 1.8, "#DBEAFE"), (128, 125, 1.7, "#F8FAFC"),
        (128, 133, 1.7, "#FEF3C7"), (128, 141, 1.7, "#FDE68A")))
    return f"""<defs>
    <radialGradient id="bg" cx="50%" cy="44%" r="58%"><stop offset="0%" stop-color="#1E293B"/><stop offset="65%" stop-color="#0F172A"/><stop offset="100%" stop-color="#070B14"/></radialGradient>
    <radialGradient id="halo"><stop offset="0%" stop-color="#FEF9C3" stop-opacity="0.95"/><stop offset="30%" stop-color="#F59E0B" stop-opacity="0.5"/><stop offset="70%" stop-color="#D97706" stop-opacity="0.1"/><stop offset="100%" stop-color="#D97706" stop-opacity="0"/></radialGradient>
    <linearGradient id="flame" x1="50%" y1="0%" x2="50%" y2="100%"><stop offset="0%" stop-color="#FFFBEB"/><stop offset="48%" stop-color="#FDE047"/><stop offset="100%" stop-color="#F59E0B"/></linearGradient>
    <linearGradient id="glass" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="#93C5FD"/><stop offset="50%" stop-color="#E2E8F0"/><stop offset="100%" stop-color="#FBBF24"/></linearGradient>
    <linearGradient id="arm" x1="0%" y1="0%" x2="100%" y2="100%"><stop offset="0%" stop-color="#93C5FD"/><stop offset="100%" stop-color="#818CF8"/></linearGradient>
    <clipPath id="in"><path d="{glass}"/></clipPath>
  </defs>
  <rect x="8" y="8" width="240" height="240" rx="52" fill="url(#bg)"/>
  <rect x="9.5" y="9.5" width="237" height="237" rx="50.5" fill="none" stroke="{c['rim']}" stroke-width="1.5" stroke-opacity="0.78"/>
  <g fill="#CBD5E1" opacity="0.6"><circle cx="46" cy="70" r="1.5"/><circle cx="212" cy="62" r="1.7"/><circle cx="206" cy="182" r="1.4"/><circle cx="50" cy="176" r="1.3"/><circle cx="56" cy="120" r="1.1"/><circle cx="202" cy="124" r="1.1"/></g>
  <path d="{glass}" fill="#60A5FA" fill-opacity="0.07"/>
  <g clip-path="url(#in)">
    <circle cx="128" cy="177" r="50" fill="url(#halo)"/>
  </g>
  <g transform="translate(128 78) rotate(-16)">
    <ellipse rx="36" ry="13" fill="#3B82F6" fill-opacity="0.16" stroke="url(#arm)" stroke-width="2.6"/>
    <ellipse rx="23" ry="8" fill="#60A5FA" fill-opacity="0.2" stroke="#93C5FD" stroke-width="1.7" stroke-opacity="0.8"/>
    <ellipse rx="10" ry="4.2" fill="#EFF6FF" fill-opacity="0.95"/>
  </g>
  {grains}
  <path d="{star(128, 176, 21, 5.8, turn=math.pi / 4)}" fill="#FEF08A" opacity="0.6"/>
  <path d="{star(128, 176, 28, 5.8)}" fill="url(#flame)"/>
  <circle cx="128" cy="176" r="4.8" fill="#FFFFFF"/>
  <path d="{glass}" fill="none" stroke="url(#glass)" stroke-width="4" stroke-linejoin="round"/>
  <path d="M68 48H188M68 208H188" stroke="#E2E8F0" stroke-width="7" stroke-linecap="round"/>"""


def logo(theme):
    c = THEMES[theme]
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 192" width="640" height="192" role="img" aria-label="hostsfh: how long did the supernova wait?">
  <g transform="translate(14 11) scale(0.665)">{emblem(theme)}</g>
  <defs><linearGradient id="bar"><stop offset="0%" stop-color="{c['bar'][0]}"/><stop offset="100%" stop-color="{c['bar'][1]}"/></linearGradient></defs>
  <text x="208" y="104" font-family="{SANS}" font-size="68" font-weight="700" letter-spacing="-2.2"><tspan fill="{c['host']}">host</tspan><tspan fill="{c['sfh']}">sfh</tspan></text>
  <rect x="210" y="120" width="142" height="3" rx="1.5" fill="url(#bar)"/>
  <text x="210" y="152" font-family="{SANS}" font-size="18.5" fill="{c['tag']}" letter-spacing="0.1">Galaxy histories, and how long supernovae waited</text>
</svg>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for name in THEMES:
        (out / f"logo-{name}.svg").write_text(logo(name))
    (out / "icon.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" width="256" height="256">{emblem("light")}</svg>\n')
