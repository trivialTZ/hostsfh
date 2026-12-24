"""Draw assets/workflow-light.svg and assets/workflow-dark.svg: two ways in, one way out.

    python assets/make_workflow.py [--out DIR]
"""
import argparse
from pathlib import Path
import sys
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from _style import DARK, LIGHT  # noqa: E402

W, H = 1676, 560
SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace"


def box(x, y, w, h, kind, lines):
    """A rounded box; ``lines`` is a list of (class, text), the first is the heading."""
    out = [f'<rect class="box {kind}" x="{x}" y="{y}" width="{w}" height="{h}" rx="16"/>']
    top = y + 48
    for k, (style, text) in enumerate(lines):
        out.append(f'<text class="{style}" x="{x + 26}" y="{top}">{escape(text)}</text>')
        top += 38 if k == 0 else 33
    return "".join(out)


def arrow(points):
    """A line through the points with a head at the last one, which is reached horizontally."""
    (x, y) = points[-1]
    path = "M" + "L".join(f"{a} {b}" for a, b in points[:-1]) + f"L{x - 5} {y}"
    return (f'<path class="arrow" d="{path}"/>'
            f'<path class="arrow" d="M{x - 17} {y - 9}L{x - 4} {y}L{x - 17} {y + 9}"/>')


def drawing(c):
    parts = [
        # Way in 1: photometry.
        box(4, 40, 306, 150, "plain", [("head", "Photometry"), ("note", "of the whole galaxy,"),
                                       ("note", "or inside and outside")]),
        box(384, 40, 390, 150, "fit", [("head", "Fit the history"),
                                       ("code", "hostsfh prepare"), ("code", "hostsfh fit · export")]),
        # Way in 2: another code.
        box(4, 360, 306, 150, "plain", [("head", "Another code"), ("note", "BAGPIPES, Prospector,"),
                                        ("note", "or a table")]),
        box(384, 360, 390, 150, "fit", [("head", "Read the history"),
                                        ("code", "hostsfh.importers"), ("note", "units and mass checked")]),
        # The middle and the way out.
        box(868, 182, 330, 186, "core", [("head", "Star formation"),
                                         ("note", "every posterior draw,"), ("note", "every zone"),
                                         ("code", "SFHPosterior")]),
        box(868, 430, 330, 112, "law", [("head", "× supernova law"), ("note", "published or your own")]),
        box(1298, 166, 374, 218, "out", [("head", "Delay times"), ("note", "median and 16–84%"),
                                         ("note", "share below 0.5 Gyr"), ("note", "supernovae per year"),
                                         ("note", "share of each zone")]),
        arrow([(310, 115), (384, 115)]), arrow([(310, 435), (384, 435)]),
        arrow([(774, 115), (821, 115), (821, 246), (868, 246)]),
        arrow([(774, 435), (821, 435), (821, 306), (868, 306)]),
        arrow([(1198, 275), (1298, 275)]),
        '<path class="arrow" d="M1198 486H1248V275"/>',
    ]
    style = f"""
    .box{{fill:{c['soft']};stroke:{c['edge']};stroke-width:2}}
    .fit{{stroke:{c['blue']}}} .core{{stroke:{c['blue']};stroke-width:4}} .law{{stroke:{c['violet']}}}
    .out{{stroke:{c['amber']};stroke-width:4}}
    text{{font-family:{SANS};fill:{c['muted']};font-size:24px}}
    .head{{font-size:30px;font-weight:700;fill:{c['ink']}}}
    .code{{font-family:{MONO};font-size:22px;fill:{c['ink']}}}
    .arrow{{fill:none;stroke:{c['muted']};stroke-width:3;stroke-linecap:round;stroke-linejoin:round}}"""
    label = ("Two ways in: photometry is fitted by hostsfh, or a history from another code is read. "
             "The history times a supernova law gives the delay times.")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W // 2}" '
            f'height="{H // 2}" role="img" aria-label="{label}"><style>{style}</style>'
            + "\n".join(parts) + "</svg>\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    out = parser.parse_args().out
    for colours in (LIGHT, DARK):
        (out / f"workflow-{colours['name']}.svg").write_text(drawing(colours))
