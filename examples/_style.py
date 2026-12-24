"""One look for every figure in the documentation, on a light and on a dark page.

    from _style import both, save

    for c in both():                 # c.blue, c.amber, c.teal, c.violet, c.ink, c.muted, ...
        fig, ax = plt.subplots()
        ...
        save(fig, out / f"name-{c.name}.png")

The four series colours keep one order (blue, amber, teal, violet) and were checked for
colour-blind readers on both backgrounds. Needs matplotlib and Pillow.
"""
import io
from pathlib import Path
from types import SimpleNamespace

LIGHT = dict(name="light", surface="#ffffff", ink="#1f2328", muted="#59636e", grid="#e4e8ec",
             edge="#d1d9e0", soft="#f6f8fa", blue="#2563EB", amber="#D97706", teal="#0D9488",
             violet="#8B5CF6")
DARK = dict(name="dark", surface="#0d1117", ink="#f0f6fc", muted="#9198a1", grid="#21262d",
            edge="#3d444d", soft="#151b23", blue="#3B82F6", amber="#D98A0B", teal="#12A594",
            violet="#9B7BF7")
AGE_TICKS = (0.1, 1., 10.)


def both(size=11):
    """Yield the colours of the light, then the dark page, with matplotlib set to match."""
    import matplotlib as mpl
    mpl.use("Agg")
    for colours in (LIGHT, DARK):
        c = SimpleNamespace(**colours)
        settings = {
            "figure.facecolor": c.surface, "axes.facecolor": c.surface,
            "savefig.facecolor": c.surface, "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Arial", "Helvetica Neue", "DejaVu Sans"],
            "font.size": size, "text.color": c.ink, "axes.labelcolor": c.muted,
            "axes.edgecolor": c.edge, "axes.titlecolor": c.ink, "axes.titlesize": size + 1,
            "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 9,
            "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8,
            "axes.axisbelow": True, "xtick.color": c.edge, "ytick.color": c.edge,
            "xtick.labelcolor": c.muted, "ytick.labelcolor": c.muted,
            "xtick.labelsize": size - 1, "ytick.labelsize": size - 1, "legend.frameon": False,
            "lines.linewidth": 2, "lines.solid_capstyle": "round", "axes.unicode_minus": True}
        with mpl.rc_context(settings):
            yield c


def age_axis(ax, low=.03, high=14., label=None):
    """A logarithmic axis in Gyr with plain numbers."""
    ax.set_xscale("log")
    ax.set_xlim(low, high)
    ax.set_xticks(AGE_TICKS, ["0.1", "1", "10"])
    ax.tick_params(axis="x", which="minor", length=2, width=.6)
    ax.xaxis.set_minor_formatter("")
    if label:
        ax.set_xlabel(label)


def save(fig, path, width_px=1676):
    """Write a PNG of an exact pixel width with a small palette; close the figure."""
    import matplotlib.pyplot as plt
    from PIL import Image
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=(width_px + .5) / fig.get_figwidth())
    plt.close(fig)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    image.quantize(160, dither=Image.Dither.NONE).save(path, optimize=True)
    print(path)
    return path
