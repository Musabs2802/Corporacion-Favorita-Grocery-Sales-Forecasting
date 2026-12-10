"""One consistent chart style for the whole project.

Usage in a notebook:
    from src.plot_style import set_style, BLUE, ORANGE
    set_style()
"""
import matplotlib.pyplot as plt

BLUE = "#257de0"      # main color (one series)
ORANGE = "#f47230"    # second color (comparisons / highlights)
GREY = "#9c9c9c"      # reference lines, de-emphasized marks
TEXT = "#191919"
TEXT_LIGHT = "#666666"


def set_style():
    plt.rcParams.update({
        "figure.figsize": (11, 4),
        "figure.dpi": 110,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cccccc",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#ececec",
        "grid.linewidth": 0.8,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": TEXT_LIGHT,
        "xtick.color": TEXT_LIGHT,
        "ytick.color": TEXT_LIGHT,
        "text.color": TEXT,
        "lines.linewidth": 1.6,
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE]),
    })
