import os


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.25, "legend.fontsize": 8.5,
    })
    return plt


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
