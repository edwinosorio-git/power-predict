"""Estilo común de las gráficas (paleta validada, marcas finas, ejes discretos)."""
import matplotlib.pyplot as plt

AZUL, NARANJA, AQUA = "#257de0", "#f47230", "#00b894"
TEXTO, TEXTO_2, REJILLA = "#191919", "#666666", "#e6e6e6"


def estilo():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10.5, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 24, "axes.edgecolor": REJILLA, "axes.labelcolor": TEXTO_2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": REJILLA, "grid.linewidth": 0.8,
        "xtick.color": TEXTO_2, "ytick.color": TEXTO_2, "text.color": TEXTO,
        "legend.frameon": False,
    })


def nota(ax, texto):
    """Subtítulo gris bajo el título."""
    ax.text(0, 1.02, texto, transform=ax.transAxes, color=TEXTO_2, fontsize=9.5, va="bottom")
