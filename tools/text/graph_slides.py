"""Презентация «граф на связях» по буквам слова (автор 2026-12-06: «классная презентация, сохрани её — будем использовать»;
образец — data/text/graph/presentation/прекрасный/index.html; задача — data/text/graph/experiment-windows.md, План V4).

Сверху вниз: детекторы текущей буквы (полоски: левые, центральные, правые; в группе — ширины 1, 3, 5; на полоске —
буквы окна) → слово, чёрный кружок на текущей букве — узел графа, он ходит по буквам → три узла кода (в кружке — буквы,
которые туда вошли, и число входов) → уровень 0: у каждой буквы по узлу на слой. Стрелки — цветом слоя, из которого
пришли. Цвета слоёв: красный — узкий, фиолетовый — широкий, между — радуга. Пишет slide-NN-буква.png и index.html.

    python tools/text/graph_slides.py папка [слово]      (по умолчанию слово «прекрасный»; листать — папка/index.html, ← →)
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

out_dir = sys.argv[1]
word = sys.argv[2] if len(sys.argv) > 2 else "прекрасный"
os.makedirs(out_dir, exist_ok=True)
INK, MUTED = "#1f2328", "#6e7781"
LAYER = {1: "#d73027", 3: "#8fb31d", 5: "#7b3294"}
RADII = [0, 1, 2]
WIDTHS = [2 * r + 1 for r in RADII]
SIDES = [("L", "левые"), ("M", "центральные"), ("R", "правые")]
CODE_NAME = {"L": "левый\nкод", "M": "центральный\nкод", "R": "правый\nкод"}
HEIGHT = 13.5
LOW_Y, CODE_Y, WORD_Y = 1.75, 5.45, 8.6
LOW_R, MID_R, STEP, GAP = 0.25, 0.8, 0.78, 1.72
# строка детекторов: у каждой буквы слова свой детектор; не сработавшие на этом шаге — такие же полоски, только прозрачные и
# на заднем плане, — за счёт прозрачности видно наложение (автор); детектор текущей буквы — яркий, поверх
BAR, ROW, GROUP, FAINT = 0.24, 0.34, 0.26, 0.13
DENSE_STEP = 2.5  # шаг размера буквы в узле кода на один слой плотности (пт)


def span(r, s, i):
    w = 2 * r + 1
    a, b = {"L": (i - w, i), "M": (i - r, i + r), "R": (i, i + w)}[s]
    return max(a, 0), min(b, len(word) - 1)


def window(r, s, i):
    a, b = span(r, s, i)
    return word[a:b + 1]


letters = list(dict.fromkeys(word))
low = {(ch, width): (8.0 + (k - (len(letters) - 1) / 2) * GAP + (n - (len(WIDTHS) - 1) / 2) * 0.53, LOW_Y)
       for k, ch in enumerate(letters) for n, width in enumerate(WIDTHS)}
code = {"L": (4.0, CODE_Y), "M": (8.0, CODE_Y), "R": (12.0, CODE_Y)}
xs = lambda k: 8.0 + (k - (len(word) - 1) / 2) * STEP


def arrow(ax, a, b, color, lw, shrink_a, shrink_b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=shrink_a, shrinkB=shrink_b, mutation_scale=15), zorder=2)


names = []
for i, centre in enumerate(word):
    fig = plt.figure(figsize=(16, HEIGHT), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 16); ax.set_ylim(0, HEIGHT); ax.set_aspect("equal")
    ax.text(8.0, HEIGHT - 0.35, f"Кодирование: буква «{centre}» ({i + 1}-я) в «{word}» — детекторы → уровень 0 → узлы кода → узел графа",
            ha="center", va="top", fontsize=17, color=INK)

    # ---- детекторы над словом
    y = WORD_Y + 0.62
    n = len(word)
    for s, name in reversed(SIDES):  # снизу вверх: правые, центральные, левые
        group_bottom = y
        for r in RADII:
            width = 2 * r + 1
            for k in range(n):  # не сработавшие детекторы остальных букв — та же полоска, прозрачная, на заднем плане
                if k == i:
                    continue
                a, b = span(r, s, k)
                ax.add_patch(FancyBboxPatch((xs(a) - 0.3, y - BAR / 2), xs(b) - xs(a) + 0.6, BAR, boxstyle="round,pad=0,rounding_size=0.08",
                                            fc=LAYER[width], ec="none", alpha=FAINT, zorder=2))
            a, b = span(r, s, i)
            ax.add_patch(FancyBboxPatch((xs(a) - 0.3, y - BAR / 2), xs(b) - xs(a) + 0.6, BAR, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=LAYER[width], ec="white", lw=1.2, zorder=4))
            ax.text((xs(a) + xs(b)) / 2, y, window(r, s, i), ha="center", va="center", fontsize=10.5, color="white", weight="bold", zorder=5)
            ax.text(3.75, y, f"ширина {width}", ha="right", va="center", fontsize=9.5, color=LAYER[width], weight="bold")
            y += ROW
        ax.text(0.3, (group_bottom + y - ROW) / 2, f"{name}\nдетекторы", ha="left", va="center", fontsize=11, color=INK, weight="bold", linespacing=1.1)
        y += GROUP

    # ---- слово; чёрный кружок — узел графа
    for k, ch in enumerate(word):
        if k == i:
            ax.add_patch(Circle((xs(k), WORD_Y), 0.34, fc=INK, ec=INK, zorder=3))
        ax.text(xs(k), WORD_Y, ch, ha="center", va="center", fontsize=26, color="white" if k == i else INK, weight="bold", zorder=4)
    ax.text(0.3, WORD_Y, "слово", ha="left", va="center", fontsize=11, color=INK, weight="bold")
    ax.text(xs(len(word) - 1) + 0.55, WORD_Y, "● — узел графа:\n    ходит по буквам", ha="left", va="center", fontsize=10.5, color=INK, linespacing=1.15)

    # ---- узлы кода
    for s, _ in SIDES:
        inputs = sorted({(ch, 2 * r + 1) for r in RADII for ch in window(r, s, i)})
        got = "".join(dict.fromkeys(ch for r in reversed(RADII) for ch in window(r, s, i)))
        ax.add_patch(Circle(code[s], MID_R, fc="white", ec=INK, lw=2.5, zorder=3))
        # плотность буквы — размером (автор): сколько слоёв дала буква этому узлу; от прежнего размера — малым шагом в обе стороны
        base = 17 if len(got) <= 5 else 15
        middle = (len(RADII) + 1) / 2  # средняя плотность — прежний размер
        sizes = [base + DENSE_STEP * (sum(1 for width in WIDTHS if (ch, width) in inputs) - middle) for ch in got]
        widths = [fs * 0.7 / 72 + 0.012 for fs in sizes]  # ширина буквы в единицах рисунка (дюймах)
        x = code[s][0] - sum(widths) / 2
        for ch, fs, w in zip(got, sizes, widths):
            ax.text(x + w / 2, code[s][1] + 0.02, ch, ha="center", va="baseline", fontsize=fs, color=INK, weight="bold", zorder=4)
            x += w
        ax.text(code[s][0], code[s][1] - 0.38, f"входов {len(inputs)}", ha="center", va="center", fontsize=9.5, color=MUTED, zorder=4)
        ax.text(code[s][0] - MID_R - 0.15, code[s][1] + 0.35, CODE_NAME[s], ha="right", va="center", fontsize=11, color=INK, weight="bold", linespacing=1.1)
        for p in inputs:
            arrow(ax, low[p], code[s], LAYER[p[1]], 1.5, 19, 59)
        arrow(ax, code[s], (xs(i), WORD_Y), INK, 2.5, 59, 26)

    # ---- уровень 0
    for (ch, width), xy in low.items():
        ax.add_patch(Circle(xy, LOW_R, fc=LAYER[width], ec=LAYER[width], zorder=3))
        ax.text(*xy, ch, ha="center", va="center", fontsize=14, color="white", weight="bold", zorder=4)
    ax.text(0.3, LOW_Y - 0.55, "уровень 0: у каждой буквы по узлу на слой (ширины 1, 3, 5) — общие для всего текста", ha="left", va="center", fontsize=11,
            color=INK, weight="bold")

    # ---- легенда и пояснение
    lx, ly = 12.6, WORD_Y + 1.85
    for n, width in enumerate(reversed(WIDTHS)):
        yy = ly + 0.55 + n * 0.42
        ax.add_patch(Circle((lx, yy), 0.13, fc=LAYER[width], ec=LAYER[width]))
        ax.text(lx + 0.3, yy, f"ширина {width}" + (" — узкий слой" if width == 1 else " — широкий слой" if width == WIDTHS[-1] else ""),
                ha="left", va="center", fontsize=10.5, color=INK)
    ax.text(lx - 0.15, ly + 0.55 + len(WIDTHS) * 0.42, "цвет слоя:", ha="left", va="center", fontsize=10.5, color=INK, weight="bold")
    ax.text(0.3, 0.42, "Детектор зажигает узлы уровня 0 букв своего окна (на своём слое); те связываются с узлом кода своей стороны — биты не копируются,\n"
            "создаются связи (стрелка — цветом слоя, откуда пришла). Три узла кода ведут в узел графа — чёрный кружок на букве.",
            ha="left", va="center", fontsize=10.5, color=MUTED, linespacing=1.3)
    ax.text(12.45, WORD_Y + 0.45, "прозрачные — детекторы остальных\nбукв (не сработали), на заднем\nплане; где они наложились —\n"
            "полоска темнее", ha="left", va="bottom", fontsize=10, color=MUTED, linespacing=1.25)
    name = f"slide-{i + 1:02d}-{centre}.png"
    fig.savefig(os.path.join(out_dir, name), facecolor="white")
    plt.close(fig)
    names.append(name)

html = """<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>WORD</title>
<style>html,body{margin:0;height:100%;background:#fff}img{display:block;width:100vw;height:100vh;object-fit:contain}</style></head>
<body><img id="s" src="FIRST" alt="">
<script>
const slides = LIST; let n = 0; const img = document.getElementById('s');
const go = (d) => { n = Math.min(slides.length - 1, Math.max(0, n + d)); img.src = slides[n]; };
addEventListener('keydown', (e) => { if (['ArrowRight', ' ', 'PageDown'].includes(e.key)) go(1); if (['ArrowLeft', 'PageUp'].includes(e.key)) go(-1); });
img.addEventListener('click', () => go(1));
</script></body></html>
""".replace("WORD", word).replace("FIRST", names[0]).replace("LIST", "[" + ", ".join(f"'{n}'" for n in names) + "]")
with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8", newline="\n") as f:
    f.write(html)
print("\n".join(names))
