"""Draws the design diagram of the system (docs/figures/architecture.png) for the README.

    python docs/make_diagram.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures" / "architecture.png"
INK, MUTED, LINE = "#191919", "#666666", "#bdbdbd"
START, REPORT = "#257de0", "#ec4647"
TASK_FILL, MAIN_FILL, WS_FILL = "#eef6ee", "#e8f0fb", "#f5f5f5"

AGENTS = [("1", "Data\nTransformation", "load_and_transform\npreview_table"),
          ("2", "Data\nFiltering", "filter_records"),
          ("3", "Feature\nExtraction", "build_baskets"),
          ("4", "Outlier\nDetection", "detect_outliers\napply_outlier_decision"),
          ("5", "Algorithm\nExecution", "run_algorithms\nApriori·Eclat·FP-Growth"),
          ("6", "Evaluation", "evaluate_results")]
FILES = ["online_retail\n.xlsx", "01_transformed\n.parquet", "02_train / 02_test\n.parquet", "03_baskets\n.json",
         "04_baskets_clean\n.json", "05_mining/\nitemsets, rules", "06_evaluation\n.json"]


def box(ax, x, y, w, h, fill, edge=LINE, lw=1.0, r=0.02):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fill, ec=edge, lw=lw))


def arrow(ax, a, b, color, style="-", lw=1.4, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=color, lw=lw, linestyle=style,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def main():
    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.set_xlim(0, 11)
    ax.set_ylim(-0.15, 6.4)
    ax.axis("off")

    # user, main agent, LLM, final report
    box(ax, 0.2, 5.0, 1.7, 0.9, "#ffffff")
    ax.text(1.05, 5.62, "User", ha="center", fontsize=10, weight="bold", color=INK)
    ax.text(1.05, 5.25, "task in natural language\nanswers / approvals", ha="center", fontsize=7, color=MUTED)
    box(ax, 3.0, 4.95, 5.0, 1.0, MAIN_FILL, edge="#1b5fb0", lw=1.6)
    ax.text(5.5, 5.62, "MAIN AGENT (orchestrator)", ha="center", fontsize=11, weight="bold", color=INK)
    ax.text(5.5, 5.15, "tools: start_task_agent, ask_user · asks for plan approval\n"
            "one agent at a time · checks reports: next / retry / stop · logs all",
            ha="center", fontsize=7.2, color=MUTED)
    box(ax, 9.1, 5.0, 1.7, 0.9, "#ffffff")
    ax.text(9.95, 5.62, "LLM (Groq)", ha="center", fontsize=10, weight="bold", color=INK)
    ax.text(9.95, 5.25, "gpt-oss-120b (main)\ngpt-oss-20b (tasks)", ha="center", fontsize=7, color=MUTED)
    arrow(ax, (1.9, 5.55), (3.0, 5.55), INK)
    arrow(ax, (3.0, 5.3), (1.9, 5.3), INK, style="--")
    arrow(ax, (8.0, 5.55), (9.1, 5.55), MUTED, lw=1)
    arrow(ax, (9.1, 5.3), (8.0, 5.3), MUTED, style="--", lw=1)
    ax.text(8.55, 5.65, "role, rules,\ntools, steps", ha="center", fontsize=6, color=MUTED)
    ax.text(8.55, 5.0, "next action", ha="center", fontsize=6, color=MUTED)

    # task agents
    w, h, gap, y0 = 1.55, 1.25, 0.19, 2.45
    for i, (num, title, tools) in enumerate(AGENTS):
        x = 0.25 + i * (w + gap)
        box(ax, x, y0, w, h, TASK_FILL, edge="#2e7d32")
        ax.text(x + w / 2, y0 + h - 0.18, f"Agent {num}", ha="center", fontsize=7, color="#2e7d32", weight="bold")
        ax.text(x + w / 2, y0 + h - 0.55, title, ha="center", va="center", fontsize=9, weight="bold", color=INK)
        ax.text(x + w / 2, y0 + 0.25, tools, ha="center", va="center", fontsize=5.8, color=MUTED, family="monospace")
        # start (2i+1) and report (2i+2) messages
        sx = 3.3 + i * 0.82
        arrow(ax, (sx, 4.95), (x + w * 0.38, y0 + h), START)
        arrow(ax, (x + w * 0.62, y0 + h), (sx + 0.25, 4.95), REPORT, style="--")
        mx, my = (sx + x + w * 0.38) / 2, (4.95 + y0 + h) / 2
        ax.text(mx - 0.12, my, str(2 * i + 1), fontsize=7, color=START, ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=START, lw=0.8))
        ax.text(mx + 0.28, my - 0.2, str(2 * i + 2), fontsize=7, color=REPORT, ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=REPORT, lw=0.8))

    # shared workspace
    box(ax, 0.15, 0.2, 10.7, 1.5, WS_FILL)
    ax.text(5.5, 0.27, "SHARED WORKSPACE (files on disk — the data never travels inside agent messages)",
            fontsize=7.5, color=MUTED, weight="bold", ha="center")
    fw, fgap = 1.32, 0.19
    for j, name in enumerate(FILES):
        x = 0.3 + j * (fw + fgap)
        box(ax, x, 0.5, fw, 0.85, "#ffffff")
        ax.text(x + fw / 2, 0.92, name, ha="center", va="center", fontsize=6.3, color=INK, family="monospace")
        if j < len(FILES) - 1:
            arrow(ax, (x + fw, 0.92), (x + fw + fgap, 0.92), LINE, lw=1)
    for i in range(6):
        ax_x = 0.25 + i * (w + gap) + w / 2
        fin = 0.3 + i * (fw + fgap) + fw / 2
        fout = 0.3 + (i + 1) * (fw + fgap) + fw / 2
        arrow(ax, (fin, 1.35), (ax_x - 0.25, y0), MUTED, style=":", lw=0.9)
        arrow(ax, (ax_x + 0.25, y0), (fout, 1.35), MUTED, style=":", lw=0.9)

    ax.text(5.5, -0.05, "Numbers 1–12: message order. Blue = main agent starts a task agent, red dashed = report back. "
            "A task agent never starts another agent.", ha="center", fontsize=7, color=MUTED, style="italic")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
