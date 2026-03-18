"""
報告用圖表

產生可直接嵌入報告的彙整圖表。
"""

from visualization.plotter import new_figure, save_figure


def plot_analysis_summary(
    items: list[dict],
    filename: str = "analysis_summary.png",
) -> str:
    """
    分析摘要圖：以水平長條顯示各項結果的安全係數。
    items: [{"label": "Beam - Steel", "sf": 2.5, "passed": True}, ...]
    """
    fig, ax = new_figure(width=8, height=max(3, len(items) * 0.6))

    labels = [it["label"] for it in items]
    sfs = [it["sf"] for it in items]
    colors = ["#2ecc71" if it["passed"] else "#e74c3c" for it in items]

    ax.barh(labels, sfs, color=colors)
    ax.axvline(1.5, color="orange", linestyle="--", linewidth=2, label="Threshold = 1.5")
    ax.set_xlabel("Safety Factor")
    ax.set_title("Analysis Summary")
    ax.legend()
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return save_figure(fig, filename)
