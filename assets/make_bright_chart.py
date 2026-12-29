"""Headline chart for the README: BRIGHT nDCG@10 of retrievers that use no LLM at test time (original queries).
Published numbers as reported by their authors (the paper's BRIGHT table); Reason2Vec-4B from our evaluation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROWS = [("BM25", 14.5), ("Qwen3-Embedding-8B", 22.8), ("ReasonIR-8B", 24.4), ("RaDeR-7B", 25.5),
        ("Seed-1.5-Embedding", 27.2), ("DIVER-Retriever-4B", 31.9), ("ReasonEmbed-Qwen3-4B", 37.1),
        ("ReasonEmbed-Qwen3-8B", 38.1), ("llama-nv-embed-reasoning-3b", 38.3), ("Reason2Vec-4B (ours)", 44.5)]
THEMES = {
    "light": dict(bg="#FFFFFF", ink="#1F2328", muted="#59636E", grid="#E6E8EB", other="#7D8792", ours="#0F6E8C"),
    "dark": dict(bg="#0D1117", ink="#E6EDF3", muted="#9198A1", grid="#262C36", other="#6B7480", ours="#4FB3D9"),
}
for mode, c in THEMES.items():
    fig, ax = plt.subplots(figsize=(8.2, 4.3), dpi=200)
    fig.patch.set_facecolor(c["bg"]); ax.set_facecolor(c["bg"])
    n = len(ROWS)
    for i, (name, v) in enumerate(ROWS):
        ours = "Reason2Vec" in name
        col = c["ours"] if ours else c["other"]
        ax.add_patch(FancyBboxPatch((0, i - 0.32), v, 0.64, boxstyle="round,pad=0,rounding_size=0.12",
                                    mutation_aspect=0.08, linewidth=0, facecolor=col))
        ax.text(v + 0.6, i, f"{v:.1f}", va="center", ha="left", fontsize=10 if ours else 9,
                fontweight="bold" if ours else "normal", color=c["ink"])
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in ROWS], fontsize=9.5, color=c["ink"])
    for t, (name, _) in zip(ax.get_yticklabels(), ROWS):
        if "Reason2Vec" in name:
            t.set_fontweight("bold")
    ax.set_xlim(0, 50); ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.tick_params(axis="x", colors=c["muted"], labelsize=8.5, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=c["grid"], linewidth=0.8); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("BRIGHT nDCG@10 (12 domains, original queries)", color=c["muted"], fontsize=9)
    ax.set_title("Retrievers that use no LLM at test time", loc="left", color=c["ink"], fontsize=11.5, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(f"bright_leaderboard_{mode}.png", facecolor=c["bg"])
    plt.close(fig)
print("saved")
