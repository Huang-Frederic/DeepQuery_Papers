# charts of the corpus: citations and map of the papers -> reports/figures/
# run from root, after make_citations.py and index.py: python src/plot_corpus.py

import math
from collections import Counter

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from data.make_citations import MEDIAN, SIGMA
from plots import AXIS, COLORS, FIGURES_DIR, INK, MUTED, save, title
from retrieval.index import load_index, load_papers

from sklearn.manifold import TSNE

TOPICS = {
    "nlp": ("NLP", "#257de0", "o"),
    "rag": ("RAG / search", "#f2a600", "s"),
    "computer_vision": ("Computer vision", "#00b894", "^"),
    "reinforcement_learning": ("Machine learning / RL", "#ec4647", "D"),
}
NAMES = {
    "1810.04805": "BERT", "1802.05365": "ELMo", "2005.14165": "GPT-3",
    "2201.11903": "Chain-of-Thought", "2106.09685": "LoRA", "2005.11401": "RAG",
    "2407.01219": "RAG best practices", "2004.04906": "DPR", "2004.12832": "ColBERT",
    "2212.10496": "HyDE", "1512.03385": "ResNet", "2010.11929": "ViT", "1506.02640": "YOLO",
    "1505.04597": "U-Net", "2103.00020": "CLIP", "1312.5602": "DQN", "1712.01815": "AlphaZero",
    "1707.06347": "PPO", "1602.01783": "A3C", "1801.01290": "SAC",
}
LABELS_ON_THE_LEFT = {"AlphaZero", "DQN", "RAG", "DPR"}


def lognormal_cdf(x):
    return 0.5 * (1 + math.erf(math.log(x / MEDIAN) / (SIGMA * math.sqrt(2)))) if x > 0 else 0


def plot_citations(counts, name):
    top = max(counts)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

    values = list(range(top + 1))
    expected = [len(counts) * (lognormal_cdf(v + 0.5) - lognormal_cdf(v - 0.5)) for v in values]
    left.bar(values, [counts.count(v) for v in values], width=0.8, color=COLORS[0])
    left.plot(values, expected, color=INK, linewidth=2, label="Log-normal law")
    left.set_xlabel("citations received")
    left.legend(loc="upper right")
    title(left, "Citations per paper", "number of papers, linear scale")

    bins = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 63)]
    expected = [len(counts) * (lognormal_cdf(b + 0.5) - lognormal_cdf(a - 0.5)) for a, b in bins]
    right.bar(range(len(bins)), [sum(a <= c <= b for c in counts) for a, b in bins],
              width=0.6, color=COLORS[0])
    right.plot(range(len(bins)), expected, color=INK, linewidth=2, marker="o")
    right.set_xticks(range(len(bins)), [str(a) if a == b else f"{a}-{b}" for a, b in bins])
    right.set_xlabel("citations received, each step doubles")
    title(right, "Same data, log scale", "a log-normal law becomes a bell")

    for ax in (left, right):
        ax.grid(axis="y")
    fig.tight_layout()
    save(fig, name, FIGURES_DIR)


def map_positions():
    index, ids = load_index()
    points = TSNE(metric="cosine", init="pca", perplexity=20, random_state=0).fit_transform(
        index.reconstruct_n(0, len(ids)))
    return dict(zip(ids, points))


def plot_map(papers, citations, field, name):
    position = map_positions()

    fig, ax = plt.subplots(figsize=(12, 9))
    links = [(position[p["arxiv_id"]], position[ref]) for p in papers for ref in p[field]]
    ax.add_collection(LineCollection(links, colors=AXIS, linewidths=0.4, alpha=0.35, zorder=1))
    for topic, (label, color, marker) in TOPICS.items():
        group = [p["arxiv_id"] for p in papers if p["topic"] == topic]
        ax.scatter([position[i][0] for i in group], [position[i][1] for i in group],
                   s=[30 + 14 * citations[i] for i in group], color=color, marker=marker,
                   edgecolor="white", linewidth=1, alpha=0.9, label=label, zorder=2)
    for paper_id, label in NAMES.items():
        offset = 5 + math.sqrt(30 + 14 * citations[paper_id]) / 2
        left = label in LABELS_ON_THE_LEFT
        ax.annotate(label, position[paper_id], xytext=(-offset if left else offset, 0),
                    textcoords="offset points", va="center", ha="right" if left else "left", fontsize=10, fontweight="bold", zorder=3,
                    bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1})
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    legend = ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    for handle in legend.legend_handles:
        handle.set_sizes([60])
    title(ax, "Map of the corpus", "close papers have close abstracts, size = citations received, "
          "lines = fictive citations, names = papers of the test set")
    save(fig, name, FIGURES_DIR)


if __name__ == "__main__":
    papers = load_papers()
    for field, suffix in (("references", ""), ("realistic_references", "_realistic")):
        citations = Counter(ref for paper in papers for ref in paper[field])
        plot_citations([citations[paper["arxiv_id"]] for paper in papers], "citations" + suffix)
        plot_map(papers, citations, field, "paper_map" + suffix)
