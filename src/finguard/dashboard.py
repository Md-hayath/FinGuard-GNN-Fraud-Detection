"""Streamlit dashboard: browse the model's fraud alerts and see why each was flagged.

    streamlit run src/finguard/dashboard.py

Needs artifacts/model.pt, artifacts/scores.parquet, artifacts/edges.parquet and
artifacts/metrics.json (run `python -m finguard.train` then `python -m finguard.predict`).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st
import torch

from finguard.data import load_graph
from finguard.explain import feature_saliency, neighbour_risk
from finguard.features import TAG_TEXT, combined_features
from finguard.model import GraphSAGE

plt.switch_backend("Agg")

ARTIFACTS = Path("artifacts")
LABELS = {1: "illicit", 0: "licit", -1: "unlabelled"}

st.set_page_config(page_title="FinGuard", page_icon="🛡️", layout="wide")


@st.cache_data
def load_tables():
    scores = pd.read_parquet(ARTIFACTS / "scores.parquet")
    edges = pd.read_parquet(ARTIFACTS / "edges.parquet")
    metrics = json.loads((ARTIFACTS / "metrics.json").read_text())
    return scores, edges, metrics


@st.cache_resource
def load_model_and_graph():
    ckpt = torch.load(ARTIFACTS / "model.pt", map_location="cpu", weights_only=False)
    g = load_graph()
    x, _ = combined_features(g.x, g.edge_index)
    model = GraphSAGE(ckpt["in_dim"], hidden_dim=ckpt["hidden"], dropout=ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, x, g


def neighbourhood_figure(edges: pd.DataFrame, score: np.ndarray, node: int, hops: int = 2):
    """Small directed graph of the transaction's neighbourhood, coloured by score."""
    keep = {node}
    frontier = {node}
    for _ in range(hops):
        nxt = set(edges.dst[edges.src.isin(frontier)]) | set(edges.src[edges.dst.isin(frontier)])
        keep |= nxt
        frontier = nxt
        if len(keep) > 60:
            break
    sub = edges[edges.src.isin(keep) & edges.dst.isin(keep)]

    graph = nx.from_pandas_edgelist(sub, "src", "dst", create_using=nx.DiGraph)
    graph.add_node(node)
    pos = nx.spring_layout(graph, seed=1)
    colors = [score[n] for n in graph.nodes]
    sizes = [260 if n == node else 90 for n in graph.nodes]

    fig, ax = plt.subplots(figsize=(5, 4))
    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#9ca3af", arrowsize=8, width=0.8)
    dots = nx.draw_networkx_nodes(
        graph, pos, ax=ax, node_color=colors, node_size=sizes, cmap="RdYlGn_r", vmin=0, vmax=1
    )
    fig.colorbar(dots, ax=ax, label="fraud score", shrink=0.8)
    ax.set_axis_off()
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- UI
if not (ARTIFACTS / "scores.parquet").exists():
    st.error("No artifacts yet. Run `python -m finguard.train` then `python -m finguard.predict`.")
    st.stop()

scores, edges, metrics = load_tables()
test = metrics["test"]
score_arr = scores["score"].to_numpy()

st.title("🛡️ FinGuard — GNN fraud detection")
st.caption(
    "GraphSAGE node classifier on the Elliptic Bitcoin transaction graph — "
    f"{len(scores):,} transactions, {len(edges):,} payment edges."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Test AUC-PR", test["auc_pr"])
c2.metric("Precision @ 100", f"{test['precision_at_100']:.0%}")
c3.metric("Recall @ 5% budget", f"{test['recall_at_5pct']:.0%}")
c4.metric("Test-set alerts", f"{int(scores[(scores.split == 'test')].alert.sum()):,}")

overview, queue = st.tabs(["Overview", "Alert queue"])

with overview:
    left, right = st.columns(2)
    with left:
        st.subheader("Score distribution")
        bins = np.linspace(0, 1, 21)
        hist = pd.DataFrame(
            {
                "licit": np.histogram(scores.score[scores.label == 0], bins=bins)[0],
                "illicit": np.histogram(scores.score[scores.label == 1], bins=bins)[0],
            },
            index=bins[:-1].round(2),
        )
        st.bar_chart(hist, color=["#34d399", "#f43f5e"])
    with right:
        st.subheader("Illicit transactions vs. alerts over time")
        by_step = scores.groupby("time_step").agg(
            illicit=("label", lambda s: int((s == 1).sum())),
            alerts=("alert", "sum"),
        )
        st.line_chart(by_step)

    st.subheader("Rule-based tag coverage")
    tag_sets = scores.tags.fillna("").str.split("|")
    st.dataframe(
        pd.DataFrame(
            {
                "tag": list(TAG_TEXT),
                "meaning": list(TAG_TEXT.values()),
                "transactions": [
                    int(tag_sets.apply(lambda lst, t=t: t in lst).sum()) for t in TAG_TEXT
                ],
            }
        ),
        hide_index=True,
        width="stretch",
    )

with queue:
    st.sidebar.header("Filters")
    split = st.sidebar.selectbox("Split", ["test", "val", "train", "all"], index=0)
    only_alerts = st.sidebar.checkbox("Only above alert threshold", value=True)
    min_score = st.sidebar.slider("Minimum score", 0.0, 1.0, 0.5, 0.05)

    view = scores if split == "all" else scores[scores.split == split]
    if only_alerts:
        view = view[view.alert == 1]
    view = view[view.score >= min_score].sort_values("score", ascending=False)
    st.write(f"**{len(view):,}** transactions match the filters.")

    st.dataframe(
        view.head(300)
        .assign(label=lambda d: d.label.map(LABELS))[
            ["tx_id", "time_step", "score", "label", "in_degree", "out_degree", "tags"]
        ],
        hide_index=True,
        width="stretch",
    )

    node_ids = view["node"].head(300).tolist()
    if not node_ids:
        st.stop()

    node = st.selectbox("Inspect a transaction", node_ids, format_func=lambda n: f"node {n}")
    row = scores[scores.node == node].iloc[0]
    with st.spinner("loading the model and graph…"):
        model, x, g = load_model_and_graph()

    st.markdown("---")
    st.subheader(f"Transaction {int(row.tx_id)}  ·  node {node}")
    d1, d2, d3 = st.columns(3)
    d1.metric("Fraud score", f"{row.score:.3f}")
    d2.metric("Ground truth", LABELS[int(row.label)])
    d3.metric("In / Out degree", f"{int(row.in_degree)} / {int(row.out_degree)}")

    if row.tags:
        st.write(
            "**Matched tags:** "
            + ", ".join(f"`{t}` — {TAG_TEXT[t]}" for t in row.tags.split("|"))
        )

    g1, g2 = st.columns([3, 2])
    with g1:
        st.write("**2-hop payment neighbourhood** (redder = higher score)")
        fig = neighbourhood_figure(edges, score_arr, int(node))
        st.pyplot(fig)
        plt.close(fig)
    with g2:
        st.write("**Top features driving the score** (gradient saliency)")
        sal = feature_saliency(model, x, g.edge_index, int(node))
        st.bar_chart(pd.DataFrame(sal, columns=["feature", "share"]).set_index("feature"))
        st.write("**Riskiest neighbours**")
        st.dataframe(
            pd.DataFrame(
                neighbour_risk(edges[["src", "dst"]].to_numpy().T, score_arr, int(node)),
                columns=["neighbour node", "score"],
            ),
            hide_index=True,
            width="stretch",
        )
