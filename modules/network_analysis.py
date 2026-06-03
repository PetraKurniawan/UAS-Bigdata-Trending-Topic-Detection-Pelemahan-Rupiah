"""
Modul Hashtag Network Analysis
Menggunakan NetworkX untuk membangun co-occurrence graph dari hashtag,
menghitung centrality metrics, dan memvisualisasikan network graph.
"""

import io
import ast
import base64
import logging
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from collections import Counter
from itertools import combinations

logger = logging.getLogger(__name__)


def _parse_hashtag_list(raw: str) -> list:
    """
    Parsing kolom hashtag_list (string representasi list Python)
    atau kolom hashtags (comma-separated string).
    """
    if pd.isna(raw) or raw is None:
        return []
    raw = str(raw).strip()
    # Format list Python: "['rupiah', 'dollar']"
    if raw.startswith('['):
        try:
            result = ast.literal_eval(raw)
            return [str(h).strip().lower() for h in result if h]
        except Exception:
            return []
    # Format comma-separated: "rupiah, dollar, pelemahan"
    if ',' in raw:
        return [h.strip().lower() for h in raw.split(',') if h.strip()]
    return [raw.lower()] if raw else []


def build_hashtag_network(df: pd.DataFrame) -> dict:
    """
    Membangun co-occurrence network graph dari hashtag komentar YouTube.
    
    Args:
        df: DataFrame berisi kolom 'hashtags' dan/atau 'hashtag_list'
    
    Returns:
        dict berisi graph stats, centrality metrics, dan visualisasi base64
    """
    logger.info("[Network] Membangun hashtag co-occurrence graph...")

    # --- 1. Ekstrak semua hashtag per baris ---
    all_hashtag_rows = []

    # Gunakan kolom hashtags (lebih banyak data) + hashtag_list
    for _, row in df.iterrows():
        tags = []
        # Kolom 'hashtags' (comma-separated)
        ht = row.get('hashtags', None)
        if pd.notna(ht) and str(ht).strip():
            tags += _parse_hashtag_list(str(ht))
        # Kolom 'hashtag_list'
        hl = row.get('hashtag_list', None)
        if hl and str(hl).strip() not in ('[]', ''):
            tags += _parse_hashtag_list(str(hl))
        # Deduplicate & clean
        tags = list(set([t.strip().lower() for t in tags if len(t.strip()) > 1]))
        if tags:
            all_hashtag_rows.append(tags)

    logger.info(f"[Network] Baris dengan hashtag: {len(all_hashtag_rows)}")

    # Jika tidak ada hashtag sama sekali, buat network dari token teratas
    if len(all_hashtag_rows) < 10:
        logger.warning("[Network] Hashtag sedikit – fallback ke co-occurrence kata final_text")
        return _build_word_cooccurrence_network(df)

    # --- 2. Hitung frekuensi hashtag ---
    all_tags_flat = [t for row in all_hashtag_rows for t in row]
    tag_freq = Counter(all_tags_flat)
    # Hanya gunakan top 50 hashtag terpopuler untuk network yang bersih
    top_tags = {tag for tag, _ in tag_freq.most_common(50)}

    # --- 3. Bangun co-occurrence graph ---
    G = nx.Graph()
    # Tambahkan node dengan atribut frekuensi
    for tag, freq in tag_freq.most_common(50):
        G.add_node(tag, frequency=freq)

    # Tambahkan edge co-occurrence
    edge_weights = Counter()
    for row_tags in all_hashtag_rows:
        filtered = [t for t in row_tags if t in top_tags]
        for pair in combinations(sorted(filtered), 2):
            edge_weights[pair] += 1

    for (u, v), w in edge_weights.items():
        if G.has_node(u) and G.has_node(v):
            G.add_edge(u, v, weight=w)

    logger.info(f"[Network] Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    return _compute_and_visualize(G, tag_freq, "Hashtag")


def _build_word_cooccurrence_network(df: pd.DataFrame) -> dict:
    """
    Fallback: Bangun co-occurrence network dari kata dalam final_text.
    Digunakan jika hashtag terlalu sedikit.
    """
    logger.info("[Network] Membangun word co-occurrence network dari final_text...")
    texts = df['final_text'].dropna().astype(str).tolist()
    
    all_words_flat = []
    all_word_rows = []
    for text in texts:
        words = [w.strip() for w in text.split() if len(w.strip()) > 3]
        if words:
            all_words_flat.extend(words)
            all_word_rows.append(words)

    word_freq = Counter(all_words_flat)
    top_words = {w for w, _ in word_freq.most_common(40)}

    G = nx.Graph()
    for w, f in word_freq.most_common(40):
        G.add_node(w, frequency=f)

    edge_weights = Counter()
    for row_words in all_word_rows:
        filtered = list(set([w for w in row_words if w in top_words]))
        for pair in combinations(sorted(filtered), 2):
            edge_weights[pair] += 1

    for (u, v), w in edge_weights.most_common(120):
        if G.has_node(u) and G.has_node(v):
            G.add_edge(u, v, weight=w)

    logger.info(f"[Network] Word Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return _compute_and_visualize(G, word_freq, "Kata")


def _compute_and_visualize(G: nx.Graph, freq_counter: Counter, label: str) -> dict:
    """
    Hitung centrality metrics dan visualisasikan graph network.
    """
    if G.number_of_nodes() == 0:
        return {"error": "Graph kosong, tidak ada data untuk divisualisasikan."}

    # --- Centrality Metrics ---
    degree_centrality = nx.degree_centrality(G)
    betweenness_centrality = nx.betweenness_centrality(G, normalized=True, weight='weight')
    closeness_centrality = nx.closeness_centrality(G)

    # Top 15 nodes per metric
    def top_nodes(metric_dict, n=15):
        return [{"node": k, "value": round(v, 5)}
                for k, v in sorted(metric_dict.items(), key=lambda x: -x[1])[:n]]

    top_degree = top_nodes(degree_centrality)
    top_betweenness = top_nodes(betweenness_centrality)
    top_closeness = top_nodes(closeness_centrality)

    # --- Visualisasi Graph ---
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.patch.set_facecolor('#1a1a2e')

    # Plot 1: Network Graph
    ax1 = axes[0]
    ax1.set_facecolor('#0d1117')

    # Layout Kamada-Kawai untuk graph yang lebih kecil, spring untuk besar
    if G.number_of_nodes() <= 30:
        pos = nx.kamada_kawai_layout(G)
    else:
        pos = nx.spring_layout(G, k=2/np.sqrt(G.number_of_nodes()), seed=42)

    # Ukuran node berdasarkan degree
    node_sizes = [max(100, degree_centrality.get(n, 0) * 3000) for n in G.nodes()]
    # Warna node berdasarkan betweenness
    node_colors_val = [betweenness_centrality.get(n, 0) for n in G.nodes()]

    # Edge thickness berdasarkan weight
    edge_weights_list = [G[u][v].get('weight', 1) for u, v in G.edges()]
    max_w = max(edge_weights_list) if edge_weights_list else 1
    edge_widths = [max(0.3, (w / max_w) * 4) for w in edge_weights_list]

    nx.draw_networkx_edges(G, pos, ax=ax1, edge_color='#4a4a6a',
                           width=edge_widths, alpha=0.6)
    nc = nx.draw_networkx_nodes(G, pos, ax=ax1, node_size=node_sizes,
                                 node_color=node_colors_val, cmap=cm.plasma,
                                 alpha=0.9)
    # Label hanya untuk node paling penting
    top_degree_nodes = {d['node'] for d in top_degree[:10]}
    labels_to_show = {n: n for n in G.nodes() if n in top_degree_nodes}
    nx.draw_networkx_labels(G, pos, ax=ax1, labels=labels_to_show,
                            font_size=8, font_color='white', font_weight='bold')
    plt.colorbar(nc, ax=ax1, label='Betweenness Centrality')
    ax1.set_title(f"Co-occurrence Network ({label})\n{G.number_of_nodes()} nodes, {G.number_of_edges()} edges",
                  color='white', fontsize=12, fontweight='bold')
    ax1.axis('off')

    # Plot 2: Top Degree Centrality Bar
    ax2 = axes[1]
    ax2.set_facecolor('#16213e')
    top15 = top_degree[:15]
    names = [d['node'] for d in top15]
    vals = [d['value'] for d in top15]
    colors = cm.plasma(np.linspace(0.2, 0.9, len(names)))
    ax2.barh(names[::-1], vals[::-1], color=colors[::-1], edgecolor='white', linewidth=0.4)
    ax2.set_title(f"Top 15 Degree Centrality", color='white', fontsize=12, fontweight='bold')
    ax2.set_xlabel("Degree Centrality", color='white')
    ax2.tick_params(colors='white', labelsize=8)
    ax2.spines['bottom'].set_color('white')
    ax2.spines['left'].set_color('white')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    plt.suptitle(f"Hashtag/Word Network Analysis – Rupiah",
                 color='white', fontsize=14, fontweight='bold')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)

    logger.info("[Network] Visualisasi selesai.")

    return {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "top_degree": top_degree,
        "top_betweenness": top_betweenness,
        "top_closeness": top_closeness,
        "image_b64": img_b64,
        "network_type": label
    }
