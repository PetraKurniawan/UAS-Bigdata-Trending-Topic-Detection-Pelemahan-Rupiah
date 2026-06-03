"""
Modul BERTopic Analysis
Menggunakan BERTopic asli dengan SentenceTransformer all-MiniLM-L6-v2,
UMAP untuk dimensionality reduction, dan HDBSCAN untuk clustering.
"""

import io
import base64
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm

logger = logging.getLogger(__name__)


def run_bertopic(df: pd.DataFrame, min_topic_size: int = 10) -> dict:
    """
    Menjalankan BERTopic asli pada kolom final_text.
    
    Args:
        df: DataFrame berisi kolom 'final_text'
        min_topic_size: Minimum dokumen per cluster HDBSCAN
    
    Returns:
        dict berisi topic info, keywords, representative docs, dan visualisasi
    """
    # Import di dalam fungsi agar tidak block startup jika library lambat
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    from umap import UMAP
    from hdbscan import HDBSCAN

    logger.info("[BERTopic] Memulai proses BERTopic...")

    # --- 1. Persiapan dokumen ---
    docs = df['final_text'].dropna().astype(str).tolist()
    docs = [d for d in docs if len(d.strip()) > 5]
    # Batasi untuk performance: ambil max 5000 dokumen
    if len(docs) > 5000:
        docs = docs[:5000]
    logger.info(f"[BERTopic] Total dokumen: {len(docs)}")

    # --- 2. Inisialisasi Embedding Model ---
    logger.info("[BERTopic] Loading SentenceTransformer all-MiniLM-L6-v2...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

    # --- 3. Konfigurasi UMAP ---
    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,       # Reduksi ke 5 dimensi sebelum clustering
        min_dist=0.0,
        metric='cosine',
        random_state=42,
        low_memory=True
    )

    # --- 4. Konfigurasi HDBSCAN ---
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_topic_size,
        metric='euclidean',
        cluster_selection_method='eom',
        prediction_data=True
    )

    # --- 5. Inisialisasi BERTopic ---
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        top_n_words=10,
        calculate_probabilities=True,
        verbose=True,
        nr_topics='auto'      # BERTopic otomatis merge topik mirip
    )

    # --- 6. Fit & Transform ---
    logger.info("[BERTopic] Fitting model...")
    topics, probs = topic_model.fit_transform(docs)
    logger.info("[BERTopic] Fit selesai.")

    # --- 7. Ambil Topic Info ---
    topic_info = topic_model.get_topic_info()
    # Drop noise topic (-1)
    topic_info_filtered = topic_info[topic_info['Topic'] != -1].copy()

    # --- 8. Susun hasil per topic ---
    topics_result = []
    for _, row in topic_info_filtered.iterrows():
        topic_id = row['Topic']
        topic_words_scores = topic_model.get_topic(topic_id)
        if not topic_words_scores:
            continue
        keywords = [{"word": w, "score": round(float(s), 4)} for w, s in topic_words_scores]
        
        # Representative documents
        try:
            rep_docs = topic_model.get_representative_docs(topic_id)
        except Exception:
            rep_docs = []
        
        topics_result.append({
            "topic_id": int(topic_id),
            "label": f"Topik {topic_id + 1}",
            "count": int(row['Count']),
            "name": str(row.get('Name', f'Topic_{topic_id}')),
            "keywords": keywords,
            "keywords_str": ", ".join([k['word'] for k in keywords[:5]]),
            "representative_docs": [d[:120] + "..." if len(d) > 120 else d
                                    for d in rep_docs[:3]]
        })

    # Sort by count descending
    topics_result = sorted(topics_result, key=lambda x: x['count'], reverse=True)

    # --- 9. Probability stats per dokumen (top 50) ---
    doc_topics = []
    prob_array = np.array(probs) if probs is not None else None
    for i, (doc, topic) in enumerate(zip(docs[:50], topics[:50])):
        if prob_array is not None and len(prob_array) > i:
            p = prob_array[i]
            if hasattr(p, '__len__'):
                max_prob = float(np.max(p))
            else:
                max_prob = float(p)
        else:
            max_prob = 0.0
        doc_topics.append({
            "doc_id": i,
            "preview": doc[:80] + "..." if len(doc) > 80 else doc,
            "topic": int(topic),
            "topic_label": f"Topik {topic+1}" if topic >= 0 else "Noise",
            "probability": round(max_prob, 4)
        })

    # Noise count
    noise_count = int((np.array(topics) == -1).sum())

    # --- 10. Visualisasi Distribusi Topik ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor('#1a1a2e')

    # Plot 1: Bar chart jumlah dokumen per topic
    ax1 = axes[0]
    ax1.set_facecolor('#16213e')
    top_n = min(15, len(topics_result))
    t_labels = [f"T{r['topic_id']+1}" for r in topics_result[:top_n]]
    t_counts = [r['count'] for r in topics_result[:top_n]]
    colors = cm.plasma(np.linspace(0.2, 0.9, top_n))
    bars = ax1.barh(t_labels[::-1], t_counts[::-1], color=colors[::-1],
                    edgecolor='white', linewidth=0.5)
    ax1.set_title("Jumlah Dokumen per Topik BERTopic",
                  color='white', fontsize=13, fontweight='bold')
    ax1.set_xlabel("Jumlah Dokumen", color='white')
    ax1.tick_params(colors='white')
    ax1.spines['bottom'].set_color('white')
    ax1.spines['left'].set_color('white')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    for bar, cnt in zip(bars, t_counts[::-1]):
        ax1.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                 str(cnt), va='center', color='white', fontsize=8)

    # Plot 2: Top keywords per topic (dot chart)
    ax2 = axes[1]
    ax2.set_facecolor('#16213e')
    top3 = topics_result[:min(6, len(topics_result))]
    y_positions = []
    x_words = []
    scores = []
    colors_dot = []
    palette = cm.cool(np.linspace(0.1, 0.9, len(top3)))
    for i, topic in enumerate(top3):
        for kw in topic['keywords'][:5]:
            y_positions.append(f"T{topic['topic_id']+1}: {kw['word']}")
            x_words.append(kw['score'])
            scores.append(kw['score'])
            colors_dot.append(palette[i])
    ax2.barh(y_positions[::-1], x_words[::-1], color=colors_dot[::-1],
             edgecolor='white', linewidth=0.3, height=0.6)
    ax2.set_title("Top Keywords per Topik (Score)",
                  color='white', fontsize=13, fontweight='bold')
    ax2.set_xlabel("Relevance Score", color='white')
    ax2.tick_params(colors='white', labelsize=8)
    ax2.spines['bottom'].set_color('white')
    ax2.spines['left'].set_color('white')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    plt.suptitle("BERTopic Analysis – Komentar YouTube Rupiah",
                 color='white', fontsize=14, fontweight='bold')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)

    logger.info(f"[BERTopic] Selesai. Total topik: {len(topics_result)}, Noise: {noise_count}")

    return {
        "n_topics": len(topics_result),
        "n_documents": len(docs),
        "noise_count": noise_count,
        "topics": topics_result,
        "doc_topics": doc_topics,
        "image_b64": img_b64
    }
