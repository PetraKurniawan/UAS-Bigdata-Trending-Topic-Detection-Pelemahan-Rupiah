"""
Modul LDA Topic Modeling
Menggunakan sklearn LatentDirichletAllocation dan CountVectorizer
untuk menemukan topik tersembunyi pada komentar YouTube.
"""

import os
import io
import base64
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

logger = logging.getLogger(__name__)


def run_lda(df: pd.DataFrame, n_topics: int = 7, n_words: int = 10) -> dict:
    """
    Menjalankan LDA Topic Modeling pada kolom final_text.
    
    Args:
        df: DataFrame berisi kolom 'final_text'
        n_topics: Jumlah topik LDA yang ingin diekstrak
        n_words: Jumlah kata dominan tiap topik
    
    Returns:
        dict berisi hasil LDA lengkap + gambar matplotlib base64
    """
    logger.info(f"[LDA] Mulai proses dengan {n_topics} topik...")

    # --- 1. Persiapan teks ---
    texts = df['final_text'].dropna().astype(str).tolist()
    texts = [t for t in texts if len(t.strip()) > 3]
    logger.info(f"[LDA] Jumlah dokumen valid: {len(texts)}")

    # --- 2. Vektorisasi dengan CountVectorizer ---
    vectorizer = CountVectorizer(
        max_df=0.95,          # Hapus kata yang muncul di >95% dokumen
        min_df=3,             # Hanya kata yang muncul minimal 3 dokumen
        max_features=3000,    # Batasi vocabulary
        stop_words=None       # Stopwords sudah dihandle di preprocessing
    )
    dtm = vectorizer.fit_transform(texts)
    vocab = vectorizer.get_feature_names_out()
    logger.info(f"[LDA] Vocabulary size: {len(vocab)}, DTM shape: {dtm.shape}")

    # --- 3. Latih model LDA ---
    lda_model = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=20,
        learning_method='online',
        random_state=42,
        n_jobs=-1
    )
    doc_topic_matrix = lda_model.fit_transform(dtm)

    # --- 4. Hitung Perplexity ---
    perplexity = lda_model.perplexity(dtm)
    log_likelihood = lda_model.score(dtm)
    logger.info(f"[LDA] Perplexity: {perplexity:.2f}, Log-Likelihood: {log_likelihood:.2f}")

    # --- 5. Ekstrak kata dominan tiap topik ---
    topics_keywords = []
    for topic_idx, topic_vec in enumerate(lda_model.components_):
        top_indices = topic_vec.argsort()[::-1][:n_words]
        top_words = [(vocab[i], round(float(topic_vec[i]), 4)) for i in top_indices]
        topics_keywords.append({
            "topic_id": topic_idx,
            "label": f"Topik {topic_idx + 1}",
            "keywords": top_words,
            "keywords_str": ", ".join([w for w, _ in top_words])
        })

    # --- 6. Dominant topic per dokumen ---
    dominant_topics = np.argmax(doc_topic_matrix, axis=1)
    topic_counts = pd.Series(dominant_topics).value_counts().sort_index()

    dominant_topic_df = pd.DataFrame({
        "document_id": range(len(texts)),
        "text_preview": [t[:80] + "..." if len(t) > 80 else t for t in texts],
        "dominant_topic": dominant_topics,
        "dominant_topic_label": [f"Topik {t+1}" for t in dominant_topics],
        "topic_probability": [round(float(doc_topic_matrix[i, dominant_topics[i]]), 4)
                               for i in range(len(texts))]
    })

    # --- 7. Distribusi topik (persentase) ---
    topic_distribution = []
    for i in range(n_topics):
        count = int((dominant_topics == i).sum())
        pct = round(count / len(texts) * 100, 2)
        topic_distribution.append({
            "topic_id": i,
            "label": f"Topik {i+1}",
            "count": count,
            "percentage": pct
        })

    # --- 8. Visualisasi Matplotlib ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor('#1a1a2e')

    # Plot 1: Topic Distribution Bar Chart
    ax1 = axes[0, 0]
    ax1.set_facecolor('#16213e')
    labels = [f"T{i+1}" for i in range(n_topics)]
    counts = [topic_distribution[i]['count'] for i in range(n_topics)]
    colors = cm.plasma(np.linspace(0.2, 0.9, n_topics))
    bars = ax1.bar(labels, counts, color=colors, edgecolor='white', linewidth=0.5)
    ax1.set_title("Distribusi Topik LDA", color='white', fontsize=13, fontweight='bold')
    ax1.set_xlabel("Topik", color='white')
    ax1.set_ylabel("Jumlah Dokumen", color='white')
    ax1.tick_params(colors='white')
    for bar, cnt in zip(bars, counts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 str(cnt), ha='center', color='white', fontsize=9)
    ax1.spines['bottom'].set_color('white')
    ax1.spines['left'].set_color('white')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Plot 2: Top words per topic (heatmap-style)
    ax2 = axes[0, 1]
    ax2.set_facecolor('#16213e')
    top5_per_topic = []
    all_top_words = []
    for t in topics_keywords:
        words = [w for w, _ in t['keywords'][:5]]
        top5_per_topic.append(words)
        all_top_words.extend(words)
    unique_words = list(dict.fromkeys(all_top_words))[:20]
    heatmap_data = np.zeros((n_topics, len(unique_words)))
    for t_idx, topic_vec in enumerate(lda_model.components_):
        for w_idx, word in enumerate(unique_words):
            if word in vocab:
                v_idx = list(vocab).index(word)
                heatmap_data[t_idx, w_idx] = topic_vec[v_idx]
    heatmap_data_norm = heatmap_data / (heatmap_data.max(axis=1, keepdims=True) + 1e-9)
    im = ax2.imshow(heatmap_data_norm, aspect='auto', cmap='plasma')
    ax2.set_xticks(range(len(unique_words)))
    ax2.set_xticklabels(unique_words, rotation=45, ha='right', color='white', fontsize=7)
    ax2.set_yticks(range(n_topics))
    ax2.set_yticklabels(labels, color='white')
    ax2.set_title("Heatmap Kata per Topik", color='white', fontsize=13, fontweight='bold')
    plt.colorbar(im, ax=ax2)

    # Plot 3: Pie chart distribusi topik
    ax3 = axes[1, 0]
    ax3.set_facecolor('#16213e')
    wedge_colors = cm.cool(np.linspace(0.1, 0.9, n_topics))
    wedges, texts_pie, autotexts = ax3.pie(
        counts, labels=labels, colors=wedge_colors,
        autopct='%1.1f%%', startangle=140,
        textprops={'color': 'white', 'fontsize': 9}
    )
    for at in autotexts:
        at.set_color('white')
        at.set_fontsize(8)
    ax3.set_title("Proporsi Topik", color='white', fontsize=13, fontweight='bold')

    # Plot 4: Average topic probability per topic
    ax4 = axes[1, 1]
    ax4.set_facecolor('#16213e')
    avg_probs = [float(doc_topic_matrix[:, i].mean()) for i in range(n_topics)]
    ax4.barh(labels[::-1], avg_probs[::-1], color=cm.viridis(np.linspace(0.3, 0.9, n_topics)))
    ax4.set_title("Rata-rata Probabilitas Topik", color='white', fontsize=13, fontweight='bold')
    ax4.set_xlabel("Avg Probability", color='white')
    ax4.tick_params(colors='white')
    ax4.spines['bottom'].set_color('white')
    ax4.spines['left'].set_color('white')
    ax4.spines['top'].set_visible(False)
    ax4.spines['right'].set_visible(False)

    plt.suptitle("LDA Topic Modeling – Analisis Trending Rupiah",
                 color='white', fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()

    # Konversi gambar ke base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=120, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)

    logger.info("[LDA] Proses selesai.")
    return {
        "n_topics": n_topics,
        "n_documents": len(texts),
        "perplexity": round(perplexity, 2),
        "log_likelihood": round(log_likelihood, 2),
        "topics": topics_keywords,
        "topic_distribution": topic_distribution,
        "dominant_topic_df": dominant_topic_df.head(100).to_dict(orient='records'),
        "image_b64": img_b64,
        "vocab_size": len(vocab)
    }


def export_lda_csv(lda_result: dict, output_path: str) -> str:
    """
    Export hasil LDA (dominant topics) ke file CSV.
    
    Args:
        lda_result: Hasil dari fungsi run_lda()
        output_path: Path output file CSV
    
    Returns:
        Path file yang disimpan
    """
    rows = lda_result['dominant_topic_df']
    df_out = pd.DataFrame(rows)
    df_out.to_csv(output_path, index=False, encoding='utf-8-sig')
    logger.info(f"[LDA] Export CSV: {output_path}")
    return output_path
