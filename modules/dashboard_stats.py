"""
Modul Dashboard Statistics
Menghitung statistik umum dari dataset:
total komentar, likes, hashtag, trending words, dll.
"""

import logging
import ast
import pandas as pd
from collections import Counter

logger = logging.getLogger(__name__)


def compute_dashboard_stats(df: pd.DataFrame) -> dict:
    """
    Menghitung statistik ringkasan untuk dashboard utama.
    
    Args:
        df: Pandas DataFrame hasil preprocessing
    
    Returns:
        dict berisi semua statistik dashboard
    """
    logger.info("[Stats] Menghitung statistik dashboard...")

    # --- Total Komentar ---
    total_comments = len(df)

    # --- Total Likes ---
    total_likes = int(df['likes'].sum()) if 'likes' in df.columns else 0
    avg_likes = round(float(df['likes'].mean()), 2) if 'likes' in df.columns else 0
    max_likes = int(df['likes'].max()) if 'likes' in df.columns else 0

    # --- Total Hashtag ---
    total_hashtags = 0
    hashtag_list_all = []
    for _, row in df.iterrows():
        ht = row.get('hashtags', None)
        if pd.notna(ht) and str(ht).strip():
            tags = [t.strip().lower() for t in str(ht).split(',') if t.strip()]
            hashtag_list_all.extend(tags)
            total_hashtags += len(tags)

    # Frekuensi hashtag
    hashtag_freq = Counter(hashtag_list_all)
    top_hashtags = [{"tag": t, "count": c} for t, c in hashtag_freq.most_common(15)]

    # --- Trending Words dari final_text ---
    all_words = []
    for text in df['final_text'].dropna().astype(str):
        words = [w.strip() for w in text.split() if len(w.strip()) > 3]
        all_words.extend(words)
    word_freq = Counter(all_words)
    top_trending_words = [{"word": w, "count": c} for w, c in word_freq.most_common(20)]

    # --- Distribusi panjang komentar ---
    lengths = df['final_text'].dropna().astype(str).apply(lambda x: len(x.split()))
    length_bins = {
        "1-5 kata": int((lengths <= 5).sum()),
        "6-15 kata": int(((lengths > 5) & (lengths <= 15)).sum()),
        "16-30 kata": int(((lengths > 15) & (lengths <= 30)).sum()),
        "31+ kata": int((lengths > 30).sum())
    }

    # --- Top komentar by likes ---
    top_liked = (df[['comment', 'likes']]
                 .dropna()
                 .sort_values('likes', ascending=False)
                 .head(10)
                 .to_dict(orient='records'))
    for row in top_liked:
        row['likes'] = int(row['likes'])
        row['comment'] = str(row['comment'])[:150]

    # --- Unique token count ---
    all_tokens_set = set(all_words)

    stats = {
        "total_comments": total_comments,
        "total_likes": total_likes,
        "avg_likes": avg_likes,
        "max_likes": max_likes,
        "total_hashtags": total_hashtags,
        "unique_hashtags": len(hashtag_freq),
        "unique_words": len(all_tokens_set),
        "top_hashtags": top_hashtags,
        "top_trending_words": top_trending_words,
        "length_distribution": length_bins,
        "top_liked_comments": top_liked
    }

    logger.info(f"[Stats] Selesai: {total_comments} komentar, {total_likes} likes, "
                f"{total_hashtags} hashtag.")
    return stats
