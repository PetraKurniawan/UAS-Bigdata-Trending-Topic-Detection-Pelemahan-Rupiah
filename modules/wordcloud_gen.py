"""
Modul WordCloud Generator
Menggunakan WordCloud library asli untuk menghasilkan
visualisasi kata dari kolom final_text dataset.
"""

import io
import os
import base64
import logging
from collections import Counter

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from wordcloud import WordCloud

logger = logging.getLogger(__name__)


def generate_wordcloud(df: pd.DataFrame, output_path: str = None) -> dict:
    """
    Menghasilkan WordCloud dari kolom final_text dataset.

    Args:
        df: DataFrame berisi kolom 'final_text'
        output_path: Path opsional untuk menyimpan PNG

    Returns:
        dict berisi:
        - image_b64
        - top_words
        - total_words
        - unique_words
        - file_path
    """

    logger.info("[WordCloud] Membuat WordCloud...")

    # ==============================
    # 1. Validasi kolom
    # ==============================
    if 'final_text' not in df.columns:
        return {
            "error": "Kolom 'final_text' tidak ditemukan."
        }

    # ==============================
    # 2. Bersihkan data
    # ==============================
    df = df.copy()

    df['final_text'] = (
        df['final_text']
        .fillna('')
        .astype(str)
        .replace('nan', '', regex=False)
    )

    # Ambil semua teks
    texts = df['final_text'].tolist()

    # Gabungkan menjadi satu string
    full_text = " ".join(texts).strip()

    # Cek jika kosong
    if not full_text:
        return {
            "error": "Tidak ada teks untuk WordCloud."
        }

    # ==============================
    # 3. Hitung frekuensi kata
    # ==============================
    words = [
        w.strip().lower()
        for w in full_text.split()
        if len(w.strip()) > 2
    ]

    word_freq = Counter(words)

    top_words = [
        {"word": w, "count": int(c)}
        for w, c in word_freq.most_common(20)
    ]

    logger.info(f"[WordCloud] Total kata: {len(words)}")
    logger.info(f"[WordCloud] Unique kata: {len(word_freq)}")

    # ==============================
    # 4. Custom warna
    # ==============================
    def rupiah_color_func(
        word,
        font_size,
        position,
        orientation,
        random_state=None,
        **kwargs
    ):
        palettes = [
            "#e74c3c",  # merah
            "#e67e22",  # oranye
            "#f39c12",  # emas
            "#c0392b",  # merah gelap
            "#d35400",  # oranye gelap
            "#ff6b6b",  # pink merah
            "#ffeaa7",  # kuning muda
        ]

        rng = np.random.default_rng()

        return rng.choice(palettes)

    # ==============================
    # 5. Generate WordCloud
    # ==============================
    try:
        wc = WordCloud(
            width=1200,
            height=600,
            background_color='#0d1117',
            max_words=150,
            min_font_size=10,
            max_font_size=120,
            color_func=rupiah_color_func,
            collocations=False,
            prefer_horizontal=0.85,
            relative_scaling=0.5,
            random_state=42,
            margin=2
        ).generate(full_text)

    except Exception as e:
        logger.error(f"[WordCloud] Generate error: {e}")

        return {
            "error": str(e)
        }

    # ==============================
    # 6. Plot
    # ==============================
    fig, ax = plt.subplots(figsize=(14, 7))

    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#0d1117')

    ax.imshow(wc, interpolation='bilinear')

    ax.axis('off')

    ax.set_title(
        "WordCloud – Trending Kata Komentar YouTube",
        color='white',
        fontsize=13,
        fontweight='bold',
        pad=12
    )

    plt.tight_layout()

    # ==============================
    # 7. Convert ke Base64
    # ==============================
    buf = io.BytesIO()

    plt.savefig(
        buf,
        format='png',
        dpi=120,
        bbox_inches='tight',
        facecolor=fig.get_facecolor()
    )

    buf.seek(0)

    img_b64 = base64.b64encode(
        buf.read()
    ).decode('utf-8')

    # ==============================
    # 8. Simpan file jika diminta
    # ==============================
    file_path = None

    if output_path:
        try:
            os.makedirs(
                os.path.dirname(output_path),
                exist_ok=True
            )

            plt.savefig(
                output_path,
                format='png',
                dpi=150,
                bbox_inches='tight',
                facecolor=fig.get_facecolor()
            )

            file_path = output_path

            logger.info(
                f"[WordCloud] Disimpan ke: {output_path}"
            )

        except Exception as e:
            logger.error(
                f"[WordCloud] Save error: {e}"
            )

    # Tutup figure agar memory aman
    plt.close(fig)

    logger.info(
        f"[WordCloud] Selesai. "
        f"Top word: {top_words[0] if top_words else 'N/A'}"
    )

    # ==============================
    # 9. Return hasil
    # ==============================
    return {
        "image_b64": img_b64,
        "top_words": top_words,
        "total_words": int(len(words)),
        "unique_words": int(len(word_freq)),
        "file_path": file_path
    }