"""
app.py – Aplikasi Flask utama
Sistem Analisis Trending Topic Pelemahan Rupiah
pada Komentar YouTube

Fitur:
- LDA Topic Modeling (sklearn)
- BERTopic (bertopic + sentence-transformers)
- Hashtag Network Analysis (networkx)
- Apache Spark Streaming (pyspark)
- WordCloud (wordcloud)
- Dashboard Statistik
- Export CSV & PNG
- Realtime SocketIO
"""

import os
import json
import logging
import threading
import pandas as pd
from flask import Flask, render_template, jsonify, request, send_file
from flask_socketio import SocketIO, emit

# ─── Setup logging ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s"
)
logger = logging.getLogger(__name__)

# ─── Inisialisasi Flask & SocketIO ────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = 'rupiah-trending-secret-2024'
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024  # 64MB

socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode='threading',
    logger=False,
    engineio_logger=False
)

# ─── Path dataset ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'hasil_preprocessing.csv')
EXPORTS_DIR = os.path.join(BASE_DIR, 'exports')
os.makedirs(EXPORTS_DIR, exist_ok=True)

# ─── Load dataset sekali saat startup ─────────────────────────────────────────
logger.info(f"[App] Membaca dataset: {DATA_PATH}")
df_global = pd.read_csv(DATA_PATH)
df_global['likes'] = pd.to_numeric(df_global['likes'], errors='coerce').fillna(0)
df_global['final_text'] = df_global['final_text'].fillna('').astype(str)
logger.info(f"[App] Dataset loaded: {len(df_global)} baris, kolom: {df_global.columns.tolist()}")

# ─── Cache hasil analisis (agar tidak re-run tiap request) ────────────────────
_cache = {}
_cache_lock = threading.Lock()


def get_cached(key: str):
    with _cache_lock:
        return _cache.get(key)


def set_cached(key: str, value):
    with _cache_lock:
        _cache[key] = value


# ═════════════════════════════════════════════════════════════════════════════
#  ROUTES – HALAMAN UTAMA
# ═════════════════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    """Halaman utama dashboard."""
    return render_template('index.html')


# ═════════════════════════════════════════════════════════════════════════════
#  ROUTE – DASHBOARD STATS
# ═════════════════════════════════════════════════════════════════════════════

@app.route('/api/stats', methods=['GET'])
def api_stats():
    """
    Endpoint statistik dashboard:
    total komentar, likes, hashtag, trending words.
    """
    cached = get_cached('stats')
    if cached:
        return jsonify({"status": "ok", "data": cached})

    try:
        from modules.dashboard_stats import compute_dashboard_stats
        stats = compute_dashboard_stats(df_global)
        set_cached('stats', stats)
        return jsonify({"status": "ok", "data": stats})
    except Exception as e:
        logger.error(f"[Stats] Error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


# ═════════════════════════════════════════════════════════════════════════════
#  ROUTE – LDA TOPIC MODELING
# ═════════════════════════════════════════════════════════════════════════════

@app.route('/api/lda', methods=['GET'])
def api_lda():
    """
    Endpoint LDA Topic Modeling menggunakan sklearn.
    Query params:
      - n_topics (int, default 7)
      - n_words (int, default 10)
      - force_rerun (bool, default false)
    """
    n_topics = int(request.args.get('n_topics', 7))
    n_words = int(request.args.get('n_words', 10))
    force = request.args.get('force_rerun', 'false').lower() == 'true'
    cache_key = f'lda_{n_topics}_{n_words}'

    if not force:
        cached = get_cached(cache_key)
        if cached:
            return jsonify({"status": "ok", "data": cached})

    try:
        from modules.lda_analysis import run_lda
        logger.info(f"[LDA] Menjalankan LDA: n_topics={n_topics}")
        result = run_lda(df_global, n_topics=n_topics, n_words=n_words)
        # Hapus dominant_topic_df dari cache (terlalu besar, tersedia di export)
        result_cache = {k: v for k, v in result.items() if k != 'dominant_topic_df'}
        result_cache['sample_dominant'] = result['dominant_topic_df'][:20]
        set_cached(cache_key, result_cache)
        return jsonify({"status": "ok", "data": result_cache})
    except Exception as e:
        logger.error(f"[LDA] Error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/lda/export', methods=['GET'])
def api_lda_export():
    """Export hasil dominant topic LDA ke CSV."""
    n_topics = int(request.args.get('n_topics', 7))
    try:
        from modules.lda_analysis import run_lda, export_lda_csv
        result = run_lda(df_global, n_topics=n_topics)
        output_path = os.path.join(EXPORTS_DIR, f'lda_result_{n_topics}topics.csv')
        export_lda_csv(result, output_path)
        return send_file(output_path, as_attachment=True,
                         download_name=f'lda_result_{n_topics}topics.csv')
    except Exception as e:
        logger.error(f"[LDA Export] Error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


# ═════════════════════════════════════════════════════════════════════════════
#  ROUTE – BERTOPIC
# ═════════════════════════════════════════════════════════════════════════════

@app.route('/api/bertopic', methods=['GET'])
def api_bertopic():
    """
    Endpoint BERTopic Analysis.
    Query params:
      - min_topic_size (int, default 10)
      - force_rerun (bool, default false)
    Peringatan: Proses ini bisa memakan waktu 2-5 menit
    tergantung jumlah dokumen dan hardware.
    """
    min_size = int(request.args.get('min_topic_size', 10))
    force = request.args.get('force_rerun', 'false').lower() == 'true'
    cache_key = f'bertopic_{min_size}'

    if not force:
        cached = get_cached(cache_key)
        if cached:
            return jsonify({"status": "ok", "data": cached})

    try:
        from modules.bertopic_analysis import run_bertopic
        logger.info(f"[BERTopic] Menjalankan BERTopic: min_topic_size={min_size}")
        result = run_bertopic(df_global, min_topic_size=min_size)
        set_cached(cache_key, result)
        return jsonify({"status": "ok", "data": result})
    except Exception as e:
        logger.error(f"[BERTopic] Error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


# ═════════════════════════════════════════════════════════════════════════════
#  ROUTE – NETWORK ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════

@app.route('/api/network', methods=['GET'])
def api_network():
    """
    Endpoint Hashtag Network Analysis menggunakan NetworkX.
    Menghitung degree, betweenness, closeness centrality.
    """
    force = request.args.get('force_rerun', 'false').lower() == 'true'

    if not force:
        cached = get_cached('network')
        if cached:
            return jsonify({"status": "ok", "data": cached})

    try:
        from modules.network_analysis import build_hashtag_network
        logger.info("[Network] Membangun hashtag network...")
        result = build_hashtag_network(df_global)
        set_cached('network', result)
        return jsonify({"status": "ok", "data": result})
    except Exception as e:
        logger.error(f"[Network] Error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


# ═════════════════════════════════════════════════════════════════════════════
#  ROUTE – WORDCLOUD
# ═════════════════════════════════════════════════════════════════════════════

@app.route('/api/wordcloud', methods=['GET'])
def api_wordcloud():
    """
    Endpoint WordCloud dari kolom final_text.
    """
    force = request.args.get('force_rerun', 'false').lower() == 'true'

    if not force:
        cached = get_cached('wordcloud')
        if cached:
            return jsonify({"status": "ok", "data": cached})

    try:
        from modules.wordcloud_gen import generate_wordcloud
        wc_path = os.path.join(EXPORTS_DIR, 'wordcloud.png')
        result = generate_wordcloud(df_global, output_path=wc_path)
        set_cached('wordcloud', result)
        return jsonify({"status": "ok", "data": result})
    except Exception as e:
        logger.error(f"[WordCloud] Error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/wordcloud/export', methods=['GET'])
def api_wordcloud_export():
    """Download WordCloud sebagai PNG."""
    wc_path = os.path.join(EXPORTS_DIR, 'wordcloud.png')
    if not os.path.exists(wc_path):
        # Generate jika belum ada
        try:
            from modules.wordcloud_gen import generate_wordcloud
            generate_wordcloud(df_global, output_path=wc_path)
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500
    return send_file(wc_path, as_attachment=True, download_name='wordcloud_rupiah.png')


# ═════════════════════════════════════════════════════════════════════════════
#  ROUTE – SPARK STREAMING
# ═════════════════════════════════════════════════════════════════════════════

@app.route('/api/spark/trending', methods=['GET'])
def api_spark_trending():
    """
    Endpoint Spark batch: hitung trending words dari seluruh dataset
    menggunakan PySpark DataFrame (explode, split, groupBy, count).
    """
    force = request.args.get('force_rerun', 'false').lower() == 'true'

    if not force:
        cached = get_cached('spark_trending')
        if cached:
            return jsonify({"status": "ok", "data": cached})

    try:
        from modules.spark_streaming import analyze_trending_words_spark, spark_batch_stats
        logger.info("[Spark] Menghitung trending words via Spark...")
        trending = analyze_trending_words_spark(df_global, top_n=20)
        batch_stats = spark_batch_stats(df_global)
        result = {"trending_words": trending, "spark_stats": batch_stats}
        set_cached('spark_trending', result)
        return jsonify({"status": "ok", "data": result})
    except Exception as e:
        logger.error(f"[Spark] Error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/spark/stream/start', methods=['POST'])
def api_spark_stream_start():
    """Mulai Spark Streaming realtime melalui SocketIO."""
    try:
        from modules.spark_streaming import start_spark_streaming, is_streaming
        if is_streaming():
            return jsonify({"status": "ok", "message": "Streaming sudah berjalan."})
        batch_size = int(request.json.get('batch_size', 200)) if request.json else 200
        start_spark_streaming(df_global, socketio, batch_size=batch_size)
        return jsonify({"status": "ok", "message": "Spark Streaming dimulai!"})
    except Exception as e:
        logger.error(f"[Spark Stream] Start error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/spark/stream/stop', methods=['POST'])
def api_spark_stream_stop():
    """Hentikan Spark Streaming."""
    try:
        from modules.spark_streaming import stop_spark_streaming
        stop_spark_streaming()
        return jsonify({"status": "ok", "message": "Streaming dihentikan."})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/spark/stream/status', methods=['GET'])
def api_spark_stream_status():
    """Cek status Spark Streaming."""
    from modules.spark_streaming import is_streaming, streaming_buffer
    return jsonify({
        "status": "ok",
        "is_streaming": is_streaming(),
        "buffer_size": len(streaming_buffer)
    })


# ═════════════════════════════════════════════════════════════════════════════
#  SOCKETIO EVENTS
# ═════════════════════════════════════════════════════════════════════════════

@socketio.on('connect')
def on_connect():
    logger.info(f"[SocketIO] Client terhubung: {request.sid}")
    emit('connected', {"message": "Terhubung ke server realtime!"})


@socketio.on('disconnect')
def on_disconnect():
    logger.info(f"[SocketIO] Client terputus: {request.sid}")


@socketio.on('request_stats')
def on_request_stats():
    """Client meminta statistik realtime."""
    try:
        from modules.dashboard_stats import compute_dashboard_stats
        stats = compute_dashboard_stats(df_global)
        emit('stats_update', stats)
    except Exception as e:
        emit('error', {"message": str(e)})


# ═════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    logger.info("=" * 60)
    logger.info("  Rupiah Trending Analysis – Flask App")
    logger.info(f"  Dataset: {len(df_global)} komentar")
    logger.info("  URL: http://localhost:5000")
    logger.info("=" * 60)
    socketio.run(
        app,
        host='0.0.0.0',
        port=5000,
        debug=False,
        use_reloader=False,
        allow_unsafe_werkzeug=True
    )
