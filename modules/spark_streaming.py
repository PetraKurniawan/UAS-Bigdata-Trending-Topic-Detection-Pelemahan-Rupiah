"""
Modul Apache Spark Streaming
Menggunakan PySpark dengan SparkSession dan operasi DataFrame:
explode, split, groupBy, count untuk trending word analysis.
Diintegrasikan dengan Flask-SocketIO untuk realtime dashboard.
"""

import os
import time
import logging
import threading
import pandas as pd
from collections import deque

logger = logging.getLogger(__name__)

# Global Spark session (singleton)
_spark = None
_stream_active = False
_stream_thread = None

# Buffer hasil streaming (untuk emit ke SocketIO)
streaming_buffer = deque(maxlen=50)


def get_spark_session():
    """
    Membuat atau mendapatkan SparkSession yang sudah ada.
    """
    global _spark
    if _spark is not None:
        return _spark

    import os
    from pyspark.sql import SparkSession

    # PATH PYTHON ENV
    python_path = r"C:\Users\hp\miniconda3\envs\pyspark_env\python.exe"

    os.environ["PYSPARK_PYTHON"] = python_path
    os.environ["PYSPARK_DRIVER_PYTHON"] = python_path

    logger.info("[Spark] Menginisialisasi SparkSession...")

    _spark = (
        SparkSession.builder
        .appName("RupiahTrendingAnalysis")
        .master("local[2]")

        # MEMORY
        .config("spark.driver.memory", "2g")
        .config("spark.executor.memory", "2g")

        # WINDOWS FIX
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")

        # PYTHON FIX
        .config("spark.pyspark.python", python_path)
        .config("spark.pyspark.driver.python", python_path)

        # PERFORMANCE
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.default.parallelism", "2")

        # DISABLE UI
        .config("spark.ui.enabled", "false")

        # SERIALIZER
        .config(
            "spark.serializer",
            "org.apache.spark.serializer.KryoSerializer"
        )

        .getOrCreate()
    )

    _spark.sparkContext.setLogLevel("ERROR")

    logger.info("[Spark] SparkSession berhasil dibuat.")

    return _spark


def analyze_trending_words_spark(df: pd.DataFrame, top_n: int = 20) -> list:
    """
    Menggunakan PySpark DataFrame API untuk menghitung trending words:
    - explode() untuk memecah list kata
    - split() untuk tokenisasi
    - groupBy() + count() untuk agregasi
    
    Args:
        df: Pandas DataFrame berisi kolom 'final_text'
        top_n: Jumlah top trending words
    
    Returns:
        list of dict: [{"word": str, "count": int}]
    """
    from pyspark.sql import functions as F

    spark = get_spark_session()
    logger.info(f"[Spark] Menghitung trending words dari {len(df)} dokumen...")

    # Konversi ke Spark DataFrame
    spark_df = spark.createDataFrame(df[['final_text']].dropna())

    # Tokenisasi: split kalimat menjadi array kata
    words_df = spark_df.withColumn(
        "words",
        F.split(F.col("final_text"), r"\s+")
    )

    # explode: setiap kata menjadi baris sendiri
    exploded_df = words_df.withColumn(
        "word",
        F.explode(F.col("words"))
    )

    # Filter kata pendek dan kosong
    filtered_df = exploded_df.filter(
        (F.length(F.col("word")) > 3) &
        (F.col("word") != "") &
        (~F.col("word").startswith("'"))
    )

    # groupBy + count: hitung frekuensi tiap kata
    word_counts = (filtered_df
                   .groupBy("word")
                   .count()
                   .orderBy(F.col("count").desc())
                   .limit(top_n))

    # Konversi ke Python list
    result = [{"word": row["word"], "count": int(row["count"])}
              for row in word_counts.collect()]

    logger.info(f"[Spark] Top word: {result[0] if result else 'N/A'}")
    return result


def spark_batch_stats(df: pd.DataFrame) -> dict:
    """
    Analisis batch tambahan dengan Spark:
    - Statistik likes
    - Distribusi panjang komentar
    - Top komentar by likes
    
    Args:
        df: Pandas DataFrame
    
    Returns:
        dict berisi berbagai statistik
    """
    from pyspark.sql import functions as F

    spark = get_spark_session()
    logger.info("[Spark] Menjalankan batch stats...")

    spark_df = spark.createDataFrame(df[['final_text', 'likes']].dropna(subset=['final_text']))

    # Tambah kolom panjang teks
    spark_df = spark_df.withColumn("text_length", F.length(F.col("final_text")))

    # Statistik likes
    likes_stats = spark_df.agg(
        F.sum("likes").alias("total_likes"),
        F.avg("likes").alias("avg_likes"),
        F.max("likes").alias("max_likes")
    ).collect()[0]

    # Distribusi panjang teks
    length_dist = (spark_df
                   .withColumn("length_bucket",
                               F.when(F.col("text_length") < 30, "Pendek (<30)")
                                .when(F.col("text_length") < 80, "Sedang (30-80)")
                                .otherwise("Panjang (>80)"))
                   .groupBy("length_bucket")
                   .count()
                   .collect())

    result = {
        "total_likes": int(likes_stats["total_likes"] or 0),
        "avg_likes": round(float(likes_stats["avg_likes"] or 0), 2),
        "max_likes": int(likes_stats["max_likes"] or 0),
        "length_distribution": [
            {"bucket": row["length_bucket"], "count": int(row["count"])}
            for row in length_dist
        ]
    }
    logger.info(f"[Spark] Batch stats: {result}")
    return result


def start_spark_streaming(df: pd.DataFrame, socketio, batch_size: int = 200):
    """
    Simulasikan Spark Streaming dengan membaca dataset secara bertahap,
    setiap batch dikirim via SocketIO ke frontend dashboard.
    
    Menggunakan Spark DataFrame di setiap iterasi batch untuk:
    - explode + split + groupBy + count (trending words)
    
    Args:
        df: Full dataset Pandas DataFrame
        socketio: Flask-SocketIO instance
        batch_size: Jumlah baris per "micro-batch"
    """
    global _stream_active, _stream_thread

    if _stream_active:
        logger.warning("[Spark Stream] Sudah berjalan.")
        return

    def _stream_worker():
        global _stream_active
        _stream_active = True
        from pyspark.sql import functions as F

        spark = get_spark_session()
        logger.info("[Spark Stream] Worker dimulai...")

        total = len(df)
        start = 0
        batch_num = 0

        while _stream_active and start < total:
            end = min(start + batch_size, total)
            batch_df = df.iloc[start:end][['final_text', 'likes']].dropna(subset=['final_text'])

            if len(batch_df) == 0:
                start = end
                continue

            try:
                # Konversi batch ke Spark DataFrame
                spark_batch = spark.createDataFrame(batch_df)

                # Tokenisasi + explode + groupBy + count
                word_counts = (spark_batch
                               .withColumn("word", F.explode(F.split(F.col("final_text"), r"\s+")))
                               .filter((F.length("word") > 3) & (F.col("word") != ""))
                               .groupBy("word")
                               .count()
                               .orderBy(F.col("count").desc())
                               .limit(10)
                               .collect())

                trending = [{"word": row["word"], "count": int(row["count"])}
                            for row in word_counts]

                batch_likes = int(batch_df['likes'].sum())

                payload = {
                    "batch": batch_num + 1,
                    "processed": end,
                    "total": total,
                    "progress": round(end / total * 100, 1),
                    "trending_words": trending,
                    "batch_likes": batch_likes,
                    "batch_comments": len(batch_df)
                }

                streaming_buffer.append(payload)
                socketio.emit('spark_update', payload)
                logger.info(f"[Spark Stream] Batch {batch_num+1}: {start}-{end}, "
                            f"top={trending[0] if trending else 'N/A'}")

            except Exception as e:
                logger.error(f"[Spark Stream] Error batch {batch_num}: {e}")

            start = end
            batch_num += 1
            time.sleep(1.5)   # Jeda antar micro-batch agar terlihat realtime

        # Final summary setelah semua batch
        if _stream_active:
            try:
                final_trending = analyze_trending_words_spark(df, top_n=20)
                socketio.emit('spark_complete', {
                    "message": "Streaming selesai!",
                    "total_batches": batch_num,
                    "final_trending": final_trending
                })
            except Exception as e:
                logger.error(f"[Spark Stream] Final summary error: {e}")

        _stream_active = False
        logger.info("[Spark Stream] Worker selesai.")

    _stream_thread = threading.Thread(target=_stream_worker, daemon=True)
    _stream_thread.start()
    logger.info("[Spark Stream] Thread dimulai.")


def stop_spark_streaming():
    """Hentikan proses streaming."""
    global _stream_active
    _stream_active = False
    logger.info("[Spark Stream] Dihentikan oleh user.")


def is_streaming() -> bool:
    """Cek apakah streaming sedang berjalan."""
    return _stream_active
