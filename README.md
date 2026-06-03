# Rupiah Trending Analysis – Flask Dashboard

Sistem analisis trending topic pelemahan rupiah pada komentar YouTube
menggunakan LDA, BERTopic, Network Analysis, Apache Spark Streaming, dan WordCloud.

---

## Struktur Folder

```
rupiah_trending/
├── app.py                        # Flask app utama + semua routes
├── requirements.txt              # Library dependencies
├── README.md                     # Dokumentasi ini
├── data/
│   └── hasil_preprocessing.csv  # Dataset komentar YouTube
├── exports/                      # Output: LDA CSV, WordCloud PNG
├── modules/
│   ├── __init__.py
│   ├── lda_analysis.py           # LDA sklearn
│   ├── bertopic_analysis.py      # BERTopic asli
│   ├── network_analysis.py       # NetworkX hashtag graph
│   ├── spark_streaming.py        # PySpark streaming
│   ├── wordcloud_gen.py          # WordCloud generator
│   └── dashboard_stats.py       # Statistik dashboard
├── static/
│   ├── css/                      # Custom CSS (opsional)
│   ├── js/                       # Custom JS (opsional)
│   └── img/                      # Assets
└── templates/
    └── index.html                # Dashboard utama Bootstrap 5 Dark
```

---

## Instalasi

### 1. Clone / copy project ke folder lokal

### 2. Buat virtual environment
```bash
python3 -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Catatan Java untuk PySpark:**
> PySpark membutuhkan Java 8+ (JDK).
> ```bash
> # Ubuntu/Debian:
> sudo apt install default-jdk
> # Mac:
> brew install openjdk
> ```

### 4. Jalankan aplikasi
```bash
python app.py
```
Buka browser: http://localhost:5000

---

## Penjelasan Modul

### `modules/lda_analysis.py`
- Menggunakan `sklearn.decomposition.LatentDirichletAllocation`
- Menggunakan `sklearn.feature_extraction.text.CountVectorizer`
- Output: perplexity, distribusi topik, kata dominan, dominant topic per dokumen
- Export ke CSV tersedia via `/api/lda/export`

### `modules/bertopic_analysis.py`
- Menggunakan library `bertopic.BERTopic` asli
- Embedding: `sentence_transformers.SentenceTransformer('all-MiniLM-L6-v2')`
- Dimensionality reduction: `umap.UMAP`
- Clustering: `hdbscan.HDBSCAN`
- Output: topic info, keywords, representative docs, probability score

### `modules/network_analysis.py`
- Menggunakan `networkx` untuk membangun co-occurrence graph
- Jika hashtag < 10 baris, otomatis fallback ke word co-occurrence
- Menghitung: degree centrality, betweenness centrality, closeness centrality
- Visualisasi graph dengan matplotlib

### `modules/spark_streaming.py`
- Menggunakan `pyspark.sql.SparkSession` (local mode)
- Operasi DataFrame: `explode()`, `split()`, `groupBy()`, `count()`
- Streaming: membaca dataset secara micro-batch, emit ke SocketIO
- Batch analysis: statistik likes, distribusi panjang teks

### `modules/wordcloud_gen.py`
- Menggunakan library `wordcloud.WordCloud` asli
- Generate dari kolom `final_text`
- Export PNG ke folder `exports/`

### `modules/dashboard_stats.py`
- Statistik ringkasan: total komentar, likes, hashtag, trending words
- Top liked comments, distribusi panjang komentar

---

## API Endpoints

| Method | Endpoint                    | Keterangan                        |
|--------|-----------------------------|-----------------------------------|
| GET    | `/`                         | Dashboard utama                   |
| GET    | `/api/stats`                | Statistik dashboard               |
| GET    | `/api/lda`                  | LDA topic modeling                |
| GET    | `/api/lda/export`           | Download hasil LDA (CSV)          |
| GET    | `/api/bertopic`             | BERTopic analysis                 |
| GET    | `/api/network`              | Hashtag network analysis          |
| GET    | `/api/wordcloud`            | WordCloud generator               |
| GET    | `/api/wordcloud/export`     | Download WordCloud (PNG)          |
| GET    | `/api/spark/trending`       | Trending words via Spark batch    |
| POST   | `/api/spark/stream/start`   | Mulai Spark streaming             |
| POST   | `/api/spark/stream/stop`    | Stop Spark streaming              |
| GET    | `/api/spark/stream/status`  | Cek status streaming              |

---

## Tips Performa

- **BERTopic** adalah proses terlama (2–5 menit). Hasil di-cache otomatis.
- **PySpark** membutuhkan JDK. Jika belum terinstall, pastikan JAVA_HOME sudah di-set.
- Untuk server production, gunakan `gunicorn` dengan eventlet worker:
  ```bash
  gunicorn --worker-class eventlet -w 1 app:app
  ```
