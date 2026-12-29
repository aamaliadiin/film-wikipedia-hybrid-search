# Layar Film (versi Streamlit untuk deploy)

Versi ketiga dari dashboard Tugas 3, dibuat agar mudah di-deploy gratis di Streamlit Community Cloud.
Tampilan memakai dinding poster dan carousel hasil seperti versi web "Layar Film", tetapi dijalankan dengan `streamlit run`.

Folder ini berdiri sendiri dan merupakan dashboard final Tugas 3.

## Cara kerja versi ringan

Streamlit Community Cloud hanya menyediakan sekitar 1 GB RAM, sehingga model E5 (torch dan sekitar 1 GB unduhan) tidak dimuat di sana. Yang dipakai:

- Indeks BM25, stemming Sastrawi, dan embedding potongan teks 1.243 x 768 (3,7 MB) dibaca dari berkas, jadi pencarian BM25 selalu berjalan langsung.
- Vektor query untuk Semantic dan Hybrid diambil berurutan dari: (1) `data/query_vectors.npz`, yang dihitung sekali di komputer sendiri; (2) model lokal bila `sentence-transformers` terpasang; (3) API Hugging Face bila rahasia `HF_TOKEN` diisi (jalur ini belum diuji).
- Bila tidak ada vektor untuk sebuah query, tab Semantic dan Hybrid nonaktif dan BM25 tetap tampil, dengan catatan di layar.

## Langkah 1: hitung vektor query (sekali, di komputer sendiri)

Dari folder `deploy_streamlit`, dengan lingkungan yang sudah memuat `sentence-transformers` (lingkungan tugas 3 sudah cukup):

```
python tools/make_query_vectors.py   membuat data/query_vectors.npz
tools/cek_vektor.py           memeriksa vektor tersimpan terhadap notebook
```

Perintah ini mengubah 20 query evaluasi dan 6 query contoh menjadi vektor, lalu menyimpannya ke `data/query_vectors.npz` (sekitar 60 KB). Query di-encode dengan huruf aslinya, sama seperti notebook. Untuk query lain yang ingin bisa dipakai saat demo, tulis satu query per baris di `data/query_tambahan.txt` sebelum menjalankan perintah itu. Berkas `.npz` harus ikut di-commit.

Periksa hasilnya dengan:

```
python tools/cek_vektor.py
```

Skrip ini menghitung AP@10 Semantic dari vektor tersimpan dan membandingkannya dengan `evaluation/hasil_evaluasi_task3.csv`. Hasil yang benar adalah "Semua 20 query cocok dengan hasil notebook".

## Langkah 2: jalankan lokal

```
pip install -r requirements.txt
streamlit run app.py
```

## Langkah 3: deploy ke Streamlit Community Cloud

Ada dua susunan repositori yang dapat dipakai.

**A. Seluruh proyek `tugas3_ir` sebagai satu repositori.** Berkas `.gitignore` di folder induk sudah mengecualikan versi lama (`app.py`, `cadangan_streamlit/`, `server.py`, `web/`, `tools/`). Di share.streamlit.io, isi "Main file path" dengan `deploy_streamlit/app.py`. Dependensi dibaca dari `deploy_streamlit/requirements.txt`, yaitu berkas di folder yang sama dengan berkas utama.

**B. Hanya isi folder `deploy_streamlit` sebagai repositori.** `app.py` berada di akar repositori dan "Main file path" diisi `app.py`.

Pengaturan lain:

1. Pilih branch `main`.
2. Di "Advanced settings", pilih Python 3.12 atau 3.13.
3. Opsional: di "Secrets" isi `HF_TOKEN = "hf_..."` untuk mencoba pengambilan vektor query lewat API Hugging Face.

Ukuran data yang ikut ke repositori sekitar 6 MB untuk folder ini.

## Catatan

- Poster ditampilkan langsung dari server Wikimedia (hotlink) dan tidak disalin ke repositori. Poster film di Wikipedia umumnya berstatus pemakaian wajar (fair use), jadi jangan diunggah ulang. Untuk memakai gambar buatan saja, hapus `data/poster_urls.json`.
- Aplikasi dapat menulis ulang `data/stem_cache.json` bila menemukan kata baru. Bila folder tidak bisa ditulis, aplikasi tetap berjalan.
- Hasil Semantic dan Hybrid pada versi ini memakai model dan embedding yang sama dengan notebook, tetapi vektor query berasal dari berkas tersimpan, bukan dihitung saat itu.

## Struktur

```
app.py                 antarmuka Streamlit
layar/searcher.py      mesin pencari: BM25, semantic, hybrid RRF, encoder query
layar/frame.py         merakit halaman dinding poster
layar/assets/          HTML, CSS, JS dinding poster
src/                   modul dari tugas 3 (preprocessing, indexing, BM25, semantic)
data/                  dataset, cache stem, peta t-SNE, URL poster, vektor query
embeddings/            embedding potongan teks
evaluation/            query dan hasil evaluasi
tools/make_query_vectors.py   membuat data/query_vectors.npz
tools/cek_vektor.py           memeriksa vektor tersimpan terhadap notebook
```
