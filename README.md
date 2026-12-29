# Tugas 3 Temu Kembali Informasi: Semantic Search dan Hybrid Search (RRF)

Sistem pencarian untuk 300 artikel film Wikipedia Bahasa Indonesia yang membandingkan metode klasik (TF-IDF, VSM, BM25) dengan semantic search berbasis embedding Transformer dan hybrid search dengan Reciprocal Rank Fusion (RRF). Proyek ini melanjutkan Tugas 1 (pengumpulan data) dan Tugas 2 (mesin pencari klasik).

**Dashboard:** https://layar-film-wikipedia.streamlit.app/

## Daftar isi

1. [Ringkasan](#1-ringkasan)
2. [Struktur folder](#2-struktur-folder)
3. [Dataset](#3-dataset)
4. [Metode](#4-metode)
5. [Query dan ground truth](#5-query-dan-ground-truth)
6. [Hasil evaluasi](#6-hasil-evaluasi)
7. [Dashboard Layar Film (Streamlit)](#7-dashboard-layar-film-streamlit)
8. [Cara menjalankan](#8-cara-menjalankan)
9. [Lingkungan dan versi](#9-lingkungan-dan-versi)
10. [Keterbatasan](#10-keterbatasan)
11. [Pemecahan masalah](#11-pemecahan-masalah)
12. [Referensi](#12-referensi)

## 1. Ringkasan

| Komponen | Isi |
| --- | --- |
| Koleksi | 300 artikel film dari id.wikipedia.org (hasil Tugas 1) |
| Pembanding klasik | TF-IDF, VSM (cosine), BM25 dari Tugas 2 |
| Semantic search | `intfloat/multilingual-e5-base`, cosine similarity, skor dokumen MaxP |
| Pengayaan | Hybrid search: RRF atas peringkat BM25 dan semantic |
| Evaluasi | 20 query (10 berbasis metadata, 10 dinilai manual), P@5, P@10, R@5, R@10, MRR, MAP@10 |
| Prototipe | Dashboard Streamlit "Layar Film" (folder `deploy_streamlit`): dinding poster, hasil Top-K dengan skor dan teks penjelas, pembanding tiga metode, dan evaluasi |

Temuan utama pada 20 query:

- BM25 memperoleh rata-rata tertinggi pada P@5 (0,650), P@10 (0,510), R@10 (0,666), dan MAP@10 (0,650).
- Hybrid RRF memperoleh MRR tertinggi (0,842).
- Semantic search memperoleh P@5 0,580 dan MAP@10 0,464, lebih rendah daripada BM25 pada rata-rata keseluruhan.
- Hasil sangat bergantung pada jenis query. BM25 jauh lebih baik pada query kata kunci dan metadata (kelompok A). Pada query bahasa alami (kelompok B) selisihnya kecil dan tidak konsisten. Semantic lebih tinggi daripada BM25 pada 5 dari 10 query kelompok B, dengan keunggulan terbesar pada "film kartun untuk ditonton anak-anak".
- Dari 20 query ini tidak dapat disimpulkan bahwa satu metode selalu lebih baik.

## 2. Struktur folder

```
tugas3_ir/
├── README.md
├── requirements.txt                    lingkungan untuk notebook
├── Tugas3_IR_Semantic_Search.ipynb     notebook utama (eksperimen dan evaluasi)
├── uji_statistik.py                    uji berpasangan pada AP@10 (bagian 6.6)
├── data/
│   ├── dataset_crawling_ir.csv         dataset hasil Tugas 1 (300 dokumen, 19 kolom)
│   ├── dataset_preprocessed.csv        hasil praproses untuk metode klasik
│   ├── peta_film.json                  koordinat 2D film untuk dinding poster
│   └── stem_cache.json                 cache stemming Sastrawi
├── src/
│   ├── config.py                       konstanta dan parameter (BM25, lead boost, field indeks)
│   ├── preprocessing.py                normalisasi, stopword, stemming, penyusunan teks dokumen
│   ├── indexing.py                     inverted index
│   ├── tfidf_retrieval.py              TF-IDF dan VSM
│   ├── bm25.py                         BM25
│   ├── search_engine.py                mesin pencari klasik (Tugas 2)
│   ├── semantic.py                     chunking, embedding, pencarian MaxP, RRF
│   └── evaluation3.py                  P@K, R@K, MRR, AP, MAP
├── evaluation/
│   ├── queries_task3.csv               20 query dan ground truth
│   ├── hasil_evaluasi_task3.csv        metrik per query dan per metode
│   ├── ringkasan_evaluasi_task3.csv    rata-rata metrik per metode
│   ├── hasil_ablasi_task3.csv          eksperimen pendukung (lead vs MaxP, nilai k RRF)
│   ├── hasil_uji_statistik_task3.csv   keluaran uji_statistik.py
│   ├── grafik_metrik.png               grafik metrik dari notebook
│   └── heatmap_ap10.png                AP@10 per query dan metode, dari notebook
├── embeddings/                         cache embedding (dibuat oleh notebook, lihat bagian 8)
├── docs/                               gambar untuk README
└── deploy_streamlit/                   dashboard Layar Film (berdiri sendiri, siap deploy)
    ├── app.py                          antarmuka Streamlit
    ├── requirements.txt                dependensi dashboard
    ├── layar/                          mesin pencari dashboard dan aset dinding poster
    ├── src/, data/, embeddings/, evaluation/   salinan yang dibutuhkan dashboard
    └── tools/                          make_query_vectors.py dan cek_vektor.py
```

Modul klasik di `src/` (`boolean_retrieval.py`, `language_query.py`, `evaluation.py`) berasal dari Tugas 2 dan dipertahankan agar mesin klasik berjalan identik.

## 3. Dataset

Koleksi diambil dari id.wikipedia.org pada tanggal 14 Oktober 2026 (Tugas 1) dan dipakai apa adanya tanpa penambahan atau pengurangan dokumen.

| Properti | Nilai |
| --- | --- |
| Jumlah dokumen | 300 (`doc_id` D1 sampai D300, unik) |
| Jumlah kolom | 19 |
| Kolom | `doc_id`, `title`, `url`, `content`, `crawl_date`, `release_year`, `genre`, `country`, `director`, `cast`, `writer`, `language`, `running_minutes`, `production_company`, `distributor`, `producer`, `composer`, `categories`, `word_count` |
| Teks yang diindeks | `title` dan `content` |
| Rentang tahun rilis | 1925 sampai 2026 (sebagian besar 2021 sampai 2025) |
| Term unik pada indeks klasik | 14.835 |

Statistik jumlah kata per dokumen:

| Rata-rata | Simpangan baku | Minimum | Kuartil 1 | Median | Kuartil 3 | Maksimum |
| --- | --- | --- | --- | --- | --- | --- |
| 705,2 | 1.121,2 | 50 | 89,8 | 231,5 | 928,8 | 9.076 |

Distribusinya miring ke kanan: sebagian besar artikel pendek dan sedikit artikel sangat panjang. Karena itu artikel dipotong menjadi chunk untuk semantic search.

![Gambaran dataset](docs/gambar_dataset.png)

Genre dan negara bersifat multinilai, sehingga satu dokumen dapat dihitung pada lebih dari satu genre atau negara. Lima negara terbanyak adalah Amerika Serikat (88), Britania Raya (44), India (34), Prancis (29), dan Jepang (27). Genre terbanyak adalah drama (103), komedi (63), aksi (46), horor (42), dan romantis (33).

## 4. Metode

### 4.1 Metode klasik (Tugas 2)

Praproses: normalisasi huruf, tokenisasi, penghapusan stopword, dan stemming Sastrawi dengan cache. Kalimat pembuka artikel diberi bobot tambahan (`LEAD_BOOST = 3`), dan kolom `country` serta `genre` dikenali sebagai frasa. Peringkat dihitung dengan TF-IDF, VSM (cosine), dan BM25 (k1 = 1,2; b = 0,75).

### 4.2 Semantic search

1. Isi artikel dipecah menjadi chunk 150 kata, maksimum 12 chunk per dokumen, dan judul film ditambahkan di awal setiap chunk. Hasilnya 1.243 chunk (median 2, maksimum 12 chunk per dokumen).
2. Setiap chunk diberi awalan `passage: ` dan diubah menjadi vektor 768 dimensi oleh `intfloat/multilingual-e5-base`. Query diberi awalan `query: ` dan memakai model yang sama.
3. Vektor dinormalisasi, sehingga cosine similarity sama dengan perkalian titik.
4. Skor dokumen adalah skor chunk terbaik (MaxP). Dokumen diurutkan menurun dan Top-K ditampilkan beserta skornya.

Teks tidak distem dan stopword tidak dihapus untuk semantic search, karena model dilatih pada teks alami.

### 4.3 Hybrid search (RRF)

Skor BM25 dan cosine berbeda skala, sehingga penggabungan dilakukan pada peringkat:

```
RRF(d) = jumlah dari 1 / (k + peringkat_r(d))   untuk setiap daftar r (BM25 dan semantic)
```

dengan k = 60 dan 100 dokumen teratas dari tiap daftar. Skor RRF hanya bermakna untuk pengurutan.

### 4.4 Metrik

P@K, R@K (K = 5 dan 10), MRR, dan MAP@10 (Average Precision pada 10 teratas dinormalisasi dengan min(jumlah relevan, 10)). Peringkat dihitung sampai kedalaman 100, dan semua metode memakai query serta ground truth yang sama.

## 5. Query dan ground truth

Berkas lengkap: `evaluation/queries_task3.csv`.

**Kelompok A (Q01 sampai Q10)** adalah query Tugas 2 dengan ground truth dari metadata (genre, negara, sutradara, tahun, atau perusahaan produksi). Kelompok ini cenderung berupa kata kunci dan menguntungkan metode leksikal.

**Kelompok B (M01 sampai M10)** adalah query bahasa alami dengan kosakata yang berbeda dari artikel. Dokumen relevan ditentukan secara manual dengan membaca kalimat pembuka dan memeriksa isi artikel.

| ID | Query | Relevan |
| --- | --- | --- |
| Q01 | film horor Indonesia | 9 |
| Q02 | film animasi Jepang | 19 |
| Q03 | film aksi Hong Kong | 9 |
| Q04 | film perang | 9 |
| Q05 | film komedi romantis | 10 |
| Q06 | Marvel Studios | 4 |
| Q07 | film tahun 2019 | 12 |
| Q08 | Hanung Bramantyo | 2 |
| Q09 | film mata-mata | 6 |
| Q10 | film Thailand | 12 |
| M01 | tokoh bertopeng dengan kekuatan luar biasa | 6 |
| M02 | bertahan hidup setelah wabah dan kiamat | 7 |
| M03 | kisah hidup tokoh nyata yang difilmkan | 13 |
| M04 | atlet dan pertandingan olahraga | 6 |
| M05 | agen rahasia dan spionase | 10 |
| M06 | kelompok mafia dan kejahatan terorganisir | 7 |
| M07 | pertempuran tentara dalam perang | 10 |
| M08 | perayaan Natal | 2 |
| M09 | konflik Israel dan Palestina | 4 |
| M10 | film kartun untuk ditonton anak-anak | 23 |

## 6. Hasil evaluasi

### 6.1 Seluruh query (20 query)

| Metode | P@5 | P@10 | R@5 | R@10 | MRR | MAP@10 |
| --- | --- | --- | --- | --- | --- | --- |
| TF-IDF | 0,560 | 0,430 | 0,432 | 0,595 | 0,718 | 0,543 |
| VSM | 0,620 | 0,450 | 0,476 | 0,614 | 0,782 | 0,590 |
| BM25 | 0,650 | 0,510 | 0,472 | 0,666 | 0,823 | 0,650 |
| Semantic (E5) | 0,580 | 0,425 | 0,418 | 0,551 | 0,760 | 0,464 |
| Hybrid RRF | 0,640 | 0,480 | 0,460 | 0,627 | 0,842 | 0,596 |

![Grafik metrik](docs/grafik_metrik.png)

AP@10 setiap metode pada setiap query (garis merah memisahkan kelompok A dan B). Tidak ada metode yang menang di semua query: *Semantic Search* gagal pada Q09 (0,00) tetapi paling baik pada M10 (0,42), sedangkan M03 hampir tidak terjawab oleh semua metode.

![Heatmap AP@10 per query](docs/heatmap_ap10.png)

### 6.2 Per kelompok query

Kelompok A (ground truth metadata):

| Metode | P@5 | P@10 | R@5 | R@10 | MRR | MAP@10 |
| --- | --- | --- | --- | --- | --- | --- |
| TF-IDF | 0,680 | 0,540 | 0,469 | 0,684 | 0,862 | 0,661 |
| VSM | 0,720 | 0,560 | 0,510 | 0,690 | 0,848 | 0,705 |
| BM25 | 0,860 | 0,710 | 0,571 | 0,834 | 0,950 | 0,874 |
| Semantic (E5) | 0,660 | 0,530 | 0,444 | 0,621 | 0,786 | 0,556 |
| Hybrid RRF | 0,820 | 0,620 | 0,532 | 0,721 | 0,950 | 0,762 |

Kelompok B (penilaian manual):

| Metode | P@5 | P@10 | R@5 | R@10 | MRR | MAP@10 |
| --- | --- | --- | --- | --- | --- | --- |
| TF-IDF | 0,440 | 0,320 | 0,396 | 0,506 | 0,573 | 0,424 |
| VSM | 0,520 | 0,340 | 0,442 | 0,537 | 0,717 | 0,476 |
| BM25 | 0,440 | 0,310 | 0,373 | 0,497 | 0,696 | 0,426 |
| Semantic (E5) | 0,500 | 0,320 | 0,392 | 0,480 | 0,733 | 0,373 |
| Hybrid RRF | 0,460 | 0,340 | 0,388 | 0,533 | 0,733 | 0,429 |

Jumlah query dengan AP@10 tertinggi (seri dihitung untuk semua metode yang seri):

| Kelompok | TF-IDF | VSM | BM25 | Semantic | Hybrid |
| --- | --- | --- | --- | --- | --- |
| A | 2 | 5 | 6 | 1 | 5 |
| B | 4 | 3 | 2 | 5 | 1 |

### 6.3 Contoh query yang hasilnya berbeda

| Query | AP@10 BM25 | AP@10 Semantic | AP@10 Hybrid | Penjelasan singkat |
| --- | --- | --- | --- | --- |
| M10, film kartun untuk ditonton anak-anak | 0,15 | 0,42 | 0,21 | Kata "kartun" dan "anak-anak" jarang dipakai artikel animasi. Semantic menjangkau Shaun the Sheep, Ladybug & Cat Noir, dan Despicable Me. |
| M06, kelompok mafia dan kejahatan terorganisir | 0,00 | 0,13 | 0,08 | BM25 tidak menemukan dokumen relevan pada 5 teratas. Semantic menemukan dua. Nilainya tetap rendah untuk semua metode. |
| Q09, film mata-mata | 0,92 | 0,00 | 0,12 | Query pendek yang menyerupai nilai metadata genre. Semantic tidak mengembalikan dokumen relevan pada 5 teratas. |
| Q08, Hanung Bramantyo | 1,00 | 0,37 | 1,00 | Nama diri cocok dengan token eksak. Semantic menempatkan dua dokumen relevan pada peringkat 3 dan 5. |

### 6.4 Eksperimen pendukung

Eksperimen ini hanya untuk memahami perilaku sistem, bukan memilih parameter pada data uji. Konfigurasi utama (MaxP dan k = 60) ditetapkan sebelum evaluasi.

| Konfigurasi | P@5 | P@10 | R@5 | R@10 | MRR | MAP@10 |
| --- | --- | --- | --- | --- | --- | --- |
| Semantic, chunk pertama saja | 0,580 | 0,445 | 0,426 | 0,567 | 0,869 | 0,511 |
| Semantic, MaxP (utama) | 0,580 | 0,425 | 0,418 | 0,551 | 0,760 | 0,464 |
| RRF k = 10 | 0,690 | 0,500 | 0,493 | 0,649 | 0,864 | 0,623 |
| RRF k = 60 (utama) | 0,640 | 0,480 | 0,460 | 0,627 | 0,842 | 0,596 |
| RRF k = 100 | 0,640 | 0,475 | 0,460 | 0,620 | 0,833 | 0,591 |

### 6.5 Catatan interpretasi

- Skor cosine semantic berada pada rentang sempit (misalnya 0,8135 sampai 0,8265 untuk lima teratas pada M10), dan tidak sebanding dengan skor BM25 atau RRF.
- Indeks klasik memakai penanganan frasa untuk `genre` dan `country` serta bobot kalimat pembuka, sedangkan indeks semantik hanya memuat judul dan isi artikel. Ini ikut menjelaskan keunggulan BM25 pada kelompok A.
- Semantic search mengukur kedekatan vektor yang dipelajari model, bukan pemahaman makna seperti manusia. Pada M01 ("tokoh bertopeng dengan kekuatan luar biasa") tiga dari lima hasil teratas tidak relevan.

### 6.6 Uji berpasangan pada AP@10 per query

Selisih AP@10 per query (20 query) diuji dengan interval kepercayaan 95% hasil bootstrap (10.000 kali, seed 42) dan uji peringkat bertanda Wilcoxon. Dengan tujuh pasangan, ambang Bonferroni sekitar 0,0071.

| Pasangan (A - B) | Menang | Seri | Kalah | Selisih rata-rata | CI 95% | p Wilcoxon |
| --- | --- | --- | --- | --- | --- | --- |
| Semantic - BM25 | 5 | 2 | 13 | -0,1855 | [-0,3104; -0,0679] | 0,0096 |
| Hybrid - BM25 | 9 | 4 | 7 | -0,0543 | [-0,1522; 0,0153] | 0,660 |
| Hybrid - Semantic | 14 | 2 | 4 | +0,1312 | [0,0507; 0,2207] | 0,0050 |
| Semantic - VSM | 7 | 2 | 11 | -0,1259 | [-0,2907; 0,0362] | 0,1701 |
| BM25 - VSM | 7 | 6 | 7 | +0,0596 | [-0,0321; 0,1687] | 0,7299 |
| BM25 - TF-IDF | 11 | 4 | 5 | +0,1074 | [0,0127; 0,2140] | 0,0557 |
| Hybrid - VSM | 7 | 4 | 9 | +0,0052 | [-0,1264; 0,1360] | 0,7563 |

Tabel ini dihasilkan oleh `python uji_statistik.py` (keluaran disimpan di `evaluation/hasil_uji_statistik_task3.csv`). Hanya Hybrid > Semantic yang tetap signifikan setelah koreksi Bonferroni. Semantic < BM25 bersifat indikatif. Nilai p yang besar berarti 20 query tidak cukup untuk membedakan metode, bukan bahwa metodenya setara.

## 7. Dashboard Layar Film (Streamlit)

Dashboard ada di folder `deploy_streamlit` dan memakai mesin pencari yang sama dengan notebook (`src/`), sehingga skor yang tampil identik dengan keluaran notebook untuk query yang sama.

Fitur:

- **Beranda.** Kotak query, enam contoh query, dan dinding poster 284 film (film yang posternya tidak tersedia tidak ditampilkan). Poster dimuat dari Wikipedia dan disusun menurut kemiripan isi artikel. Legenda genre di bawah dinding dapat dipakai untuk menyaring, dengan tombol "Semua" untuk mengembalikan.
- **Hasil pencarian.** Film yang ditemukan ditarik keluar dari dinding menjadi deretan poster yang dapat digeser. Tab metode (Semantic E5, BM25, Hybrid RRF) dan pilihan Top-5 atau Top-10 tersedia di atas hasil. Setiap hasil menampilkan peringkat, skor, potongan teks paling mirip, dan posisinya pada ketiga daftar.
- **Query uji evaluasi.** Pilihan satu dari 20 query evaluasi menandai film relevan pada dinding dengan garis putus-putus, sehingga hasil tiap metode dapat dibandingkan dengan ground truth.
- **Bandingkan metode.** Hasil ketiga metode ditampilkan berdampingan.
- **Evaluasi.** Grafik dan tabel metrik lima metode pada 20 query, dibaca dari `evaluation/hasil_evaluasi_task3.csv`.
- **Cara kerja.** Penjelasan singkat tiap metode, kekuatan, dan kelemahannya.

Skor antarmetode tidak sebanding karena skalanya berbeda (BM25, cosine, dan RRF).

Tangkapan layar berikut memakai query "film kartun untuk ditonton anak-anak" (M10). Skor yang tampil identik dengan keluaran notebook.

**Beranda dan dinding poster**

![Beranda Layar Film](docs/layar_film_beranda.jpg)

**Hasil pencarian (Semantic E5)**

![Hasil pencarian](docs/layar_film_hasil.jpg)

**Perbandingan tiga metode**

![Perbandingan metode](docs/layar_film_bandingkan.jpg)

**Tab Evaluasi**

![Tab Evaluasi](docs/layar_film_evaluasi.jpg)

### Versi ringan untuk deploy

Model E5 (torch, sekitar 1 GB unduhan) tidak dimuat di Streamlit Community Cloud. Pencarian BM25 selalu berjalan langsung. Vektor query untuk Semantic dan Hybrid diambil dari `deploy_streamlit/data/query_vectors.npz`, yang dihitung sekali di komputer sendiri. Query di luar berkas itu hanya dijawab BM25 di Cloud. Di komputer lokal dengan `sentence-transformers` terpasang, semua query dihitung langsung oleh model. Rincian ada di `deploy_streamlit/README.md`.

## 8. Cara menjalankan

Semua perintah dijalankan dari folder `tugas3_ir`.

### 8.1 Persiapan lingkungan (Windows, PowerShell)

```powershell
cd D:\Documents\SEMESTER7\IR\tugas3_ir
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Berkas ini memuat dependensi notebook. Dashboard memiliki berkas sendiri (`deploy_streamlit/requirements.txt`, lihat bagian 8.2).

Jika PowerShell menolak mengaktifkan `.venv`, jalankan sekali `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, atau pakai `.venv\Scripts\activate.bat` pada Command Prompt. Di Linux atau macOS, aktifkan dengan `source .venv/bin/activate`.

PyTorch versi CPU sudah cukup. Untuk GPU NVIDIA, pasang PyTorch sesuai versi CUDA di pytorch.org sebelum `pip install -r requirements.txt`.

### 8.2 Menjalankan dashboard

Dari folder `deploy_streamlit`, dengan lingkungan yang sama:

```powershell
cd deploy_streamlit
pip install -r requirements.txt
streamlit run app.py
```

Buka alamat yang ditampilkan di terminal (biasanya `http://localhost:8501`). Jika port itu dipakai aplikasi lain, tambahkan `--server.port 8502`.

Dashboard membutuhkan Streamlit 1.68 atau lebih baru. Embedding potongan teks dibaca dari `deploy_streamlit/embeddings/`, yang merupakan salinan dari `embeddings/` hasil notebook. Jika notebook menghitung ulang embedding, salin kedua berkas di `embeddings/` ke `deploy_streamlit/embeddings/`.

Vektor query tersimpan dibuat dengan:

```powershell
python tools/make_query_vectors.py
python tools/cek_vektor.py
```

Perintah kedua memeriksa bahwa vektor tersimpan menghasilkan AP@10 Semantic yang sama dengan notebook untuk ke-20 query. Model E5 diunduh dari Hugging Face Hub pada pemakaian pertama (butuh internet, sekitar 1 GB), dan embedding 1.243 chunk memakan sekitar 241 detik pada CPU bila dihitung dari awal oleh notebook.

Tab Evaluasi membaca `evaluation/hasil_evaluasi_task3.csv`, yang dibuat saat notebook dijalankan.

### 8.3 Menjalankan notebook

Di VS Code atau Jupyter lokal:

1. Buka `Tugas3_IR_Semantic_Search.ipynb` dan pilih kernel dari `.venv`.
2. Jalankan semua sel berurutan (Run All). Sel pembuatan embedding memakan waktu sekitar 4 menit pada CPU.
3. Hasil tersimpan di `evaluation/` (`hasil_evaluasi_task3.csv`, `ringkasan_evaluasi_task3.csv`, `hasil_ablasi_task3.csv`, `grafik_metrik.png`, `heatmap_ap10.png`) dan di `embeddings/`. Tab Evaluasi pada dashboard memakai salinan berkas evaluasi di `deploy_streamlit/evaluation/`.

Di Google Colab: unggah isi folder proyek (misalnya sebagai zip lalu diekstrak), pindah ke folder tersebut dengan `%cd`, pilih runtime GPU (opsional), lalu jalankan semua sel. Unduh folder `evaluation/` dan `embeddings/` setelah selesai agar hasilnya tidak hilang saat sesi berakhir.

Notebook menyertakan prototipe interaktif berbasis `ipywidgets` untuk mencoba query langsung di notebook.

### 8.4 Mereproduksi evaluasi

Evaluasi bersifat deterministik: query dan ground truth tetap di `evaluation/queries_task3.csv`, dan tidak ada proses acak. Dengan model, versi pustaka, dan dataset yang sama, angka pada bagian 6 akan sama. Perbedaan versi `sentence-transformers` atau `torch` dapat menggeser skor cosine pada digit terakhir.

## 9. Lingkungan dan versi

Versi yang dipakai pada eksekusi yang menghasilkan semua angka di README ini:

| Komponen | Versi |
| --- | --- |
| Python | 3.14.3 |
| sentence-transformers | 6.3.0 |
| torch | 2.16.0 (CPU) |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| Sastrawi | 1.0.1 |
| Perangkat | CPU, tanpa GPU |

| Parameter | Nilai |
| --- | --- |
| Model | `intfloat/multilingual-e5-base` (Hugging Face Hub) |
| Dimensi vektor | 768 |
| Panjang chunk | 150 kata, maksimum 12 per dokumen |
| Skor dokumen | MaxP |
| Kemiripan | Cosine (vektor ternormalisasi) |
| BM25 | k1 = 1,2; b = 0,75 |
| Lead boost | 3 |
| RRF | k = 60, 100 teratas per daftar |
| K evaluasi | 5 dan 10 |

## 10. Keterbatasan

- Hanya 20 query, 10 per kelompok. Uji statistik berpasangan (bagian 6.6) dilakukan tanpa koreksi pembandingan ganda sehingga hanya indikatif, dan selisih kecil antarmetode belum tentu stabil.
- Penilaian relevansi kelompok B dilakukan oleh satu penilai dan sebagian dapat diperdebatkan. Tidak ada ukuran kesepakatan antarpenilai.
- Ground truth kelompok A berasal dari metadata, sehingga dokumen relevan yang tidak tercatat pada metadata dihitung tidak relevan.
- Koleksi kecil (300 dokumen) dan satu domain. Hasil tidak dapat digeneralisasi ke koleksi lain.
- Hanya satu model embedding yang diuji, tanpa fine-tuning.
- Masukan indeks klasik dan semantik tidak sepenuhnya setara (lihat bagian 6.5).

## 11. Pemecahan masalah

| Gejala | Penyebab dan solusi |
| --- | --- |
| Port 8501 menampilkan aplikasi lain | Port sudah dipakai. Jalankan dengan `--server.port 8502`. |
| Dashboard error `st.iframe` atau tampilan tab rusak | Streamlit terlalu lama. Jalankan `pip install -U "streamlit>=1.68"`. |
| Semantic atau Hybrid tidak aktif untuk sebuah query | Vektor query itu tidak ada di `data/query_vectors.npz` dan model lokal tidak terpasang. Tambahkan query ke `data/query_tambahan.txt` lalu jalankan `python tools/make_query_vectors.py`. |
| `ModuleNotFoundError: src` | Jalankan dari folder `tugas3_ir`, bukan dari `src/`. Pada notebook, pastikan sel pertama sudah mengatur direktori kerja. |
| Unduhan model gagal atau lambat | Periksa koneksi ke huggingface.co. Model hanya diunduh sekali dan disimpan di cache Hugging Face. |
| Tab Evaluasi menampilkan "Hasil evaluasi belum ada" | Jalankan notebook sampai bagian ekspor hasil agar `evaluation/hasil_evaluasi_task3.csv` terbentuk. |
| Perhitungan embedding lama | Normal pada CPU (sekitar 4 menit). Sekali selesai, hasilnya di-cache. |
| `Activate.ps1` ditolak | Lihat bagian 8.1 tentang `Set-ExecutionPolicy`. |

## 12. Referensi

- Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. SIGIR 2009.
- Manning, C. D., Raghavan, P., & Schütze, H. (2008). Introduction to Information Retrieval. Cambridge University Press.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. EMNLP-IJCNLP 2019.
- Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. Foundations and Trends in Information Retrieval, 3(4).
- Wang, L., dkk. (2022). Text embeddings by weakly-supervised contrastive pre-training. arXiv:2212.03533.
- Dokumentasi Sentence-Transformers: https://www.sbert.net
