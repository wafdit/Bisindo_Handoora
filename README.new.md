# Handoora: BISINDO Hand Gesture Recognition (Python prototype)

Prototipe Python untuk mengenali **Bahasa Isyarat Indonesia (BISINDO)** dari kamera memakai
**MediaPipe Hands** dan **scikit-learn**. Repo ini berisi skrip merekam data, melatih model, dan
mengujinya secara real-time. Aplikasi web Handoora (handoora.vercel.app) dibangun terpisah dari repo ini.

- **Level 1, abjad statis:** huruf A-Z dari 1 frame (127 fitur), model Random Forest.
- **Level 2, kata dinamis:** kata/frasa dari jendela 30 frame (30 x 127 = 3.810 fitur), model MLP,
  dengan *motion filter* agar tangan yang diam tidak dianggap sebagai gerakan.

> Status: prototipe riset. Data berasal dari **satu orang penanda** (lihat [Keterbatasan](#keterbatasan)).

## Dataset
Dataset landmark yang dipakai tersedia di Kaggle (CSV koordinat saja, tanpa gambar):
https://www.kaggle.com/datasets/wafiqaditiya/indonesian-sign-language-bisindo-dataset

| Nama di repo ini | Nama di Kaggle |
| :-- | :-- |
| `dataset_abjad_optimal.csv` | `bisindo_alphabet_landmarks.csv` |
| `dataset_kata_level2.csv` | `bisindo_words_sequences.csv` |
| `kata_label.csv` | `bisindo_words_labels.csv` (versi Kaggle punya header `id,word`) |

Versi Kaggle memiliki **baris header**, sedangkan `train_level2.py` dan `app_level2.py` membaca file
kata **tanpa header** (kolom pertama = id kata). Untuk melatih ulang dengan skrip di sini, hapus
baris header atau pakai file asli hasil rekaman.
File kata di Kaggle baru memuat 4 dari 9 kelas (id 0-3).

## Struktur repo
```
.
├── README.md
├── requirements.txt
├── kata_label.csv            # 9 kelas kata Level 2 (dipakai app_level2.py)
├── level1_alphabet/
│   ├── collect_alphabet.py   # rekam data huruf -> dataset_abjad_optimal.csv
│   ├── train_model.py        # latih Random Forest -> model_abjad.pkl
│   └── test_realtime.py      # uji kamera real-time
├── level2_words/
│   ├── app_level2.py         # rekam (K) + inferensi (N) kata, satu aplikasi
│   └── train_level2.py       # latih MLP -> model_kata_level2.pkl
├── tools/                    # utilitas dataset (edit konstanta di dalam skrip dulu)
│   ├── clean_dataset.py
│   ├── hapus_label.py
│   ├── undo_dataset.py
│   └── reset_kata.py
└── archive/                  # purwarupa awal, tidak perlu dijalankan
    ├── collect_words.py
    ├── train_words.py
    └── test_words.py
```
File data (`*.csv` hasil rekaman) dan model (`*.pkl`) **tidak** disimpan di repo (lihat `.gitignore`).

## Setup
Disarankan **Python 3.10** (3.9 sampai 3.11). Hindari 3.12+ karena MediaPipe 0.10.9 dan Protobuf
tidak punya paket yang cocok.

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Jalankan semua skrip dari folder utama repo**, karena file data dan model dibaca dari folder kerja:
```powershell
python level1_alphabet/collect_alphabet.py
```

## Level 1: abjad A-Z
1. **Rekam:** `python level1_alphabet/collect_alphabet.py`.
   Tombol: `R` mulai/henti rekam, `S` ganti huruf target, `Q` keluar. Hasil ke `dataset_abjad_optimal.csv`.
2. **Latih:** `python level1_alphabet/train_model.py` menghasilkan `model_abjad.pkl`.
3. **Uji:** `python level1_alphabet/test_realtime.py`.
   Prediksi dengan keyakinan di bawah 0,70 dianggap transisi. Huruf J dan Z memakai aturan gerak
   (lintasan jari), bukan model.

## Level 2: kata
1. `python level2_words/app_level2.py`.
   Tombol: `K` mode rekam (tekan `0`-`8` untuk merekam 30 frame ke `dataset_kata_level2.csv`),
   `N` mode inferensi, `Q` keluar. Daftar kata ada di `kata_label.csv`.
2. **Latih:** `python level2_words/train_level2.py` menghasilkan `model_kata_level2.pkl`.
3. Di mode inferensi, tangan yang hampir diam (gerak total < 0,08) ditampilkan sebagai
   `Diam / Bersiap...`, dan prediksi diterima bila keyakinan > 0,70.

## Utilitas dataset (`tools/`)
Skrip ini **mengubah file CSV secara langsung dan tidak bisa di-undo**. Buat salinan CSV dulu, lalu
sesuaikan konstanta di bagian atas skrip.

| Skrip | Fungsi |
| :-- | :-- |
| `clean_dataset.py` | Menghapus satu huruf (saat ini tertulis `'U'`) dari `dataset_abjad_2hands.csv` |
| `hapus_label.py` | Menghapus semua baris satu id kata (`TARGET_ID`, saat ini 5) dari `dataset_kata_level2.csv` |
| `undo_dataset.py` | Menghapus `HAPUS_X_TERAKHIR` baris terakhir dari `dataset_kata_level2.csv` |
| `reset_kata.py` | Menghapus baris berlabel **7** (kata "Apa" lama) dari `dataset_kata_level2.csv`; **bukan** mengosongkan seluruh data |

## Detail pengenalan
- **Detektor:** `mp.solutions.hands`, `max_num_hands=2`, `min_detection_confidence=0.6`,
  `min_tracking_confidence=0.4` saat merekam (0,25 untuk huruf di `test_realtime.py`).
- **Fitur per frame (127):** tiap landmark dikurangi pergelangan tangan lalu dibagi jarak pergelangan
  ke landmark 9 (pangkal jari tengah). Tangan diurutkan dari kiri ke kanan pada gambar yang
  sudah dicerminkan. Tangan kedua diisi 0 bila tidak ada, ditambah `num_hands`.
- **Model:** Random Forest (100 pohon) untuk huruf, MLP `(128, 64)` untuk kata.

## Hasil dan keterbatasan
- Pada dataset abjad (130.782 frame, 26 kelas), Random Forest mencapai sekitar **99,8% pada pembagian
  acak**. Angka itu terlalu optimistis karena frame yang berdekatan hampir identik. Pada pembagian
  menurut **urutan rekaman** (80% awal untuk latih, 20% akhir untuk uji, per huruf), akurasinya
  **96,33%**, dengan huruf B, F, Q, A, dan E paling sulit.
- Data hanya dari **satu penanda**, beberapa perangkat dan kondisi cahaya. Angka di atas **belum**
  mengukur kemampuan mengenali orang lain; itu perlu diuji dengan penanda baru.
- Dataset kata masih pilot (4 dari 9 kelas, sampel tidak seimbang), sehingga model kata belum
  layak dinilai akurasinya.
- Kamera dan pencahayaan memengaruhi kualitas deteksi tangan, sehingga hasil bisa berbeda di perangkat lain.

## Model terlatih
`.pkl` tidak ada di repo. Untuk membuatnya sendiri, ikuti langkah Latih di atas. File `.pkl` hanya
cocok dengan versi scikit-learn yang membuatnya (lihat `requirements.txt`).
**Jangan memuat file `.pkl` dari sumber yang tidak Anda percayai**: `pickle` dapat menjalankan kode saat dibuka.

## Tim
Tim **4 Pilar Telyu** (Telkom University), LOGICODIX 2026: Ranzyah Adinata Aldo Ala Alfreda,
Salman Baihaqi, Wafiq Aditiya Wiyono, Anisah Pulungan.

## Lisensi
Kode: belum ditentukan (tambahkan berkas `LICENSE`). Dataset di Kaggle: CC BY-NC 4.0.
