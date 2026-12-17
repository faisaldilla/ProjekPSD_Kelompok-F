# Klasifikasi Dropout Mahasiswa: Perbandingan Algoritma Logistic Regression dan Random Forest

Proyek akhir mata kuliah **Pengantar Sains Data**, Kelompok F, Program Studi Statistika, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Jenderal Soedirman, Purwokerto, 2026.

## Deskripsi Singkat Proyek

Putus studi (*dropout*) berdampak pada mahasiswa maupun institusi, sehingga identifikasi risiko lebih awal dapat membantu pendampingan akademik, konseling, atau informasi bantuan pembiayaan. Proyek ini membandingkan dua algoritma klasifikasi, yaitu **Logistic Regression** dan **Random Forest**, untuk memprediksi risiko putus studi mahasiswa secara biner (0 = tidak dropout, 1 = dropout).

Alur analisis mencakup eksplorasi data (EDA), pemeriksaan missing value dan duplikat, pemilihan fitur, encoding, imputasi, standardisasi, pembagian data latih dan uji, penyeimbangan kelas dengan SMOTENC, pemodelan, hyperparameter tuning dengan GridSearchCV dan StratifiedKFold lima fold, evaluasi, analisis overfitting, serta penentuan model terbaik. Seluruh analisis dikerjakan dengan Python dan Scikit-learn di Google Colab.

**Tujuan proyek:**
1. Mengidentifikasi karakteristik dan kualitas dataset melalui EDA.
2. Menyiapkan data melalui pembersihan, imputasi, encoding, pemilihan fitur, dan standardisasi.
3. Membangun dan mengoptimalkan model Logistic Regression dan Random Forest.
4. Membandingkan performa dan kemampuan generalisasi kedua model.
5. Menentukan model yang paling sesuai berdasarkan hasil evaluasi.

> Prediksi model adalah informasi pendukung dan bukan keputusan administratif mengenai kelanjutan studi mahasiswa.

## Dataset

| Aspek | Keterangan |
|---|---|
| Nama | Student Dropout Prediction Dataset |
| Sumber | [Kaggle, akun meharshanali](https://www.kaggle.com/datasets/meharshanali/student-dropout-prediction-dataset) |
| Nama berkas | `student_dropout_dataset_v3.csv` |
| Jumlah observasi | 10.000 (dataset awal) dan 5.000 (sampel analisis, acak berstrata, `random_state=42`) |
| Jumlah variabel | 19 |
| Target | `Dropout` (0 = tidak dropout, 1 = dropout) |
| Prediktor yang dipakai | `GPA`, `Attendance_Rate`, `Assignment_Delay_Days`, `Study_Hours_per_Day`, `Stress_Index` (numerik), `Part_Time_Job`, `Internet_Access` (kategorik) |
| Jenis data | Sekunder, tabular |

Dataset berasal dari Kaggle dan belum tentu mewakili populasi mahasiswa pada suatu institusi. Asal data (sintetis atau observasional) tidak diketahui pasti dari sumbernya, sehingga hasil perlu ditafsirkan dengan hati-hati. Hak cipta dataset dimiliki pemilik aslinya.

## Anggota Kelompok

| No | Nama | NIM | Tugas |
|---|---|---|---|
| 1 | Fatmawaty Dwi Yunianti | K1D025013 | Dataset, Bab IV, dan Lampiran |
| 2 | Faisal Syafiq Dilla | K1D025017 | GitHub, Bab II, Bab III, dan Daftar Pustaka |
| 3 | Pradnya Ayu Areta | K1D025020 | Bab I, Bab III, dan Bab V |
| 4 | Tricia Natalia | K1D025042 | Kode Python, Bab IV, dan Lampiran |

Bukti kontribusi setiap anggota dapat dilihat pada riwayat commit di tab **Commits** repositori ini.

## Struktur Repositori

```
ProjekPSD_Kelompok-F/
├── README.md
├── .gitignore
├── student_dropout_dataset_v3.csv
└── OUTPUT PROJECT/
    ├── PSDS.ipynb
    ├── PSD Kelompok F.pdf
    └── PPT_Projek PSD KELOMPOK F.pdf
```

| Berkas | Isi |
|---|---|
| `student_dropout_dataset_v3.csv` | Dataset dari Kaggle |
| `OUTPUT PROJECT/PSDS.ipynb` | Notebook berisi seluruh kode dan output analisis |
| `OUTPUT PROJECT/PSD Kelompok F.pdf` | Laporan akhir Bab I sampai Bab V beserta lampiran (dokumentasi AI dan pembagian tugas) |
| `OUTPUT PROJECT/PPT_Projek PSD KELOMPOK F.pdf` | Slide presentasi |

## Petunjuk Menjalankan Notebook

### Opsi 1. Google Colab (disarankan)

1. Buka notebook di Google Colab: [PSDS.ipynb di Colab](https://colab.research.google.com/github/faisaldilla/ProjekPSD_Kelompok-F/blob/main/OUTPUT%20PROJECT/PSDS.ipynb).
2. Pilih menu **Runtime**, lalu **Run all**.
3. Notebook mengunduh dataset langsung dari Kaggle memakai library `kagglehub`, jadi tidak perlu mengunggah berkas CSV. Jika Kaggle meminta autentikasi, ikuti instruksi login yang muncul pada sel unduhan.

### Opsi 2. Menjalankan di komputer sendiri

1. Pastikan Python 3.9 atau lebih baru sudah terpasang.
2. Kloning repositori.
   ```bash
   git clone https://github.com/faisaldilla/ProjekPSD_Kelompok-F.git
   cd ProjekPSD_Kelompok-F
   ```
3. Buat virtual environment dan pasang library.
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install kagglehub pandas numpy matplotlib seaborn scikit-learn imbalanced-learn jupyter
   ```
4. Jalankan Jupyter lalu buka notebook `OUTPUT PROJECT/PSDS.ipynb`.
   ```bash
   jupyter notebook
   ```
5. Pilih **Kernel**, lalu **Restart & Run All**.

Jika ingin memakai berkas CSV yang sudah ada di repositori, ubah path pada sel pembacaan data ke `student_dropout_dataset_v3.csv` agar tidak mengunduh ulang dari Kaggle.

### Library yang digunakan

| Library | Fungsi |
|---|---|
| kagglehub | Mengunduh dataset dari Kaggle |
| pandas, numpy | Manipulasi data dan statistik |
| matplotlib, seaborn | Visualisasi |
| scikit-learn | Pembagian data, pipeline, imputasi, standardisasi, model, tuning, dan evaluasi |
| imbalanced-learn | SMOTENC dan pipeline penyeimbangan kelas |

Seluruh proses acak memakai `random_state=42` agar hasil dapat direproduksi.

## Alur Notebook

1. Import library dan mengunduh dataset dari Kaggle
2. Pengambilan sampel acak berstrata 5.000 observasi
3. Eksplorasi data, statistik deskriptif, dan visualisasi
4. Pemeriksaan missing value dan data duplikat
5. Pembersihan data dan pemilihan tujuh prediktor
6. Encoding biner, imputasi median, dan standardisasi
7. Pembagian data latih (4.000) dan data uji (1.000) secara stratifikasi
8. Penyeimbangan kelas dengan SMOTENC pada data latih (dalam pipeline)
9. Pemodelan Logistic Regression dan Random Forest
10. Hyperparameter tuning dengan GridSearchCV dan StratifiedKFold lima fold (skor F1)
11. Evaluasi (accuracy, precision, recall, F1-score, confusion matrix)
12. Analisis overfitting, perbandingan model, dan penentuan model terbaik

## Ringkasan Hasil

Evaluasi pada data uji (1.000 observasi):

| Metrik | Logistic Regression + SMOTENC | Random Forest + SMOTENC |
|---|---|---|
| Accuracy | 0,7400 | 0,7550 |
| Precision | 0,4668 | 0,4844 |
| Recall | 0,7489 | 0,6596 |
| F1-score | 0,5752 | 0,5586 |
| True Positive | 176 | 155 |
| False Negative | 59 | 80 |

- Random Forest unggul pada accuracy dan precision, sedangkan Logistic Regression unggul pada recall dan F1-score.
- Random Forest menunjukkan indikasi overfitting (F1-score turun dari 0,7215 pada data latih menjadi 0,5586 pada data uji), sedangkan Logistic Regression lebih stabil.
- **Model terbaik: Logistic Regression dengan SMOTENC**, karena mendeteksi lebih banyak mahasiswa dropout dan lebih stabil. Precision sebesar 0,4668 menunjukkan masih banyak peringatan yang tidak tepat, sehingga hasil prediksi perlu ditinjau oleh pihak berwenang.

Pembahasan lengkap ada pada Bab IV dan Bab V laporan akhir.

## Dokumen dan Tautan Penting

| Dokumen | Tautan |
|---|---|
| Repositori GitHub | https://github.com/faisaldilla/ProjekPSD_Kelompok-F |
| Dataset Kaggle | https://www.kaggle.com/datasets/meharshanali/student-dropout-prediction-dataset |
| Google Colab | https://colab.research.google.com/github/faisaldilla/ProjekPSD_Kelompok-F/blob/main/OUTPUT%20PROJECT/PSDS.ipynb |
| Notebook proyek | https://github.com/faisaldilla/ProjekPSD_Kelompok-F/blob/main/OUTPUT%20PROJECT/PSDS.ipynb |
| Laporan akhir | https://github.com/faisaldilla/ProjekPSD_Kelompok-F/blob/main/OUTPUT%20PROJECT/PSD%20Kelompok%20F.pdf |
| Slide presentasi | https://github.com/faisaldilla/ProjekPSD_Kelompok-F/blob/main/OUTPUT%20PROJECT/PPT_Projek%20PSD%20KELOMPOK%20F.pdf |
| Dokumentasi penggunaan AI | Lampiran 2 pada laporan akhir |
| Pembagian tugas | Lampiran 3 pada laporan akhir |
| Riwayat commit setiap anggota | https://github.com/faisaldilla/ProjekPSD_Kelompok-F/commits |
| Percakapan AI yang digunakan | Lampiran 2 pada laporan akhir |

## Penggunaan AI

Penggunaan AI selama proyek (ChatGPT dan Claude) didokumentasikan lengkap dengan tujuan, prompt, tautan percakapan, dan bentuk modifikasinya pada Lampiran 2 laporan akhir.

## Keterbatasan

- Analisis memakai 5.000 dari 10.000 observasi dan tujuh dari 18 variabel potensial, sesuai ketetapan program dan bukan hasil pengujian ukuran sampel optimal.
- Ruang hyperparameter Random Forest masih terbatas (`max_depth` dan `min_samples_leaf`).
- Pengaruh SMOTENC belum dibandingkan dengan skenario tanpa resampling atau pembobotan kelas.
- Penelitian bersifat prediktif dan tidak membuktikan hubungan sebab-akibat.

## Referensi

Daftar pustaka lengkap tersedia pada laporan akhir.

## Lisensi

Kode pada repositori ini dibuat untuk keperluan akademik. Dataset mengikuti lisensi asli pada sumbernya di Kaggle.
