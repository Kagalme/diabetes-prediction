# 🏥 DiabetesPredict - XGBoost AI Engine

Aplikasi web interaktif untuk memprediksi risiko penyakit **Diabetes Mellitus** secara real-time menggunakan algoritma Machine Learning **XGBoost Classifier** yang telah dioptimasi dengan teknik balancing data **SMOTE-ENN** dan penyelarasan hyperparameter **GridSearchCV**.

Proyek ini dibuat untuk memenuhi tugas mata kuliah **Proyek Data Mining**.

---

## 🚀 Fitur Utama
1. **Analisis Risiko Real-time**: Input 8 parameter medis klinis pasien untuk mengetahui probabilitas risiko terkena diabetes.
2. **Visualisasi Kontribusi Fitur (Feature Importance)**: Menampilkan kontribusi (bobot %) masing-masing fitur medis terhadap keputusan prediksi model.
3. **Saran Kesehatan Pintar**: Memberikan rekomendasi gaya hidup dan saran medis berdasarkan nilai input parameter yang diisi (misal: BMI, Glukosa, Tekanan Darah).
4. **Data Contoh (Sample Dataset)**: Kemudahan memuat data uji dengan satu tombol klik untuk mencoba performa prediksi secara instan.
5. **Metodologi Interaktif**: Penjelasan lengkap mengenai langkah pembersihan data (SMOTE-ENN), K-Fold Cross Validation, dan model XGBoost langsung di antarmuka web.
6. **Aesthetics Premium**: Desain antarmuka *Dark Mode* modern dengan efek *Glassmorphic*, latar belakang partikel interaktif, serta layout yang sepenuhnya responsif untuk desktop maupun perangkat seluler.

---

## ⚙️ Metodologi & Algoritma
Penelitian dan pembuatan model prediktif data mining ini menggunakan alur sebagai berikut:

* **Pembersihan Data (Preprocessing)**: Penanganan data bernilai `0` pada fitur klinis (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) menggunakan *Median Imputation*.
* **Penanganan Data Tidak Seimbang (SMOTE-ENN)**: Gabungan teknik *oversampling* kelas minoritas (SMOTE) dan pembersihan data bising/noise di batas kelas (ENN) untuk menyeimbangkan kelas target secara optimal.
* **Validasi Silang (K-Fold Stratified Cross Validation)**: Membagi data ke dalam $K=5$ bagian dengan mempertahankan distribusi rasio kelas, guna mencegah overfitting dan menghasilkan evaluasi model yang stabil.
* **Optimasi Hyperparameter**: GridSearchCV untuk menyeleksi konfigurasi terbaik pada parameter XGBoost (seperti `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `gamma`).
* **Algoritma Klasifikasi**: **XGBoost Classifier** terpilih karena efisiensi waktu komputasi yang tinggi dan keandalannya pada data bertipe tabular.

---

## 📂 Struktur Direktori Proyek

```text
diabetes-prediction/
│
├── static/                    # Aset statis front-end
│   ├── css/
│   │   └── style.css          # Styling CSS premium (aurora glow, layout, responsif)
│   └── js/
│       └── main.js            # Logika JavaScript (partikel canvas, form AJAX, visualisasi)
│
├── templates/                 # Folder template HTML
│   └── index.html             # Struktur halaman web utama
│
├── .gitignore                 # File konfigurasi Git untuk mengabaikan file yang tidak perlu
├── app.py                     # Backend server Flask (pemuatan dataset, pelatihan model startup, endpoint API)
├── diabetes_colab.py          # Kode lengkap proyek untuk dijalankan di Google Colab / Jupyter Notebook
├── requirements.txt           # Daftar dependensi library Python yang diperlukan
└── README.md                  # Dokumentasi proyek (file ini)
```

---

## 💻 Cara Menjalankan Aplikasi Secara Lokal

### 1. Prasyarat
Pastikan Anda sudah menginstal **Python (versi 3.8 - 3.11)** di komputer Anda.

### 2. Kloning Repositori
Kloning repositori ini atau unduh folder proyek ke komputer Anda:
```bash
git clone https://github.com/username/diabetes-prediction.git
cd diabetes-prediction
```

### 3. Buat Virtual Environment (Opsional tetapi Disarankan)
```bash
python -m venv venv
# Untuk Windows:
venv\Scripts\activate
# Untuk macOS/Linux:
source venv/bin/activate
```

### 4. Instal Dependensi Library
Instal semua dependensi yang tercantum di file `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 5. Jalankan Aplikasi Flask
Jalankan file backend `app.py`:
```bash
python app.py
```
Setelah dijalankan, buka browser internet Anda dan akses alamat:
👉 **[http://localhost:5000](http://localhost:5000)**

---

## 📊 Dataset Referensi
Proyek ini menggunakan **Pima Indians Diabetes Dataset** yang bersumber dari *National Institute of Diabetes and Digestive and Kidney Diseases* (NIDDK).
* **Pregnancies**: Jumlah kehamilan
* **Glucose**: Kadar glukosa plasma 2 jam
* **Blood Pressure**: Tekanan darah diastolik (mm Hg)
* **Skin Thickness**: Ketebalan lipatan kulit trisep (mm)
* **Insulin**: Kadar insulin serum 2 jam (mu U/ml)
* **BMI**: Body Mass Index (berat dalam kg / tinggi dalam m^2)
* **Diabetes Pedigree Function**: Pengaruh riwayat keluarga terhadap diabetes
* **Age**: Usia pasien (tahun)
* **Outcome**: Kelas target (0 untuk Non-Diabetes, 1 untuk Diabetes)
