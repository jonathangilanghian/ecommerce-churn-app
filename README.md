# Prediksi Customer Churn E-Commerce - Streamlit App

Aplikasi web sederhana untuk memprediksi apakah seorang pelanggan e-commerce
berpotensi churn, menggunakan model machine learning yang dilatih pada
notebook `Tugas_Kelompok_Ecommerce_Churn.ipynb`.

## Isi Folder
- `app.py` — kode aplikasi Streamlit
- `requirements.txt` — daftar library yang dibutuhkan
- `best_model.pkl` — model hasil training (pipeline preprocessing + classifier)

## Cara Menjalankan di Komputer Sendiri (Lokal)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Lalu buka `http://localhost:8501` di browser.

## Cara Deploy Gratis ke Streamlit Community Cloud

1. **Buat repository GitHub baru**, lalu upload 3 file di folder ini
   (`app.py`, `requirements.txt`, `best_model.pkl`) ke repository tersebut.

2. Buka **https://share.streamlit.io** dan login menggunakan akun GitHub.

3. Klik **"New app"**, lalu pilih:
   - Repository: repo GitHub yang baru dibuat
   - Branch: `main`
   - Main file path: `app.py`

4. Klik **"Deploy"**. Tunggu beberapa menit sampai aplikasi selesai di-build.

5. Setelah selesai, Anda akan mendapatkan link publik seperti:
   `https://nama-app-anda.streamlit.app`

6. **Masukkan link aplikasi dan link repository GitHub ini ke notebook**
   (di bagian "Deployment (Opsional - Nilai Tambah)") sebelum dikumpulkan
   ke dosen.

## Catatan
- Pastikan `best_model.pkl` ikut di-upload ke GitHub (ukurannya kecil,
  sekitar 700 KB, jadi aman).
- Jika ingin repo tetap rapi, buat repo terpisah khusus untuk deployment
  (back-end), berbeda dari repo tugas notebook.
