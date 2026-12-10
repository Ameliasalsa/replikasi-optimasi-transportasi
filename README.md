# Replikasi dan Verifikasi Komputasional Optimasi Transportasi

## Deskripsi Proyek

Proyek ini merupakan replikasi dan verifikasi komputasional terhadap penelitian Szkutnik-Rogoż dkk. (2021) mengenai penerapan metode optimasi pada masalah transportasi.

Tujuan proyek ini adalah membandingkan beberapa metode untuk memperoleh solusi awal masalah transportasi dan menguji optimalitasnya menggunakan metode Modified Distribution (MODI).

## Metode yang Digunakan

Metode yang diimplementasikan dalam proyek ini meliputi:

1. **North West Corner (NWC)** – menentukan solusi awal berdasarkan posisi kiri atas tabel transportasi.
2. **Least Cost** – menentukan alokasi berdasarkan biaya transportasi terendah.
3. **Row Minimum** – menentukan alokasi berdasarkan biaya minimum pada setiap baris.
4. **Vogel's Approximation Method (VAM)** – menentukan solusi awal menggunakan nilai penalti.
5. **Modified Distribution (MODI)** – menguji dan memperbaiki solusi hingga diperoleh solusi optimal.

## Struktur Repository

| File | Keterangan |
|---|---|
| `transportasi_modi_colab (1).ipynb` | Notebook utama implementasi dan analisis |
| `transport.py` | Implementasi program Python |
| `test_transport.py` | File pengujian program |
| `biaya.csv` | Data matriks biaya transportasi |
| `total_baris.csv` | Data total kebutuhan |
| `total_kolom.csv` | Data total persediaan |
| `requirements.txt` | Daftar library Python |
| `.gitignore` | Daftar file yang diabaikan Git |

## Teknologi yang Digunakan

- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- Pytest
- Google Colab

## Cara Menjalankan Proyek

1. Clone repository ini:

   ```bash
   git clone https://github.com/Ameliasalsa/replikasi-optimasi-transportasi.git
   ```

2. Masuk ke direktori proyek:

   ```bash
   cd replikasi-optimasi-transportasi
   ```

3. Instal library yang dibutuhkan:

   ```bash
   pip install -r requirements.txt
   ```

4. Jalankan notebook `transportasi_modi_colab (1).ipynb` menggunakan Google Colab atau Jupyter Notebook.

5. Untuk menjalankan pengujian:

   ```bash
   pytest -v
   ```

## Hasil Proyek

Berdasarkan hasil replikasi dan verifikasi komputasional, proyek ini memperoleh nilai biaya transportasi optimal sebesar **€102.152**.

Perbandingan metode dilakukan berdasarkan biaya solusi awal, jumlah iterasi MODI, serta hasil pengujian optimalitas.

## Referensi

Szkutnik-Rogoż dkk. (2021). Penelitian mengenai optimasi masalah transportasi. *Energies, 14*(21), 7010.

DOI: https://doi.org/10.3390/en14217010

---

**Catatan:** Proyek ini disusun untuk memenuhi tugas Ujian Akhir Semester mata kuliah Teknik Optimasi.
