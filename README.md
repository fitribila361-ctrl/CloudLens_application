# SISTEM KLASIFIKASI JENIS AWAN & EDUKASI CUACA BERBASIS CNN (CLOUDLENS)

## 1. DESKRIPSI

Aplikasi ini merupakan sistem klasifikasi citra jenis awan berbasis Convolutional Neural Network (CNN) yang dirancang untuk membantu pengguna mengenali jenis awan dan memperkirakan kondisi cuaca secara cepat. Sistem menggunakan arsitektur ResNet18 dengan mekanisme Test-Time Augmentation (TTA) serta antarmuka interaktif berbasis Streamlit yang responsif untuk laptop maupun HP.

Sistem mampu mengidentifikasi 4 kelas utama awan beserta informasi bentuk, ketinggian, potensi hujan, dan saran aktivitas, yaitu:
- Cumulus  : Awan menggumpal, cuaca cerah hingga berawan ringan
- Stratus  : Awan berlapis rendah, langit mendung, potensi gerimis
- Cirrus   : Awan tipis berserat tinggi, indikator awal perubahan cuaca
- Nimbus   : Awan gelap menjulang, potensi hujan lebat, petir, angin kencang

Aplikasi juga dilengkapi:
- Statistik dataset berskala besar (40.000 citra awan, sumber: dataset_40k.csv)
- Grafik akurasi training vs validasi per epoch
- Statistik cuaca tropis Indonesia dan tren wilayah 2022–2026
- Halaman edukasi awan gaya dropdown interaktif
- Panduan cepat penggunaan aplikasi

## 2. AKSES APLIKASI ONLINE

Aplikasi telah dideploy ke Streamlit Community Cloud dan dapat diakses langsung melalui browser HP maupun komputer tanpa perlu instalasi lokal pada tautan berikut:

https://cloudlensapplication-nabilafitriyani.streamlit.app/

## 3. IDENTITAS PENGEMBANG

- Nama Pengembang : Nabila Fitriyani
- NIM             : 2606763
- Mata Kuliah     : Algoritma dan Pemrograman (Fisika A)
- Dosen Pembimbing: Dr. Selly Feranie, M.Si.
- Asdos Pembimbing: Lathifa Nur Ramdhania, M.Sc.
- Universitas     : Universitas Pendidikan Indonesia
- Tahun Akademik  : 2026/2027

## 4. STRUKTUR DIREKTORI

CLOUDLENS-APPLICATION/
|-- README.md                  : Dokumentasi petunjuk penggunaan
|-- app.py                     : Kode utama antarmuka pengguna Streamlit
|-- requirements.txt           : Daftar library yang dibutuhkan
|-- cloudlens_export_fp16.pth  : Bobot model ResNet18 hasil training
|-- dataset_40k.csv            : Data statistik 40.000 citra awan
