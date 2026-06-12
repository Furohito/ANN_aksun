# GUI Agent Report

Dokumen ini berisi laporan mengenai penyelesaian tugas pembuatan aplikasi Desktop GUI untuk INF322 Image Processing.

## Struktur Direktori yang Dibuat Secara Otomatis
Seluruh file proyek yang berhubungan dengan aplikasi diletakkan ke dalam satu folder root baru bernama `05_GUI_App/`.

Saat file `app_gui.py` dijalankan, program akan otomatis membangun struktur folder berikut (jika belum ada) secara mandiri:
```text
05_GUI_App/
├── input/                  (folder untuk menyimpan gambar input)
├── output/
│   ├── grayscale/          (hasil proses Color-to-Grayscale)
│   ├── binarization/       (hasil Binarisasi Otsu awal)
│   ├── resizing/
│   │   ├── average/        (hasil matriks pooling)
│   │   └── max/            (hasil matriks pooling)
│   └── ready/
│       ├── average/        (hasil final pooling setelah dikembalikan ke Binary RGB)
│       └── max/            (hasil final pooling setelah dikembalikan ke Binary RGB)
├── dataset/                (hasil `.npy` Create Dataset, Label, & Randomize)
├── ann/                    (hasil `.npy` param Training ANN: a3_b_i_h, a3_w_i_h, dll)
├── preview/                (hasil penyimpanan `_debug.jpg`)
└── log/                    (file text log operasi sistem: app_log.txt)
```

## Integritas Kode Lama Terjaga
Dikonfirmasi bahwa semua folder dan file `.py` yang sebelumnya berada pada root direkori dan di dalam sub-folder `00_...` hingga `04_...` **TIDAK DIRUBAH SAMA SEKALI**. Kode-kode tersebut dibaca murni sebagai acuan algoritma (reference) untuk proses Image Processing, Average/Max Pooling, dan Backpropagation Model, sesuai dengan gaya penulisan dosen / user (menggunakan blok komentar `USER ENTRY`, `FUNCTION / LIBRARY`, `MAIN PROGRAM`).

## Pemenuhan Kebutuhan 5 Stage Utama Aplikasi
Sistem mendukung penuh urutan pemrosesan pipeline dalam satu wadah GUI interaktif (menggunakan `tkinter` dan `matplotlib` khusus, tanpa modul eksternal ketiga lainnya):
1. **Color-to-Grayscale Conversion:** Menjalankan perhitungan rata-rata matriks RGB per piksel.
2. **Resizing (Pooling):** Mengakomodir proses Binarisasi Lanjut, Clean Dot Noise (minimal 2 neighbor), Edge Cropping, Canvas Persegi (dengan padding margin 25%), dan pengecilan dimensi menjadi default `28x28` berdasarkan opsi **Average Pooling** atau **Max Pooling** tanpa menimpa antar-mode.
3. **Binarization:** Dilakukan secara batch di tahap awal, dan secara otomatis diterapkan kembali pada citra akhir setelah Pooling di tahap Ready.
4. **Create Dataset:** Memasukkan tiap piksel matriks berderet dalam `inputs...npy` beserta header class-nya dalam bentuk `labels...npy`.
5. **Randomize Dataset:** Diacak menggunakan mekanisme array list yang sama per-barisnya demi mempertahankan konsistensi antara data citra dan label aslinya.

## Bukti Validitas Dataset melalui Training & Testing ANN
Pada aplikasi ini disertakan mekanisme Multilayer Perceptron menggunakan Numpy. Operasi Forward Propagation (F-Prop) dan Backpropagation dieksekusi dengan *learning rate = 0.01* selama *100 epochs*, menghasilkan array weights dan biases ke dalam folder `ann/`. Tahap akhir dapat dibuktikan dengan menekan tombol **ANN Testing by Index** yang menyuguhkan inputan prompt 0-99, mengembalikan klasifikasi label `True` vs `Prediksi` dengan visualisasi secara interaktif.
