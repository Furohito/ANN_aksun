# 01_ImageProcessing — Preprocessing & Standarisasi Gambar

## Tujuan
Mengubah 200 gambar mentah (dari `00_Dataset_Mentah/`) menjadi ukuran standar 28×28 piksel biner.

## Alur
1. Baca gambar dari `00_Dataset_Mentah/aksun_<kelas> (<n>).jpg`
2. Grayscale (rata-rata RGB)
3. Otsu thresholding + threshold manual (90)
4. Binarization (aksara=putih, bg=hitam)
5. Noise removal (min neighbor=2)
6. Crop ke bounding box + padding 25%
7. Square canvas
8. Down-pooling ke 28×28 (Average atau Max Pooling)
9. Simpan `*_ready.jpg`

## Script

| File | Fungsi |
|------|--------|
| `Downs Pool GS Kontras.py` | Preprocessing utama (memproses 10 kelas, 200 gambar, 28×28) |

## Output

| Folder | Isi |
|--------|-----|
| `max/` | Hasil dengan Max Pooling — `aksun_<kelas> (<n>)_ready.jpg` |
| `average/` | Hasil dengan Average Pooling — `aksun_<kelas> (<n>)_ready.jpg` |
| `max/_debug/` | Visualisasi tiap tahap (Max Pooling) |
| `average/_debug/` | Visualisasi tiap tahap (Average Pooling) |

## Mode Pooling
Saat menjalankan script, pilih mode pooling:
- `average` — Average Pooling
- `max` — Max Pooling

Kedua mode menghasilkan output 28×28, disimpan di folder terpisah.
