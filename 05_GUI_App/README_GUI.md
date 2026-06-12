# Aplikasi GUI — Image Processing & ANN

Aplikasi Tkinter untuk menjalankan seluruh pipeline preprocessing hingga training ANN dalam satu antarmuka.

## 1. Persiapan

Folder `input/` sudah berisi 200 gambar (10 aksara × 20 sampel) dengan format:
```
aksun_ca (0).jpg ... aksun_ca (19).jpg
aksun_ga (0).jpg ... aksun_ga (19).jpg
...
aksun_wa (0).jpg ... aksun_wa (19).jpg
```

## 2. Menjalankan

```bash
python app_gui.py
```

## 3. Alur Penggunaan (Sistematis & Berurutan)

Tombol **4–7** dalam keadaan **terkunci** sampai Batch Processing (1–3) selesai.

### Batch Processing (wajib dikerjakan dulu)
1. **Color-to-Grayscale Conversion** — ubah semua gambar ke grayscale
2. **Binarization** — thresholding Otsu (aksara putih, bg hitam)
3. **Resizing (to Ready)** — crop, square canvas, pooling 28×28
   - Setelah ini selesai, tombol 4–7 **terbuka otomatis**

### Dataset & ANN (baru bisa setelah batch processing)
4. **Create Dataset + Label** — buat `inputs_200_785.npy` & `labels_200_11.npy`
5. **Randomize Dataset** — acak urutan data (sinkron input-label)
6. **ANN Training** — training 100 epoch, simpan bobot
7. **ANN Testing by Index** — test satu sampel berdasarkan index (0–199)

## 4. Panel Preview

| Kontrol | Fungsi |
|---------|--------|
| Class & Index | Pilih gambar (10 aksara × 20 index) |
| ◀ / ▶ | Navigasi maju/mundur |
| Stage | Lihat hasil tiap tahap: Original, Grayscale, Binarization, Resizing, Ready, ANN Test Result |
| Test Index | Masukkan index (0–199), lihat prediksi ANN |

## 5. Konfigurasi

| Parameter | Default | Keterangan |
|-----------|---------|------------|
| Pooling Mode | average | Average atau Max Pooling |
| Row / Col | 28 / 28 | Ukuran output pooling |

Pengaturan bisa diubah sebelum menjalankan step 1–3.
