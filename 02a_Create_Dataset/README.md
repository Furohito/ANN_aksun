# 02a_Create_Dataset — Membuat Dataset Input (.npy)

## Tujuan
Mengubah gambar `*_ready.jpg` (dari `01_ImageProcessing/`) menjadi file dataset numerik format `.npy`.

## Alur
1. Membaca `*_ready.jpg` dari `01_ImageProcessing/<mode>/` (mode: average/max)
2. Flatten pixel 28×28 → 784 nilai per sampel
3. Kolom 0 = nomor sampel, kolom 1–784 = pixel
4. 10 kelas × 20 sampel = 200 baris
5. Simpan ke file `.npy`

## Script

| File | Fungsi |
|------|--------|
| `01_create_dataset_(inputs) copy.py` | Membuat dataset input dari gambar ready |

Parameter internal:
- `juml_kelas = 10`
- `juml_sampel_per_huruf = 20`
- `juml_sampel = 200`
- Ukuran gambar: 28 × 28 = 784 pixel + 1 index = 785 kolom

## Output
- `<mode>/inputs_200_785.npy` — dataset input (200 baris × 785 kolom)
