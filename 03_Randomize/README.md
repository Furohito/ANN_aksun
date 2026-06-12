# 03_Randomize — Pengacakan Dataset

## Tujuan
Mengacak urutan baris input dan label dengan urutan yang sama agar pasangan data-label tetap terjaga.

## Alur
1. Membaca `inputs_200_785.npy` dari `02a_Create_Dataset/<mode>/`
2. Membaca `labels_200_11.npy` dari `02b_Create_Label/<mode>/`
3. Membuat index array `[0..199]`, lalu diacak dengan `np.random.shuffle()`
4. Menyusun ulang input dan label menggunakan index yang sama
5. Menyimpan hasil

## Script

| File | Fungsi |
|------|--------|
| `01_randomize_dataset copy.py` | Mengacak dataset input & label (200 sampel) |

## Output
- `<mode>/random_inputs_200_785.npy`
- `<mode>/random_labels_200_11.npy`

Kedua file siap digunakan untuk training ANN.
