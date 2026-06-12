# 04_ANN_Training_Testing_Insample — Pelatihan & Pengujian ANN

## Tujuan
Melatih Artificial Neural Network (ANN) dari nol untuk mengenali 10 Aksara Sunda, kemudian menguji secara interaktif.

## Arsitektur ANN

| Layer | Neuron | Aktivasi |
|-------|--------|----------|
| Input | 784 (28×28 pixel) | — |
| Hidden | 20 | Sigmoid |
| Output | 10 (one-hot) | Sigmoid |

- Bobot init: uniform random [-0.5, 0.5]
- Bias init: nol
- Loss: MSE
- Optimizer: SGD
- Learning rate: 0.01
- Epoch: 100

## Alur
1. Memuat `random_inputs_200_785.npy` dan `random_labels_200_11.npy` dari `03_Randomize/<mode>/`
2. Normalisasi pixel ke [0, 1] (÷255)
3. Training forward-backprop 100 epoch
4. Simpan bobot ke file `.npy`
5. Mode testing interaktif — user masukkan index (0–199) → ANN tampilkan prediksi

## Script

| File | Fungsi |
|------|--------|
| `01_ann_huruf_training_testing_insample copy.py` | Training (100 epoch) + testing interaktif |

## Output

| File | Ukuran | Isi |
|------|--------|-----|
| `<mode>/a3_w_i_h.npy` | 20×784 | Bobot input → hidden |
| `<mode>/a3_b_i_h.npy` | 20×1 | Bias hidden |
| `<mode>/a3_w_h_o.npy` | 10×20 | Bobot hidden → output |
| `<mode>/a3_b_h_o.npy` | 10×1 | Bias output |

## Catatan
- Script ini menggunakan **CLI interaktif** (input angka index via terminal).
- Untuk pengalaman visual yang lebih baik, gunakan **GUI** di `05_GUI_App/`.
