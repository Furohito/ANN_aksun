# Klasifikasi Aksara Sunda — Image Processing & ANN

Pipeline end-to-end untuk mengenali 10 karakter Aksara Sunda menggunakan Artificial Neural Network (ANN) dari nol dengan NumPy.

## Alur Pipeline

```
00_Dataset_Mentah/
  Foto mentah 10 aksara × 20 sampel = 200 gambar
       │
       ▼
01_ImageProcessing/
  Grayscale → Binarization → Crop → Padding → Pooling 28×28
  Output: *_ready.jpg (max/ & average/)
       │
       ├──────────┐
       ▼          ▼
02a_Create_Dataset       02b_Create_Label
  inputs_200_785.npy        labels_200_11.npy
       │                    │
       └────────┬───────────┘
                ▼
       03_Randomize/
         Acak urutan (sinkron)
         random_inputs_200_785.npy
         random_labels_200_11.npy
                │
                ▼
       04_ANN_Training_Testing_Insample/
         ANN: 784 → 20 → 10
         Training 100 epoch
         Bobot: a3_*.npy
         Testing interaktif

Alternatif: 05_GUI_App/
  Aplikasi Tkinter — menjalankan seluruh pipeline dari 1 antarmuka
```

## Struktur Folder

| Folder | Isi |
|--------|-----|
| `00_Dataset_Mentah/` | 200 gambar mentah (10 aksara × 20) + `foto_asli/` + `hasil/` |
| `01_ImageProcessing/` | Preprocessing gambar → 28×28, hasil `max/` & `average/` |
| `02a_Create_Dataset/` | Konversi gambar → file `.npy` (inputs) |
| `02b_Create_Label/` | One-hot encoding labels (200 × 11) |
| `03_Randomize/` | Pengacakan dataset (sinkron input & label) |
| `04_ANN_Training_Testing_Insample/` | Training & testing ANN |
| `05_GUI_App/` | GUI Tkinter untuk menjalankan semua tahap |

## 10 Kelas Aksara

| Index | Kelas | Sampel |
|-------|-------|--------|
| 0 | aksun_ca | 20 |
| 1 | aksun_ga | 20 |
| 2 | aksun_ja | 20 |
| 3 | aksun_ka | 20 |
| 4 | aksun_na | 20 |
| 5 | aksun_nga | 20 |
| 6 | aksun_pa | 20 |
| 7 | aksun_ta | 20 |
| 8 | aksun_va | 20 |
| 9 | aksun_wa | 20 |

## Cara Menjalankan (CLI)

Jalankan script di setiap folder secara berurutan:

```bash
# 1. Preprocessing
python "01_ImageProcessing/Downs Pool GS Kontras.py"

# 2. Buat dataset inputs & labels
python "02a_Create_Dataset/01_create_dataset_(inputs) copy.py"
python "02b_Create_Label/create_dataset_(labels) copy.py"

# 3. Acak dataset
python "03_Randomize/01_randomize_dataset copy.py"

# 4. Training & testing
python "04_ANN_Training_Testing_Insample/01_ann_huruf_training_testing_insample copy.py"
```

Atau gunakan GUI untuk kemudahan:

```bash
python "05_GUI_App/app_gui.py"
```

## Teknologi

- Python 3
- NumPy — operasi numerik & matriks
- Matplotlib — baca/tampilkan gambar
- Tkinter — GUI (opsional)
- ANN ditulis manual (tanpa framework DL)
