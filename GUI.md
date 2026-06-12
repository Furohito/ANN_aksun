# GUI.MD — Instruksi Wajib untuk Agent

## Status Dokumen

Dokumen ini wajib dibaca sebelum agent membuat atau mengubah file apa pun.

Agent harus mengikuti seluruh aturan di dokumen ini. Jika ada konflik antara instruksi lain dan dokumen ini, gunakan aturan paling aman: jangan mengubah file lama dan hanya buat file baru di folder `05_GUI_App`.

---

## Tujuan Pekerjaan

Project ini adalah project mata kuliah INF322 Image Processing. Tujuan pekerjaan ini adalah menambahkan aplikasi GUI desktop berbasis Python untuk mengontrol alur preprocessing dataset gambar aksara Sunda.

GUI dibuat sebagai penghubung dari alur yang sudah tersedia, bukan untuk merusak, mengganti, atau memindahkan script lama.

GUI harus mendukung proses:

1. Color-to-Grayscale Conversion
2. Resizing
3. Binarization
4. Creating Dataset including Label
5. Randomize Dataset
6. ANN Training/Testing sebagai pembuktian bahwa dataset dapat digunakan untuk model ANN

---

## Larangan Mutlak

Agent dilarang melakukan tindakan berikut:

1. Jangan menghapus file apa pun.
2. Jangan rename file apa pun.
3. Jangan memindahkan file apa pun.
4. Jangan overwrite file lama.
5. Jangan mengedit script lama.
6. Jangan mengubah struktur folder lama.
7. Jangan menjalankan script lama yang berpotensi menghasilkan output atau mengubah isi folder.
8. Jangan menjalankan batch preprocessing otomatis tanpa izin manual dari user.
9. Jangan membuat file baru di folder lama kecuali user secara eksplisit meminta setelah GUI selesai.
10. Jangan menggunakan library pihak ketiga di luar batasan tugas.

---

## Folder yang Harus Dianggap READ-ONLY oleh Agent

Folder berikut hanya boleh dibaca sebagai referensi. Agent tidak boleh menulis, mengedit, menghapus, rename, atau overwrite file di dalam folder ini.

```txt
00_Dataset_Mentah/
01_ImageProcessing/
02a_Create_Dataset/
02b_Create_Label/
03_Randomize/
04_ANN_Training_Testing_Insample/
```

File lama di dalam folder tersebut juga harus dianggap read-only.

---

## File Lama yang Menjadi Referensi Algoritma

Agent boleh membaca file berikut sebagai referensi algoritma, tetapi tidak boleh mengubah file aslinya.

```txt
01_ImageProcessing/Downs AverPool GS Kontras copy.py
02a_Create_Dataset/01_create_dataset_(inputs) copy.py
02b_Create_Label/create_dataset_(labels) copy.py
03_Randomize/01_randomize_dataset copy.py
04_ANN_Training_Testing_Insample/01_ann_huruf_training_testing_insample copy.py
```

Jika fungsi dari script lama diperlukan, salin ulang logikanya ke file GUI baru. Jangan import script lama jika import tersebut menjalankan main program. Jangan mengubah script lama menjadi modular. Refactor hanya boleh dilakukan di file baru `05_GUI_App/app_gui.py`.

---

## Folder yang Boleh Ditulis oleh Agent

Agent hanya boleh membuat dan menulis file baru di folder berikut:

```txt
05_GUI_App/
```

Isi folder yang boleh dibuat:

```txt
05_GUI_App/
├── app_gui.py
├── README_GUI.md
├── GUI_AGENT_REPORT.md
├── preview/
└── log/
```

Agent boleh membuat subfolder `preview/` dan `log/` jika belum ada.

Agent tidak boleh menaruh file GUI di folder lain.

---

## Aturan Penting tentang Runtime GUI

Agent tidak boleh menjalankan proses preprocessing, create dataset, randomize, atau ANN training secara otomatis saat membuat file GUI.

Namun, file `app_gui.py` boleh berisi kode yang nantinya dapat menulis output ke folder project saat user menjalankan GUI secara manual dan menekan tombol proses.

Artinya:

* Saat agent bekerja: hanya boleh menulis ke `05_GUI_App/`.
* Saat user menjalankan GUI sendiri: aplikasi boleh membaca input dan menulis output sesuai tombol yang ditekan user.

---

## Batasan Library

Gunakan hanya:

```txt
Python built-in library
Tkinter
NumPy
Matplotlib
```

Dilarang menggunakan:

```txt
OpenCV
PIL/Pillow
PyQt
customtkinter
pandas
scikit-learn
TensorFlow
Keras
PyTorch
library pihak ketiga lain
```

Tkinter boleh digunakan karena merupakan library bawaan Python.

NumPy dan Matplotlib boleh digunakan karena sesuai batasan project.

---

## Struktur Project Saat Ini

Struktur project yang harus diasumsikan:

```txt
TUGAS PROYEK IMG PROCESS/
├── 00_Dataset_Mentah/
│   ├── aksun_ca (0).jpg sampai aksun_ca (19).jpg
│   ├── aksun_ga (0).jpg sampai aksun_ga (19).jpg
│   ├── aksun_ja (0).jpg sampai aksun_ja (19).jpg
│   ├── aksun_ka (0).jpg sampai aksun_ka (19).jpg
│   └── aksun_nga (0).jpg sampai aksun_nga (19).jpg
│
├── 01_ImageProcessing/
│   ├── Downs AverPool GS Kontras copy.py
│   └── README.md
│
├── 02a_Create_Dataset/
│   ├── 01_create_dataset_(inputs) copy.py
│   └── README.md
│
├── 02b_Create_Label/
│   ├── create_dataset_(labels) copy.py
│   └── README.md
│
├── 03_Randomize/
│   ├── 01_randomize_dataset copy.py
│   └── README.md
│
├── 04_ANN_Training_Testing_Insample/
│   ├── 01_ann_huruf_training_testing_insample copy.py
│   └── file bobot ANN .npy
│
└── 05_GUI_App/
    ├── GUI.MD
    ├── app_gui.py
    ├── README_GUI.md
    ├── GUI_AGENT_REPORT.md
    ├── preview/
    └── log/
```

---

## Output yang Harus Dibuat Agent

Agent harus membuat file baru berikut:

```txt
05_GUI_App/app_gui.py
05_GUI_App/README_GUI.md
05_GUI_App/GU_AGENT_REPORT.md
```

Jika typo nama report terjadi, gunakan nama benar:

```txt
05_GUI_App/GUI_AGENT_REPORT.md
```

Jangan membuat file lain tanpa alasan teknis yang jelas.

---

## Fungsi GUI yang Harus Dibuat

Aplikasi GUI harus memiliki judul:

```txt
GUI Preprocessing Dataset Aksara Sunda untuk ANN
```

GUI harus memiliki:

1. Panel kontrol proses
2. Panel preview input-output gambar
3. Panel log proses

Panel kontrol harus memuat:

```txt
[Pilih Folder Project]
[Buat/Validasi Struktur Folder]
[Refresh File Input]
Listbox file input .jpg
Entry jumlah sampel per kelas, default 20
Entry row resize, default 28
Entry col resize, default 28
Radio button Average Pooling
Radio button Max Pooling
Entry threshold manual, default 90
[1. Color-to-Grayscale Conversion]
[2. Resizing]
[3. Binarization]
[4. Create Dataset + Label]
[5. Randomize Dataset]
[6. ANN Training]
Entry index testing
[ANN Testing by Index]
```

Panel preview harus memuat:

```txt
Input Image
Output Image
```

Panel log harus menampilkan:

```txt
status proses
jumlah file diproses
folder output
file yang sedang diproses
error jika ada
shape dataset
hasil epoch dan akurasi ANN
hasil prediksi ANN
```

---

## Fungsi Teknis Minimal dalam app_gui.py

File `app_gui.py` harus berisi fungsi modular minimal berikut:

```txt
get_project_paths()
create_required_folders()
write_log()
refresh_input_files()
load_image()
save_image()
show_preview()
rgb_to_grayscale()
otsu_threshold()
binarize_image()
remove_dot_noise()
crop_object()
make_square_canvas()
resize_pooling()
process_grayscale_batch()
process_resizing_batch()
process_binarization_batch()
process_ready_batch()
create_dataset_inputs()
create_dataset_labels()
randomize_dataset()
sigmoid()
relu()
train_ann()
test_ann_by_index()
```

Fungsi tambahan boleh dibuat jika memang membantu kerapian kode.

---

## Aturan Path

Jangan hardcode path mutlak seperti:

```txt
F:\tugas proyek img process\
```

Gunakan `BASE_DIR` yang dipilih dari tombol GUI.

Semua path harus dibuat dengan:

```python
os.path.join()
```

Aplikasi harus dapat berjalan di Windows 11.

---

## Alur Data yang Harus Didukung GUI

Input gambar mentah:

```txt
00_Dataset_Mentah/
```

Output grayscale:

```txt
01_ImageProcessing/01_grayscale/
```

Output resizing:

```txt
01_ImageProcessing/02_resizing/average_pooling/
01_ImageProcessing/02_resizing/max_pooling/
```

Output binarization:

```txt
01_ImageProcessing/03_binarization/
```

Output final ready 28x28:

```txt
01_ImageProcessing/ready/
```

Output debug:

```txt
01_ImageProcessing/_debug/
```

Output dataset input:

```txt
02a_Create_Dataset/inputs_100_785.npy
```

Output label:

```txt
02b_Create_Label/labels_100_6.npy
```

Output randomize:

```txt
03_Randomize/random_inputs_100_785.npy
03_Randomize/random_labels_100_6.npy
```

Output ANN:

```txt
04_ANN_Training_Testing_Insample/a3_b_i_h.npy
04_ANN_Training_Testing_Insample/a3_w_i_h.npy
04_ANN_Training_Testing_Insample/a3_b_h_o.npy
04_ANN_Training_Testing_Insample/a3_w_h_o.npy
```

Catatan: output-output tersebut dibuat hanya saat user menjalankan GUI dan menekan tombol proses. Agent tidak boleh menjalankan proses tersebut sendiri.

---

## Kelas Dataset

Dataset terdiri dari 5 kelas:

```txt
aksun_ca
aksun_ga
aksun_ja
aksun_ka
aksun_nga
```

Setiap kelas terdiri dari 20 gambar.

Total gambar:

```txt
5 x 20 = 100 gambar
```

Ukuran gambar final:

```txt
28 x 28
```

Jumlah fitur:

```txt
28 x 28 = 784 pixel
```

Format dataset input:

```txt
inputs_100_785.npy
```

Makna:

```txt
100 baris
785 kolom
kolom pertama = nomor sampel
kolom berikutnya = 784 pixel
```

Format label:

```txt
labels_100_6.npy
```

Makna:

```txt
100 baris
6 kolom
kolom pertama = nomor sampel
kolom berikutnya = one-hot encoding 5 kelas
```

---

## ANN yang Harus Dipertahankan

ANN harus berbasis NumPy manual, bukan library machine learning.

Parameter default:

```txt
inp_row = 28
inp_col = 28
input neuron = 784
hidden neuron = 20
output neuron = 5
epochs = 100
activation = sigmoid
learning_rate = 0.01
```

Bobot hasil training disimpan ke folder:

```txt
04_ANN_Training_Testing_Insample/
```

---

## Validasi yang Harus Ada

GUI harus menangani kondisi berikut:

1. Folder project belum dipilih.
2. Folder input tidak ditemukan.
3. Folder input kosong.
4. File `.jpg` tidak ditemukan.
5. File gambar gagal dibaca.
6. Ukuran row/col bukan angka.
7. Threshold bukan angka.
8. Dataset input belum dibuat saat randomize diklik.
9. Label belum dibuat saat randomize diklik.
10. File random dataset belum ada saat ANN training diklik.
11. File bobot ANN belum ada saat ANN testing diklik.
12. Index testing di luar batas.

Semua error harus tampil di panel log, bukan membuat program crash.

---

## Aturan Penulisan Kode

1. Kode harus lengkap dalam satu file `app_gui.py`.
2. Kode harus bisa langsung dijalankan dengan `python app_gui.py`.
3. Kode harus memiliki komentar pada fungsi penting.
4. Jangan pakai dependency tambahan.
5. Jangan menjalankan proses panjang saat aplikasi pertama dibuka.
6. Proses hanya berjalan jika tombol diklik user.
7. Jangan gunakan infinite input loop di GUI.
8. Untuk ANN testing, gunakan entry index dan tombol testing, bukan `input()` terminal.
9. Gunakan `FigureCanvasTkAgg` untuk preview gambar.
10. Gunakan `matplotlib.pyplot.imread` dan `matplotlib.pyplot.imsave` untuk baca-simpan gambar.

---

## Kriteria Selesai

Pekerjaan dianggap selesai jika:

1. `05_GUI_App/app_gui.py` berhasil dibuat.
2. File lama tidak berubah.
3. GUI bisa dibuka.
4. Folder yang diperlukan bisa divalidasi/dibuat dari GUI.
5. Tombol grayscale tersedia.
6. Tombol resizing tersedia dengan opsi average dan max pooling.
7. Tombol binarization tersedia.
8. Tombol create dataset + label tersedia.
9. Tombol randomize tersedia.
10. Tombol ANN training tersedia.
11. Tombol ANN testing tersedia.
12. Preview input-output tersedia.
13. Log proses tersedia.
14. `README_GUI.md` dibuat.
15. `GUI_AGENT_REPORT.md` dibuat dan menjelaskan file apa yang dibuat serta memastikan file lama tidak disentuh.

---

## Isi Minimal GUI_AGENT_REPORT.md

Report harus berisi:

```txt
# GUI Agent Report

## File yang Dibuat
- 05_GUI_App/app_gui.py
- 05_GUI_App/README_GUI.md
- 05_GUI_App/GUI_AGENT_REPORT.md

## File Lama yang Dibaca sebagai Referensi
- 01_ImageProcessing/Downs AverPool GS Kontras copy.py
- 02a_Create_Dataset/01_create_dataset_(inputs) copy.py
- 02b_Create_Label/create_dataset_(labels) copy.py
- 03_Randomize/01_randomize_dataset copy.py
- 04_ANN_Training_Testing_Insample/01_ann_huruf_training_testing_insample copy.py

## File Lama yang Diubah
Tidak ada.

## Folder Lama yang Diubah
Tidak ada.

## Catatan
GUI dibuat sebagai wrapper/penghubung alur. Script lama tidak dimodifikasi.
```

---

## Instruksi Akhir untuk Agent

Baca dokumen ini terlebih dahulu. Setelah itu, buat hanya file baru di folder `05_GUI_App`.

Jangan sentuh file lama.

Jangan jalankan proses preprocessing.

Jangan jalankan training ANN.

Jangan mengubah dataset lama.

Tulis kode GUI yang siap dijalankan oleh user secara manual.
