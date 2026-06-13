import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import datetime

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

PATH_INPUT = os.path.join(CURRENT_DIR, "input")
PATH_OUTPUT = os.path.join(CURRENT_DIR, "output")
PATH_OUT_GS = os.path.join(PATH_OUTPUT, "grayscale")
PATH_OUT_BIN = os.path.join(PATH_OUTPUT, "binarization")
PATH_OUT_RESIZE_AVG = os.path.join(PATH_OUTPUT, "resizing", "average")
PATH_OUT_RESIZE_MAX = os.path.join(PATH_OUTPUT, "resizing", "max")
PATH_OUT_READY_AVG = os.path.join(PATH_OUTPUT, "ready", "average")
PATH_OUT_READY_MAX = os.path.join(PATH_OUTPUT, "ready", "max")
PATH_DATASET = os.path.join(CURRENT_DIR, "dataset")
PATH_ANN = os.path.join(CURRENT_DIR, "ann")
PATH_PREVIEW = os.path.join(CURRENT_DIR, "preview")
PATH_LOG = os.path.join(CURRENT_DIR, "log")

KELAS = ["aksun_ca", "aksun_ga", "aksun_ja", "aksun_ka", "aksun_na", "aksun_nga", "aksun_pa", "aksun_ta", "aksun_va", "aksun_wa"]
JUMLAH_SAMPEL_PER_KELAS = 20

def get_app_paths():
    return {
        "input": PATH_INPUT,
        "output": PATH_OUTPUT,
        "dataset": PATH_DATASET,
        "ann": PATH_ANN,
        "preview": PATH_PREVIEW,
        "log": PATH_LOG
    }

def create_required_folders():
    paths = [
        PATH_INPUT, PATH_OUT_GS, PATH_OUT_BIN, 
        PATH_OUT_RESIZE_AVG, PATH_OUT_RESIZE_MAX, 
        PATH_OUT_READY_AVG, PATH_OUT_READY_MAX,
        PATH_DATASET, PATH_ANN, PATH_PREVIEW, PATH_LOG
    ]
    for p in paths:
        os.makedirs(p, exist_ok=True)

def write_log(message):
    log_file = os.path.join(PATH_LOG, "app_log.txt")
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    msg = f"[{timestamp}] {message}"
    with open(log_file, "a") as f:
        f.write(msg + "\n")
    print(msg)

# ====================================================================
# FUNCTION / LIBRARY
# ====================================================================
def baca_gambar(dir_in, file_input):
    path = os.path.join(dir_in, file_input)
    if not os.path.exists(path):
        return None
    pic = plt.imread(path)
    if pic.dtype != np.uint8:
        pic = (pic * 255).astype(np.uint8)
    if len(pic.shape) == 2:
        temp = np.zeros(shape=(pic.shape[0], pic.shape[1], 3), dtype=np.uint8)
        temp[:, :, 0] = pic
        temp[:, :, 1] = pic
        temp[:, :, 2] = pic
        pic = temp
    if pic.shape[2] > 3:
        pic = pic[:, :, 0:3]
    return pic

def grayscale(pic):
    row, col = pic.shape[0], pic.shape[1]
    pic_gs = np.zeros(shape=(row, col), dtype=np.uint8)
    r = pic[:, :, 0].astype(np.float32)
    g = pic[:, :, 1].astype(np.float32)
    b = pic[:, :, 2].astype(np.float32)
    average = (r + g + b) / 3
    pic_gs[:, :] = average[:, :]
    return pic_gs

def otsu_threshold(pic_gs):
    hist = np.zeros(shape=(256), dtype=np.float64)
    row, col = pic_gs.shape
    for i in range(0, row):
        for j in range(0, col):
            nilai = pic_gs[i, j]
            hist[nilai] += 1
    total = row * col
    sum_total = 0
    for i in range(0, 256):
        sum_total += i * hist[i]
    sum_background = 0
    weight_background = 0
    var_max = -1
    th = 127
    for i in range(0, 256):
        weight_background += hist[i]
        if weight_background == 0: continue
        weight_foreground = total - weight_background
        if weight_foreground == 0: break
        sum_background += i * hist[i]
        mean_background = sum_background / weight_background
        mean_foreground = (sum_total - sum_background) / weight_foreground
        var_between = weight_background * weight_foreground * ((mean_background - mean_foreground) ** 2)
        if var_between > var_max:
            var_max = var_between
            th = i
    return th

def binarisasi(pic_gs, th_manual=90):
    th_otsu = otsu_threshold(pic_gs)
    th = th_manual if th_otsu > th_manual else th_otsu
    row, col = pic_gs.shape
    pic_bin = np.zeros(shape=(row, col), dtype=np.uint8)
    for i in range(0, row):
        for j in range(0, col):
            if pic_gs[i, j] < th:
                pic_bin[i, j] = 255
            else:
                pic_bin[i, j] = 0
    return pic_bin, th

def hapus_noise_titik(pic_bin, min_neighbor=2):
    row, col = pic_bin.shape
    pic_clean = np.zeros(shape=(row, col), dtype=np.uint8)
    for i in range(1, row - 1):
        for j in range(1, col - 1):
            if pic_bin[i, j] == 255:
                counter = 0
                for k in range(i - 1, i + 2):
                    for l in range(j - 1, j + 2):
                        if pic_bin[k, l] == 255:
                            counter += 1
                if counter >= min_neighbor:
                    pic_clean[i, j] = 255
                else:
                    pic_clean[i, j] = 0
    return pic_clean

def crop_objek(pic_bin, padding_ratio=0.25):
    row, col = pic_bin.shape
    row_sum = np.zeros(shape=(row), dtype=np.uint16)
    col_sum = np.zeros(shape=(col), dtype=np.uint16)
    for i in range(0, row):
        counter = 0
        for j in range(0, col):
            if pic_bin[i, j] == 255: counter += 1
        row_sum[i] = counter
    for j in range(0, col):
        counter = 0
        for i in range(0, row):
            if pic_bin[i, j] == 255: counter += 1
        col_sum[j] = counter
    row_isi = []
    col_isi = []
    batas_row = 2
    batas_col = 2
    for i in range(0, row):
        if row_sum[i] >= batas_row: row_isi.append(i)
    for j in range(0, col):
        if col_sum[j] >= batas_col: col_isi.append(j)
    if len(row_isi) == 0 or len(col_isi) == 0:
        return pic_bin
    r_min = min(row_isi)
    r_max = max(row_isi)
    c_min = min(col_isi)
    c_max = max(col_isi)
    tinggi = r_max - r_min + 1
    lebar = c_max - c_min + 1
    pad_r = int(padding_ratio * tinggi)
    pad_c = int(padding_ratio * lebar)
    r_min = max(0, r_min - pad_r)
    r_max = min(row - 1, r_max + pad_r)
    c_min = max(0, c_min - pad_c)
    c_max = min(col - 1, c_max + pad_c)
    pic_crop = pic_bin[r_min:r_max + 1, c_min:c_max + 1]
    return pic_crop

def buat_kanvas_persegi(pic_crop):
    row, col = pic_crop.shape
    ukuran = max(row, col)
    canvas = np.zeros(shape=(ukuran, ukuran), dtype=np.uint8)
    mulai_row = int((ukuran - row) / 2)
    mulai_col = int((ukuran - col) / 2)
    canvas[mulai_row:mulai_row + row, mulai_col:mulai_col + col] = pic_crop
    return canvas

def down_pooling(pic, m, n, mode_pooling):
    row_asal, col_asal = pic.shape
    row_hasil, col_hasil = m, n
    pic_res = np.zeros(shape=(row_hasil, col_hasil), dtype=np.float32)
    
    for i_res in range(0, row_hasil):
        for j_res in range(0, col_hasil):
            r_start = int(i_res * row_asal / row_hasil)
            r_end = int((i_res + 1) * row_asal / row_hasil)
            c_start = int(j_res * col_asal / col_hasil)
            c_end = int((j_res + 1) * col_asal / col_hasil)
            
            if r_end <= r_start: r_end = r_start + 1
            if c_end <= c_start: c_end = c_start + 1
            
            if mode_pooling == "average":
                jumlah = 0
                counter = 0
                for k in range(r_start, r_end):
                    for l in range(c_start, c_end):
                        jumlah += int(pic[k, l])
                        counter += 1
                pic_res[i_res, j_res] = jumlah / counter
            elif mode_pooling == "max":
                nilai_max = 0
                for k in range(r_start, r_end):
                    for l in range(c_start, c_end):
                        if pic[k, l] > nilai_max:
                            nilai_max = pic[k, l]
                pic_res[i_res, j_res] = nilai_max

    pic_final = np.zeros(shape=(row_hasil, col_hasil), dtype=np.uint8)
    for i in range(0, row_hasil):
        for j in range(0, col_hasil):
            if pic_res[i, j] > 0:
                pic_final[i, j] = 255
            else:
                pic_final[i, j] = 0
    return pic_final, pic_res

def ubah_ke_rgb(pic_gs):
    row, col = pic_gs.shape
    pic_rgb = np.zeros(shape=(row, col, 3), dtype=np.uint8)
    pic_rgb[:, :, 0] = pic_gs
    pic_rgb[:, :, 1] = pic_gs
    pic_rgb[:, :, 2] = pic_gs
    return pic_rgb

def simpan_debug(dir_out, file_input, pic_ori, pic_gs, pic_bin, pic_clean, pic_crop, pic_square, pic_ready, mode_pooling):
    dir_debug = os.path.join(PATH_PREVIEW, "debug_" + mode_pooling)
    os.makedirs(dir_debug, exist_ok=True)
    plt.figure(figsize=(14, 4))
    plt.subplot(1, 7, 1); plt.title("Original"); plt.imshow(pic_ori); plt.axis("off")
    plt.subplot(1, 7, 2); plt.title("Grayscale"); plt.imshow(pic_gs, cmap="gray"); plt.axis("off")
    plt.subplot(1, 7, 3); plt.title("Binary"); plt.imshow(pic_bin, cmap="gray"); plt.axis("off")
    plt.subplot(1, 7, 4); plt.title("Clean"); plt.imshow(pic_clean, cmap="gray"); plt.axis("off")
    plt.subplot(1, 7, 5); plt.title("Crop"); plt.imshow(pic_crop, cmap="gray"); plt.axis("off")
    plt.subplot(1, 7, 6); plt.title("Square"); plt.imshow(pic_square, cmap="gray"); plt.axis("off")
    plt.subplot(1, 7, 7); plt.title("Ready"); plt.imshow(pic_ready, cmap="gray"); plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(dir_debug, file_input + "_debug.jpg"), dpi=150)
    plt.close()

# ====================================================================
# BATCH PROCESSING FUNCTIONS (With app passed for UI Updates)
# ====================================================================
def process_grayscale_batch(app):
    write_log("Mulai Color-to-Grayscale Conversion...")
    app.preview_stage.set("Grayscale")
    input_dir = app.input_path.get()
    for kelas in KELAS:
        for idx in range(JUMLAH_SAMPEL_PER_KELAS):
            fname = f"{kelas} ({idx}).jpg"
            pic = baca_gambar(input_dir, fname)
            if pic is not None:
                pic_gs = grayscale(pic)
                plt.imsave(os.path.join(PATH_OUT_GS, fname), pic_gs, cmap="gray")
                
                # Update UI agar bisa dilihat prosesnya satu per satu
                app.preview_class.set(kelas)
                app.preview_index.set(idx)
                app.refresh_preview()
                app.root.update()
                
    write_log("Color-to-Grayscale Conversion selesai.")
    messagebox.showinfo("Sukses", "Grayscale Conversion selesai!")

def process_binarization_batch(app):
    write_log("Mulai Binarization...")
    app.preview_stage.set("Binarization")
    input_dir = app.input_path.get()
    for kelas in KELAS:
        for idx in range(JUMLAH_SAMPEL_PER_KELAS):
            fname = f"{kelas} ({idx}).jpg"
            pic = baca_gambar(input_dir, fname)
            if pic is not None:
                pic_gs = grayscale(pic)
                pic_bin, _ = binarisasi(pic_gs)
                plt.imsave(os.path.join(PATH_OUT_BIN, fname), pic_bin, cmap="gray")
                
                # Update UI agar bisa dilihat prosesnya satu per satu
                app.preview_class.set(kelas)
                app.preview_index.set(idx)
                app.refresh_preview()
                app.root.update()
                
    write_log("Binarization selesai.")
    messagebox.showinfo("Sukses", "Binarization selesai!")

def process_resizing_batch(app, row_size, col_size, mode_pooling):
    write_log(f"Mulai Resizing (Pooling: {mode_pooling})...")
    app.preview_stage.set("Ready")
    input_dir = app.input_path.get()
    out_dir_res = PATH_OUT_RESIZE_AVG if mode_pooling == "average" else PATH_OUT_RESIZE_MAX
    out_dir_ready = PATH_OUT_READY_AVG if mode_pooling == "average" else PATH_OUT_READY_MAX
    
    for kelas in KELAS:
        for idx in range(JUMLAH_SAMPEL_PER_KELAS):
            fname = f"{kelas} ({idx}).jpg"
            pic_ori = baca_gambar(input_dir, fname)
            if pic_ori is not None:
                pic_gs = grayscale(pic_ori)
                pic_bin, th = binarisasi(pic_gs)
                pic_clean = hapus_noise_titik(pic_bin)
                pic_crop = crop_objek(pic_clean)
                pic_square = buat_kanvas_persegi(pic_crop)
                pic_ready, pic_res = down_pooling(pic_square, row_size, col_size, mode_pooling)
                
                pic_ready_rgb = ubah_ke_rgb(pic_ready)
                
                out_name = f"{kelas} ({idx})_ready.jpg"
                plt.imsave(os.path.join(out_dir_res, fname), pic_res, cmap="gray")
                plt.imsave(os.path.join(out_dir_ready, out_name), pic_ready_rgb)
                
                simpan_debug(out_dir_ready, f"{kelas} ({idx})", pic_ori, pic_gs, pic_bin, pic_clean, pic_crop, pic_square, pic_ready, mode_pooling)
                
                # Update UI agar bisa dilihat prosesnya satu per satu
                app.preview_class.set(kelas)
                app.preview_index.set(idx)
                app.refresh_preview()
                app.root.update()
                
    write_log("Resizing & Ready generation selesai.")
    messagebox.showinfo("Sukses", "Resizing dan pembuatan gambar Ready selesai!")

def process_ready_batch(app):
    # Disediakan jika dipanggil secara spesifik, namun logic telah digabung di process_resizing_batch
    pass

def create_dataset_inputs(app, row_size, col_size, mode_pooling):
    write_log(f"Mulai Create Dataset Inputs ({mode_pooling})...")
    juml_kelas = len(KELAS)
    juml_sampel = juml_kelas * JUMLAH_SAMPEL_PER_KELAS
    juml_kolom = row_size * col_size + 1
    
    dataset = np.zeros(shape=(juml_sampel, juml_kolom), dtype=np.uint16)
    for k in range(0, juml_sampel):
        dataset[k, 0] = k
        
    out_dir_ready = PATH_OUT_READY_AVG if mode_pooling == "average" else PATH_OUT_READY_MAX
    k = 0
    for kelas in KELAS:
        for n in range(0, JUMLAH_SAMPEL_PER_KELAS):
            nama_file = f"{kelas} ({n})_ready.jpg"
            path_gambar = os.path.join(out_dir_ready, nama_file)
            if not os.path.exists(path_gambar):
                write_log(f"Gambar hilang: {path_gambar}")
                continue
            pic = plt.imread(path_gambar)
            if pic.dtype != np.uint8:
                pic = (pic * 255).astype(np.uint8)
            if len(pic.shape) == 3: temp = pic[:, :, 0]
            else: temp = pic[:, :]
            
            data = temp.reshape(row_size * col_size)
            dataset[k, 1:juml_kolom] = data
            k += 1
            
            # Agar UI tidak Not Responding saat iterasi
            app.root.update()
            
    nama_file_dataset = f"inputs_{juml_sampel}_{juml_kolom}.npy"
    np.save(os.path.join(PATH_DATASET, nama_file_dataset), dataset)
    write_log(f"Dataset Input disimpan: {nama_file_dataset}")
    return juml_sampel, juml_kolom

def create_dataset_labels(app):
    write_log("Mulai Create Dataset Labels...")
    m = len(KELAS)
    n = JUMLAH_SAMPEL_PER_KELAS
    o = 1
    labels = np.zeros(shape=(m*n, m+o), dtype=float)
    for k in range(0, m*n):
        labels[k, 0] = k
        posisi = int(k/n) + 1
        labels[k, posisi] = 1
        
        # UI Tetap Responsif
        app.root.update()
        
    nama_file = f"labels_{m*n}_{m+o}.npy"
    np.save(os.path.join(PATH_DATASET, nama_file), labels)
    write_log(f"Dataset Labels disimpan: {nama_file}")
    return m*n, m+o

def randomize_dataset(app, input_file, label_file):
    write_log("Mulai Randomize Dataset...")
    inputs = np.load(os.path.join(PATH_DATASET, input_file))
    labels = np.load(os.path.join(PATH_DATASET, label_file))
    m, n = np.shape(inputs)
    r, s = np.shape(labels)
    if m != r:
        write_log("ERROR: Jumlah baris input dan label tidak sama.")
        return
    a = list(range(0, m))
    np.random.shuffle(a)
    inputs_random = np.zeros(shape=(m, n), dtype=float)
    labels_random = np.zeros(shape=(r, s), dtype=float)
    for i in range(0, m):
        inputs_random[i, :] = inputs[a[i], :]
        labels_random[i, :] = labels[a[i], :]
        app.root.update()
        
    np.save(os.path.join(PATH_DATASET, "random_" + input_file), inputs_random)
    np.save(os.path.join(PATH_DATASET, "random_" + label_file), labels_random)
    write_log("Randomize Dataset selesai.")
    messagebox.showinfo("Sukses", "Dataset berhasil diacak!")

# ====================================================================
# ANN FUNCTIONS
# ====================================================================
def sigmoid(a):
    return 1 / (1 + np.exp(-a))

def relu(a):
    return np.maximum(0, a)

def train_ann(app, input_file, label_file, inp_row, inp_col):
    write_log("Mulai Training ANN...")
    try:
        inputs_full = np.load(os.path.join(PATH_DATASET, input_file))
        labels_full = np.load(os.path.join(PATH_DATASET, label_file))
    except Exception as e:
        write_log(f"Error load data ANN: {e}")
        messagebox.showerror("Error Load Dataset", f"Gagal memuat dataset:\n{e}\n\nPastikan sudah jalankan Create Dataset + Label dan Randomize Dataset dengan Row/Col dan Pooling Mode yang sama.")
        return

    inputs = inputs_full[:, 1:]
    labels = labels_full[:, 1:]
    inputs = inputs / 255.0
    
    m, n = inputs.shape
    o, p = labels.shape
    i_n = n
    o_n = p
    h_n = 20
    epochs = 100
    learn_rate = 0.01

    w_i_h = np.random.uniform(-0.5, 0.5, (h_n, i_n))
    w_h_o = np.random.uniform(-0.5, 0.5, (o_n, h_n))
    b_i_h = np.zeros((h_n, 1))
    b_h_o = np.zeros((o_n, 1))
    
    for epoch in range(1, epochs + 1):
        nr_correct = 0
        for inp, label in zip(inputs, labels):
            inp = inp.reshape(inp_row * inp_col, 1)
            label = label.reshape(o_n, 1)
            
            h_pre = b_i_h + w_i_h @ inp
            h = sigmoid(h_pre)
            
            o_pre = b_h_o + w_h_o @ h
            output = sigmoid(o_pre)
            
            nr_correct += int(np.argmax(output) == np.argmax(label))
            
            delta_o = output - label
            w_h_o += -learn_rate * delta_o @ np.transpose(h)
            b_h_o += -learn_rate * delta_o
            
            delta_h = np.transpose(w_h_o) @ delta_o * (h * (1 - h))
            w_i_h += -learn_rate * delta_h @ np.transpose(inp)
            b_i_h += -learn_rate * delta_h
            
        if epoch % 10 == 0 or epoch == 1:
            acc = round((nr_correct / inputs.shape[0]) * 100, 2)
            write_log(f"Epoch = {epoch}, Accuracy: {acc}%")
            
        # Update UI untuk menghindari Not Responding
        app.root.update()

    np.save(os.path.join(PATH_ANN, "a3_b_i_h.npy"), b_i_h)
    np.save(os.path.join(PATH_ANN, "a3_w_i_h.npy"), w_i_h)
    np.save(os.path.join(PATH_ANN, "a3_b_h_o.npy"), b_h_o)
    np.save(os.path.join(PATH_ANN, "a3_w_h_o.npy"), w_h_o)
    write_log("Training ANN Selesai.")
    messagebox.showinfo("Sukses", "Training ANN selesai! Model tersimpan.")

def test_ann_by_index(index1, input_file, label_file, inp_row, inp_col):
    try:
        inputs_full = np.load(os.path.join(PATH_DATASET, input_file))
        labels_full = np.load(os.path.join(PATH_DATASET, label_file))
        b_i_h = np.load(os.path.join(PATH_ANN, "a3_b_i_h.npy"))
        w_i_h = np.load(os.path.join(PATH_ANN, "a3_w_i_h.npy"))
        b_h_o = np.load(os.path.join(PATH_ANN, "a3_b_h_o.npy"))
        w_h_o = np.load(os.path.join(PATH_ANN, "a3_w_h_o.npy"))
    except Exception as e:
        messagebox.showerror("Error Load File", f"Gagal memuat file:\n{e}\n\nPastikan sudah jalankan:\n1. Create Dataset + Label\n2. Randomize Dataset\n3. ANN Training\n(dengan Row/Col dan Pooling Mode yang sama)")
        return None, None, None, None, None

    inputs = inputs_full[:, 1:] / 255.0
    labels = labels_full[:, 1:]
    
    if index1 < 0 or index1 >= len(inputs):
        messagebox.showerror("Error", "Index di luar batas dataset.")
        return None, None, None, None, None
        
    inp = inputs[index1]
    label_asli_arr = labels[index1]
    
    h_pre = b_i_h + w_i_h @ inp.reshape(inp_row * inp_col, 1)
    h = sigmoid(h_pre)
    o_pre = b_h_o + w_h_o @ h
    output = sigmoid(o_pre)
    
    def konversi(array):
        idx = array.argmax()
        return KELAS[idx]
        
    label_hasil = konversi(output)
    label_asli = konversi(label_asli_arr)
    
    orig_idx = int(inputs_full[index1, 0])
    orig_kelas = int(labels_full[index1, 1:].argmax())
    
    return label_hasil, label_asli, inp.reshape(inp_row, inp_col), orig_idx, orig_kelas

# ====================================================================
# GUI APPLICATION
# ====================================================================
class AppGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Aksara Vision — Image Processing & ANN")
        self.root.geometry("1280x800")

        # colors
        self.BG = "#f0f2f5"
        self.CARD = "#ffffff"
        self.BORDER = "#d0d5dd"
        self.TEXT = "#1a1a2e"
        self.MUTED = "#667085"
        self.BLUE = "#2563eb"
        self.BLUE_HOVER = "#1d4ed8"
        self.GREEN = "#059669"
        self.HDR = "#0f172a"

        self.root.configure(bg=self.BG)

        style = ttk.Style()
        style.theme_use("clam")

        style.configure(".", background=self.CARD, foreground=self.TEXT,
                        fieldbackground=self.CARD, font=("Segoe UI", 10))
        style.configure("TFrame", background=self.BG)
        style.configure("TLabel", background=self.BG, foreground=self.TEXT)
        style.configure("TRadiobutton", background=self.CARD, foreground=self.TEXT, font=("Segoe UI", 10))
        style.map("TRadiobutton", background=[("active", "#f8fafc")])

        style.configure("TEntry", fieldbackground="#f8fafc", foreground=self.TEXT,
                        bordercolor=self.BORDER, insertcolor=self.BLUE, font=("Segoe UI", 10))
        style.map("TEntry", fieldbackground=[("focus", "#ffffff")])

        style.configure("TCombobox", fieldbackground="#f8fafc", foreground=self.TEXT,
                        bordercolor=self.BORDER, arrowcolor=self.BLUE, font=("Segoe UI", 10))
        style.map("TCombobox",
                  fieldbackground=[("readonly", "#f8fafc"), ("focus", "#ffffff")],
                  foreground=[("readonly", self.TEXT)])

        style.configure("TSeparator", background=self.BORDER)

        self.input_path = tk.StringVar(value=PATH_INPUT)
        self.preview_class = tk.StringVar(value=KELAS[0])
        self.preview_index = tk.IntVar(value=0)
        self.preview_stage = tk.StringVar(value="Original")
        self.pooling_mode = tk.StringVar(value="average")
        self.row_size = tk.StringVar(value="")
        self.col_size = tk.StringVar(value="")

        self.last_test_img = None
        self.last_test_true_label = ""
        self.last_test_pred_label = ""
        self.last_test_orig_idx = 0
        self.last_test_orig_kelas = 0

        self.setup_ui()
        create_required_folders()

    def setup_ui(self):
        # ─── ROOT ───
        root = tk.Frame(self.root, bg=self.BG)
        root.pack(fill=tk.BOTH, expand=True, padx=14, pady=14)

        # ─── LEFT ───
        left = tk.Frame(root, bg=self.CARD, highlightbackground=self.BORDER, highlightthickness=1)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10), ipadx=20, ipady=16)

        # ─── RIGHT ───
        right = tk.Frame(root, bg=self.CARD, highlightbackground=self.BORDER, highlightthickness=1)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # ═══════ LEFT CONTENT ═══════
        tk.Label(left, text="Pengaturan", font=("Segoe UI", 14, "bold"),
                 fg=self.HDR, bg=self.CARD).pack(anchor=tk.W, pady=(0, 12))

        # Pooling
        tk.Label(left, text="Pooling Mode", font=("Segoe UI", 10, "bold"),
                 fg=self.TEXT, bg=self.CARD).pack(anchor=tk.W, pady=(0, 4))
        tk.Radiobutton(left, text="Average Pooling", variable=self.pooling_mode, value="average",
                       font=("Segoe UI", 10), fg=self.TEXT, bg=self.CARD,
                       activebackground=self.CARD, activeforeground=self.BLUE,
                       selectcolor=self.CARD, highlightthickness=0
                       ).pack(anchor=tk.W, padx=8, pady=1)
        tk.Radiobutton(left, text="Max Pooling", variable=self.pooling_mode, value="max",
                       font=("Segoe UI", 10), fg=self.TEXT, bg=self.CARD,
                       activebackground=self.CARD, activeforeground=self.BLUE,
                       selectcolor=self.CARD, highlightthickness=0
                       ).pack(anchor=tk.W, padx=8, pady=1)

        # Output size
        tk.Label(left, text="Output Size (Row × Col)", font=("Segoe UI", 10, "bold"),
                 fg=self.TEXT, bg=self.CARD).pack(anchor=tk.W, pady=(12, 4))
        sz = tk.Frame(left, bg=self.CARD)
        sz.pack(fill=tk.X, padx=8)
        tk.Label(sz, text="Row:", font=("Segoe UI", 10), fg=self.TEXT, bg=self.CARD).pack(side=tk.LEFT)
        ttk.Entry(sz, textvariable=self.row_size, width=5).pack(side=tk.LEFT, padx=(4, 12))
        tk.Label(sz, text="Col:", font=("Segoe UI", 10), fg=self.TEXT, bg=self.CARD).pack(side=tk.LEFT)
        ttk.Entry(sz, textvariable=self.col_size, width=5).pack(side=tk.LEFT, padx=(4, 0))

        # Input folder
        tk.Label(left, text="Folder Input", font=("Segoe UI", 10, "bold"),
                 fg=self.TEXT, bg=self.CARD).pack(anchor=tk.W, pady=(12, 4))
        folder_frame = tk.Frame(left, bg=self.CARD)
        folder_frame.pack(fill=tk.X, padx=8, pady=(0, 8))
        tk.Label(folder_frame, textvariable=self.input_path,
                 font=("Segoe UI", 8), fg=self.MUTED, bg=self.CARD,
                 wraplength=200, anchor=tk.W, justify=tk.LEFT).pack(fill=tk.X, pady=(0, 6))
        tk.Button(folder_frame, text="Pilih Folder Input",
                  font=("Segoe UI", 9, "bold"),
                  fg="white", bg=self.BLUE, activebackground=self.BLUE_HOVER,
                  activeforeground="white", bd=0, padx=10, pady=5,
                  cursor="hand2", command=self.pilih_folder_input
                  ).pack(fill=tk.X)

        # separator
        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=14)

        # Steps
        steps = [
            ("1", "Grayscale", lambda: process_grayscale_batch(self)),
            ("2", "Binarization", lambda: process_binarization_batch(self)),
            ("3", "Resizing (to Ready)", lambda: self._run_step3()),
        ]
        self._header(left, "BATCH PROCESSING")
        for num, lbl, cmd in steps:
            self._btn(left, num, lbl, cmd)

        ttk.Separator(left, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=12)

        steps2 = [
            ("4", "Create Dataset + Label", self.do_create_dataset),
            ("5", "Randomize Dataset", self.do_randomize),
            ("6", "ANN Training", self.do_train_ann),
            ("7", "ANN Testing", self.do_test_ann),
        ]
        self._header(left, "DATASET & ANN")
        for num, lbl, cmd in steps2:
            self._btn(left, num, lbl, cmd)

        # ═══════ RIGHT CONTENT ═══════

        # Toolbar
        tb = tk.Frame(right, bg=self.CARD)
        tb.pack(fill=tk.X, padx=14, pady=(12, 6))

        tk.Label(tb, text="Preview", font=("Segoe UI", 14, "bold"),
                 fg=self.HDR, bg=self.CARD).pack(side=tk.LEFT)

        # Controls
        ctrl = tk.Frame(right, bg=self.CARD)
        ctrl.pack(fill=tk.X, padx=14, pady=(0, 6))

        tk.Label(ctrl, text="Class:", font=("Segoe UI", 10), fg=self.TEXT, bg=self.CARD).pack(side=tk.LEFT)
        cb_class = ttk.Combobox(ctrl, textvariable=self.preview_class, values=KELAS,
                                state="readonly", width=14)
        cb_class.pack(side=tk.LEFT, padx=(4, 12))
        cb_class.bind("<<ComboboxSelected>>", lambda e: self.refresh_preview())

        tk.Label(ctrl, text="Index:", font=("Segoe UI", 10), fg=self.TEXT, bg=self.CARD).pack(side=tk.LEFT)
        cb_idx = ttk.Combobox(ctrl, textvariable=self.preview_index,
                              values=list(range(JUMLAH_SAMPEL_PER_KELAS)),
                              state="readonly", width=4)
        cb_idx.pack(side=tk.LEFT, padx=(4, 8))
        cb_idx.bind("<<ComboboxSelected>>", lambda e: self.refresh_preview())

        for txt, cmd in [("< Prev", self.prev_image), ("Next >", self.next_image)]:
            tk.Button(ctrl, text=txt, font=("Segoe UI", 9, "bold"),
                      fg=self.BLUE, bg="#f0f4ff", activebackground="#dbeafe",
                      activeforeground=self.BLUE_HOVER, bd=0, padx=10, pady=4,
                      cursor="hand2", command=cmd
                      ).pack(side=tk.LEFT, padx=3)

        # Stage
        stg = tk.Frame(right, bg=self.CARD)
        stg.pack(fill=tk.X, padx=14, pady=(0, 8))

        tk.Label(stg, text="Stage:", font=("Segoe UI", 10), fg=self.TEXT, bg=self.CARD).pack(side=tk.LEFT)
        stages = ["Original", "Grayscale", "Binarization", "Resizing", "Ready", "ANN Test Result"]
        cb_stage = ttk.Combobox(stg, textvariable=self.preview_stage, values=stages,
                                state="readonly", width=18)
        cb_stage.pack(side=tk.LEFT, padx=(4, 0))
        cb_stage.bind("<<ComboboxSelected>>", lambda e: self.on_stage_change())

        # ANN test (hidden by default)
        self.ann_test_frame = tk.Frame(right, bg=self.CARD)
        tk.Label(self.ann_test_frame, text="Test Index (0-199):",
                 font=("Segoe UI", 10), fg=self.TEXT, bg=self.CARD).pack(side=tk.LEFT)
        self.ann_test_index_var = tk.StringVar()
        ttk.Entry(self.ann_test_frame, textvariable=self.ann_test_index_var, width=8
                  ).pack(side=tk.LEFT, padx=8)
        tk.Button(self.ann_test_frame, text="Run", font=("Segoe UI", 9, "bold"),
                  fg="white", bg=self.BLUE, activebackground=self.BLUE_HOVER,
                  activeforeground="white", bd=0, padx=16, pady=4,
                  cursor="hand2", command=self.run_ann_test_index
                  ).pack(side=tk.LEFT)
        self.ann_test_frame.pack(fill=tk.X, padx=14)
        self.ann_test_frame.pack_forget()

        # Canvas
        self.cv = tk.Frame(right, bg="#f8fafc", highlightbackground=self.BORDER, highlightthickness=1)
        self.cv.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 12))

        self.fig, (self.ax_left, self.ax_right) = plt.subplots(1, 2, figsize=(10, 5.5))
        self.fig.patch.set_facecolor("#f8fafc")
        for ax in (self.ax_left, self.ax_right):
            ax.set_facecolor("#f8fafc")
            for s in ax.spines.values():
                s.set_color(self.BORDER)
            ax.tick_params(colors=self.MUTED, labelsize=7)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.cv)
        w = self.canvas.get_tk_widget()
        w.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        w.configure(bg="#f8fafc", highlightthickness=0)

        self.refresh_preview()

    def _header(self, parent, text):
        tk.Label(parent, text=text, font=("Segoe UI", 9, "bold"),
                 fg=self.MUTED, bg=self.CARD).pack(anchor=tk.W, pady=(0, 6))

    def _btn(self, parent, num, label, command):
        btn = tk.Button(parent, text=f"  {num}. {label}", font=("Segoe UI", 10),
                        fg=self.BLUE, bg="#f0f4ff", activebackground="#dbeafe",
                        activeforeground=self.BLUE_HOVER, bd=0,
                        padx=12, pady=7, anchor=tk.W, cursor="hand2",
                        command=command)
        btn.pack(fill=tk.X, pady=3, padx=8)
        return btn

    def pilih_folder_input(self):
        folder = filedialog.askdirectory(
            title="Pilih Folder Input Gambar",
            initialdir=self.input_path.get()
        )
        if folder:
            self.input_path.set(folder)
            write_log(f"Folder input diubah: {folder}")

    def _get_size(self):
        try:
            r = int(self.row_size.get())
            c = int(self.col_size.get())
            if r > 0 and c > 0:
                return r, c
        except ValueError:
            pass
        messagebox.showwarning("Ukuran", "Isi Row dan Col dengan angka positif sebelum melanjutkan.")
        return None, None

    def _run_step3(self):
        r, c = self._get_size()
        if r is None:
            return
        process_resizing_batch(self, r, c, self.pooling_mode.get())
        
    def _switch_to_single_axis(self):
        if hasattr(self, 'ax_left'):
            self.ax_left.remove()
            self.ax_right.remove()
            del self.ax_left, self.ax_right
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#f8fafc")
        for s in self.ax.spines.values():
            s.set_color(self.BORDER)
        self.ax.tick_params(colors=self.MUTED, labelsize=7)

    def _switch_to_dual_axis(self):
        if hasattr(self, 'ax'):
            self.ax.remove()
            del self.ax
        self.ax_left = self.fig.add_subplot(121)
        self.ax_right = self.fig.add_subplot(122)
        for ax in (self.ax_left, self.ax_right):
            ax.set_facecolor("#f8fafc")
            for s in ax.spines.values():
                s.set_color(self.BORDER)
            ax.tick_params(colors=self.MUTED, labelsize=7)

    def on_stage_change(self):
        if self.preview_stage.get() == "ANN Test Result":
            self._switch_to_single_axis()
            self.ann_test_frame.pack(fill=tk.X, before=self.cv)
        else:
            self._switch_to_dual_axis()
            self.ann_test_frame.pack_forget()
        self.refresh_preview()
        
    def prev_image(self):
        if self.preview_stage.get() == "ANN Test Result":
            return
        val = self.preview_index.get()
        if val > 0:
            self.preview_index.set(val - 1)
            self.refresh_preview()
            
    def next_image(self):
        if self.preview_stage.get() == "ANN Test Result":
            return
        val = self.preview_index.get()
        if val < JUMLAH_SAMPEL_PER_KELAS - 1:
            self.preview_index.set(val + 1)
            self.refresh_preview()
            
    def refresh_preview(self):
        stage = self.preview_stage.get()

        # --- Single Axis: ANN Test Result (tampil besar) ---
        if stage == "ANN Test Result":
            if not hasattr(self, 'ax'):
                self.canvas.draw()
                return
            self.ax.clear()
            self.ax.axis("off")
            if self.last_test_img is not None:
                self.ax.imshow(self.last_test_img, cmap="Greys")
                self.ax.set_title(
                    f"ANN Test Result\nTrue: {self.last_test_true_label} | Pred: {self.last_test_pred_label}",
                    fontsize=12, fontweight="bold"
                )
            else:
                self.ax.text(0.5, 0.5, "Belum ada test ANN.\nKlik tombol 'ANN Testing by Index'.", ha='center', va='center', fontsize=11)
            self.canvas.draw()
            return

        # --- Dual Axis: Input (kiri) + Hasil Proses (kanan) ---
        self.ax_left.clear()
        self.ax_left.axis("off")
        self.ax_right.clear()
        self.ax_right.axis("off")

        kelas = self.preview_class.get()
        idx = self.preview_index.get()
        fname = f"{kelas} ({idx}).jpg"

        # Kiri: Original
        try:
            path_ori = os.path.join(self.input_path.get(), fname)
            img_ori = plt.imread(path_ori)
            self.ax_left.imshow(img_ori)
            self.ax_left.set_title(f"Input - {fname}", fontsize=9, fontweight="bold")
        except Exception:
            self.ax_left.text(0.5, 0.5, "Gambar tidak ditemukan", ha='center', va='center')

        # Kanan: Stage terpilih
        stage_map = {
            "Original":      (None, None),
            "Grayscale":     (PATH_OUT_GS, "gray"),
            "Binarization":  (PATH_OUT_BIN, "gray"),
            "Resizing":      (PATH_OUT_RESIZE_AVG if self.pooling_mode.get() == "average" else PATH_OUT_RESIZE_MAX, "gray"),
            "Ready":         (PATH_OUT_READY_AVG if self.pooling_mode.get() == "average" else PATH_OUT_READY_MAX, "gray"),
        }

        if stage in stage_map:
            out_dir, cmap = stage_map[stage]
            if out_dir is None:
                self.ax_right.text(0.5, 0.5, "Original\n(sama dengan kiri)", ha='center', va='center', fontsize=9)
            else:
                try:
                    p = os.path.join(out_dir, f"{kelas} ({idx})_ready.jpg") if stage == "Ready" else os.path.join(out_dir, fname)
                    img = plt.imread(p)
                    self.ax_right.imshow(img, cmap=cmap)
                    self.ax_right.set_title(f"{stage} - {fname}", fontsize=9, fontweight="bold")
                except Exception:
                    self.ax_right.text(0.5, 0.5, "Belum diproses.", ha='center', va='center', fontsize=9)
        else:
            self.ax_right.text(0.5, 0.5, "Pilih tahap proses.", ha='center', va='center', fontsize=9)

        self.canvas.draw()
        
    def do_create_dataset(self):
        r, c = self._get_size()
        if r is None:
            return
        m_pool = self.pooling_mode.get()
        s, col = create_dataset_inputs(self, r, c, m_pool)
        m, o = create_dataset_labels(self)
        messagebox.showinfo("Sukses", f"Dataset & Label Dibuat!\nInputs: {s}x{col}\nLabels: {m}x{o}")
        
    def do_randomize(self):
        r, c = self._get_size()
        if r is None:
            return
        col = r * c + 1
        m_pool = self.pooling_mode.get()
        in_file = f"inputs_200_{col}.npy"
        lb_file = "labels_200_11.npy"
        randomize_dataset(self, in_file, lb_file)
        
    def do_train_ann(self):
        r, c = self._get_size()
        if r is None:
            return
        col = r * c + 1
        in_file = f"random_inputs_200_{col}.npy"
        lb_file = "random_labels_200_11.npy"
        train_ann(self, in_file, lb_file, r, c)
        
    def do_test_ann(self):
        # Cukup pindah ke stage ANN Test Result, kontrol input ada di panel kanan
        self.preview_stage.set("ANN Test Result")
        self.on_stage_change()  # Panggil manual supaya frame input index muncul
        
    def run_ann_test_index(self):
        try:
            idx = int(self.ann_test_index_var.get())
        except ValueError:
            messagebox.showerror("Error", "Masukkan angka index yang valid (0-199).")
            return

        if idx < 0 or idx > 199:
            messagebox.showerror("Error", "Index di luar batas (0-199).")
            return
            
        r, c = self._get_size()
        if r is None:
            return
        col = r * c + 1
        in_file = f"random_inputs_200_{col}.npy"
        lb_file = "random_labels_200_11.npy"
        
        try:
            res_label, true_label, img_data, orig_idx, orig_kelas = test_ann_by_index(idx, in_file, lb_file, r, c)
        except Exception as e:
            messagebox.showerror("Error Test ANN", f"Terjadi error saat testing:\n{e}")
            return
            
        if res_label is not None:
            # Simpan hasil test
            self.last_test_img = img_data
            self.last_test_true_label = true_label
            self.last_test_pred_label = res_label
            self.last_test_orig_idx = orig_idx
            self.last_test_orig_kelas = orig_kelas
            
            # Preview otomatis nunjukin gambar asli yang sesuai
            self.preview_class.set(KELAS[orig_kelas])
            self.preview_index.set(orig_idx)
            
            self.refresh_preview()
            
            messagebox.showinfo("ANN Test Result", f"Index: {idx}\nLabel Asli: {true_label}\nHasil Prediksi: {res_label}")

if __name__ == "__main__":
    root = tk.Tk()
    app = AppGUI(root)
    root.mainloop()
