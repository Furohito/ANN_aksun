# 00_Dataset_Mentah — Dataset Mentah

## Tujuan
Folder ini berisi foto mentah Aksara Sunda yang siap diproses ke tahap preprocessing.

## Isi

| Item | Keterangan |
|------|------------|
| `aksun_*.jpg` | 200 file gambar (10 aksara × 20 sampel) — langsung diproses ke `01_ImageProcessing/` |
| `hasil/` | Backup gambar yang sudah diproses (50 file, 5 aksara × 10) |
| `foto_asli/` | Foto asli sebelum cropping (10 file, 1 per aksara) |

## 10 Kelas

```
aksun_ca, aksun_ga, aksun_ja, aksun_ka, aksun_na,
aksun_nga, aksun_pa, aksun_ta, aksun_va, aksun_wa
```

 Format nama file: `aksun_<kelas> (<nomor>).jpg` — nomor 0–19.

## Output
- `aksun_<kelas> (<nomor>).jpg` — langsung dibaca oleh `01_ImageProcessing/Downs Pool GS Kontras.py`
