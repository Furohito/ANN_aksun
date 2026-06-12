# 02b_Create_Label — Membuat Dataset Label (.npy)

## Tujuan
Membuat one-hot encoding label yang sesuai dengan urutan dataset input.

## Alur
1. Label dibuat otomatis berdasarkan jumlah kelas (`m=10`) dan sampel per kelas (`n=20`)
2. 10 kelas → one-hot 10 bit (kolom 1–10)
3. Baris 0–19 = aksun_ca, baris 20–39 = aksun_ga, dst.
4. Kolom 0 = nomor sampel

## Enkoding Label

| Baris | Kelas | One-hot (kolom 1–10) |
|-------|-------|----------------------|
| 0–19 | aksun_ca | `[1,0,0,0,0,0,0,0,0,0]` |
| 20–39 | aksun_ga | `[0,1,0,0,0,0,0,0,0,0]` |
| 40–59 | aksun_ja | `[0,0,1,0,0,0,0,0,0,0]` |
| 60–79 | aksun_ka | `[0,0,0,1,0,0,0,0,0,0]` |
| 80–99 | aksun_na | `[0,0,0,0,1,0,0,0,0,0]` |
| 100–119 | aksun_nga | `[0,0,0,0,0,1,0,0,0,0]` |
| 120–139 | aksun_pa | `[0,0,0,0,0,0,1,0,0,0]` |
| 140–159 | aksun_ta | `[0,0,0,0,0,0,0,1,0,0]` |
| 160–179 | aksun_va | `[0,0,0,0,0,0,0,0,1,0]` |
| 180–199 | aksun_wa | `[0,0,0,0,0,0,0,0,0,1]` |

## Script

| File | Fungsi |
|------|--------|
| `create_dataset_(labels) copy.py` | Membuat one-hot labels |

## Output
- `<mode>/labels_200_11.npy` — dataset label (200 baris × 11 kolom)
