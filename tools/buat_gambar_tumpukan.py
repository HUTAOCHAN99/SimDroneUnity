"""Buat gambar contoh tumpukan 8 citra masukan agen vision-based (Gambar 3.7).

Memakai shard hasil pengumpulan data (img uint8 N x 96 x 96 x 3), dengan aturan tumpukan
yang sama seperti train_student.py: K = 8 frame, jarak 2 keputusan (0,08 s), frame tertua di kiri.

Contoh:
  python buat_gambar_tumpukan.py --data dagger\\track1_seed1\\iter00 --out gambar_3_7.png
  python buat_gambar_tumpukan.py --data dagger\\track1_seed1\\iter00 --rows 3 --out gambar_3_7.png
  python buat_gambar_tumpukan.py --data dagger\\track1_seed1\\iter00 --rows 2 --episode 3 --t 150 --out gambar_3_7.png
"""
import argparse, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder berisi shard_XXXX.npz")
ap.add_argument("--shard", type=int, default=0, help="nomor shard yang dipakai")
ap.add_argument("--episode", type=int, default=None, help="id episode (default: episode pertama di shard)")
ap.add_argument("--t", type=int, default=None, help="indeks keputusan dalam episode (default: tengah episode)")
ap.add_argument("--stack", type=int, default=8)
ap.add_argument("--gap", type=int, default=2)
ap.add_argument("--dt", type=float, default=0.04, help="selang keputusan (detik); 25 Hz = 0,04")
ap.add_argument("--rows", type=int, default=1, help="jumlah baris tata letak (1, 2, 3, ...); 2 baris = 4x2, 3 baris = 3+3+2")
ap.add_argument("--out", default="gambar_3_7.png")
a = ap.parse_args()

f = sorted(glob.glob(os.path.join(a.data, "shard_*.npz")))[a.shard]
z = np.load(f)
img, ep = z["img"], z["ep"].astype(np.int64)
e = int(ep[0]) if a.episode is None else a.episode
idx = np.flatnonzero(ep == e)
if len(idx) == 0:
    raise SystemExit(f"Episode {e} tidak ada di {f}. Ada: {np.unique(ep)[:10]} ...")
need = (a.stack - 1) * a.gap
t = len(idx) // 2 if a.t is None else a.t
t = min(max(t, need), len(idx) - 1)          # pastikan semua frame berasal dari episode yang sama
offs = np.arange(a.stack - 1, -1, -1) * a.gap
frames = img[idx[t - offs]]                   # (K, 96, 96, 3), tertua dulu
print(f"{f} | episode {e} | keputusan ke-{t} | resolusi asli {frames.shape[1:]}")

rows = max(1, min(a.rows, a.stack))
cols = int(np.ceil(a.stack / rows))
fig, axs = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.95), dpi=300, squeeze=False)
for ax in axs.ravel():
    ax.axis("off")                            # sel kosong (mis. baris terakhir 3+3+2) tidak ditampilkan
for k in range(a.stack):                      # urut kiri ke kanan, atas ke bawah; tertua dulu
    ax = axs[k // cols, k % cols]
    ax.axis("on")
    ax.imshow(frames[k], interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    lag = offs[k] * a.dt
    ax.set_title("t" if lag == 0 else f"t−{lag:.2f} s".replace(".", ","), fontsize=7)
plt.tight_layout(pad=0.4)
plt.savefig(a.out)
print("Tersimpan:", a.out)