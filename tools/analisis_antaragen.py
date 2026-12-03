"""analisis_antaragen.py -- analisis statistik PPO (state-based) vs student (vision-based), Subbab 3.4.4.

Pemakaian (dari folder tools):
    python analisis_antaragen.py --ppo hasil_eval\\ppo\\per_seed.csv --student hasil_eval\\vision\\per_seed.csv
    python analisis_antaragen.py --selftest          # uji sanity pada data tiruan

Unit analisis : seed pelatihan (n = 3 per agen per lintasan).
Metrik        : SR, lap_time, gate_margin, jerk_rms, infer_mean_ms.
Selisih       : PPO - student.
Aturan        : seed tanpa episode berhasil (SR = 0) dikeluarkan HANYA dari lap_time
                (kolom lap_time-nya memang kosong/NaN); pada SR ia tetap masuk sebagai 0%.
                Nilai NaN pada metrik mana pun dibuang per metrik; bila satu kelompok
                tinggal < 2 nilai, ukuran efek dan p tidak dihitung (diberi catatan).
Keluaran      : analisis_antaragen.csv (3 lintasan x 5 metrik = 15 baris).
Inferensi utama = ukuran efek + CI bootstrap; nilai p hanya pelengkap.
"""
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["SR", "lap_time", "gate_margin", "jerk_rms", "infer_mean_ms"]
B = 10_000
RNG_SEED = 20261203  # tetap agar hasil dapat diulang


def hedges_g(x, y):
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return np.nan
    sp = np.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2))
    if sp == 0:
        return np.nan
    j = 1 - 3 / (4 * (n1 + n2 - 2) - 1)
    return j * (x.mean() - y.mean()) / sp


def cliffs_delta(x, y):
    gt = sum(a > b for a in x for b in y)
    lt = sum(a < b for a in x for b in y)
    return (gt - lt) / (len(x) * len(y))


def boot_ci(x, y, rng):
    dx = rng.choice(x, (B, len(x)), replace=True).mean(axis=1)
    dy = rng.choice(y, (B, len(y)), replace=True).mean(axis=1)
    d = dx - dy
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


def compare(x, y, rng):
    x = np.asarray(pd.Series(x).dropna(), float)
    y = np.asarray(pd.Series(y).dropna(), float)
    out = dict(n_ppo=len(x), n_student=len(y), mean_ppo=np.nan, mean_student=np.nan, diff=np.nan,
               ci_low=np.nan, ci_high=np.nan, hedges_g=np.nan, cliffs_delta=np.nan,
               p_welch=np.nan, p_mwu=np.nan, catatan="")
    if len(x) == 0 or len(y) == 0:
        out["catatan"] = "tidak dapat dianalisis (kelompok kosong)"
        return out
    out.update(mean_ppo=x.mean(), mean_student=y.mean(), diff=x.mean() - y.mean())
    out["cliffs_delta"] = cliffs_delta(x, y)
    if len(x) < 2 or len(y) < 2:
        out["catatan"] = "n < 2 pada satu kelompok: CI, g, dan p tidak dihitung"
        return out
    out["ci_low"], out["ci_high"] = boot_ci(x, y, rng)
    out["hedges_g"] = hedges_g(x, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if x.std(ddof=1) == 0 and y.std(ddof=1) == 0:
            out["p_welch"] = np.nan  # varians nol di kedua kelompok: uji t tidak terdefinisi
            out["catatan"] = "varians nol pada kedua kelompok: g dan p Welch tidak terdefinisi"
        else:
            out["p_welch"] = stats.ttest_ind(x, y, equal_var=False).pvalue
        out["p_mwu"] = stats.mannwhitneyu(x, y, alternative="two-sided", method="exact").pvalue
    if len(x) < 3 or len(y) < 3:
        out["catatan"] = (out["catatan"] + "; " if out["catatan"] else "") + "n < 3: baca hati-hati"
    return out


def analyze(ppo, stu):
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for t in sorted(set(ppo.track) | set(stu.track)):
        for m in METRICS:
            a = ppo.loc[ppo.track == t, m] if m in ppo else pd.Series(dtype=float)
            b = stu.loc[stu.track == t, m] if m in stu else pd.Series(dtype=float)
            rows.append(dict(track=t, metrik=m, **compare(a, b, rng)))
    return pd.DataFrame(rows)


def selftest():
    # 1) jawaban diketahui: x = [1,2,3], y = [4,5,6]
    x, y = np.array([1., 2, 3]), np.array([4., 5, 6])
    # sp = 1 ; J = 1 - 3/(4*4-1) = 0.8 ; g = 0.8 * (2-5)/1 = -2.4
    assert abs(hedges_g(x, y) - (-2.4)) < 1e-9, hedges_g(x, y)
    assert cliffs_delta(x, y) == -1.0
    assert cliffs_delta(x, x) == 0.0
    # p Mann-Whitney eksak minimum 3 vs 3 (dua sisi) = 0,10
    r = compare(x, y, np.random.default_rng(1))
    assert abs(r["p_mwu"] - 0.1) < 1e-9, r["p_mwu"]
    assert r["diff"] == -3.0 and r["ci_low"] <= -3.0 <= r["ci_high"]
    # 2) n = 2 lawan 3: p minimum MWU = 0,20
    r = compare([1, 2], [4, 5, 6], np.random.default_rng(1))
    assert abs(r["p_mwu"] - 0.2) < 1e-9, r["p_mwu"]
    # 3) kasus n < 3 pada lap time tidak error (n = 1, n = 0, NaN)
    r = compare([8.6], [8.9, 9.0, 9.1], np.random.default_rng(1))
    assert np.isnan(r["hedges_g"]) and not np.isnan(r["diff"])
    r = compare([np.nan, np.nan, np.nan], [8.9, 9.0, 9.1], np.random.default_rng(1))
    assert "tidak dapat" in r["catatan"]
    # 4) varians nol di kedua kelompok (mis. SR 100 vs 100) tidak error
    r = compare([100, 100, 100], [100, 100, 100], np.random.default_rng(1))
    assert r["diff"] == 0 and np.isnan(r["hedges_g"])
    # 5) keterulangan (seed tetap)
    a = compare(x, y, np.random.default_rng(RNG_SEED)); b = compare(x, y, np.random.default_rng(RNG_SEED))
    assert a["ci_low"] == b["ci_low"] and a["ci_high"] == b["ci_high"]
    # 6) jalur penuh 3 lintasan x 5 metrik = 15 baris, dengan seed gagal (lap_time NaN)
    ppo = pd.DataFrame(dict(track=[1]*3, seed=[1, 2, 3], SR=[100, 100, 0], lap_time=[8.6, 8.5, np.nan],
                            gate_margin=[1.0, .9, 1.1], jerk_rms=[189, 144, 153], infer_mean_ms=[.2, .2, .2]))
    stu = ppo.copy(); stu["lap_time"] = [8.9, np.nan, np.nan]; stu["infer_mean_ms"] = [7., 7.1, 6.9]
    ppo2, stu2 = ppo.copy(), stu.copy(); ppo2["track"] = 2; stu2["track"] = 2
    ppo3, stu3 = ppo.copy(), stu.copy(); ppo3["track"] = 3; stu3["track"] = 3
    res = analyze(pd.concat([ppo, ppo2, ppo3]), pd.concat([stu, stu2, stu3]))
    assert len(res) == 15
    assert res[(res.track == 1) & (res.metrik == "lap_time")].n_student.iloc[0] == 1
    print("SELFTEST LOLOS (hedges_g, cliffs_delta, p MWU eksak 0,10 dan 0,20, kasus n<3, varians nol, 15 baris)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo"); ap.add_argument("--student")
    ap.add_argument("--out", default="analisis_antaragen.csv")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    if not (a.ppo and a.student):
        ap.error("butuh --ppo dan --student (atau --selftest)")
    ppo, stu = pd.read_csv(a.ppo), pd.read_csv(a.student)
    res = analyze(ppo, stu)
    res.to_csv(a.out, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(res.round(3).to_string(index=False))
    print(f"\nDisimpan: {a.out} ({len(res)} baris). Selisih = PPO - student. B = {B}, seed bootstrap = {RNG_SEED}.")
    # peringatan jika jumlah baris per-lintasan tidak 3
    for name, d in (("PPO", ppo), ("student", stu)):
        c = d.groupby("track").size()
        if (c != 3).any():
            print(f"PERINGATAN: {name} tidak memiliki 3 seed pada lintasan {c[c != 3].index.tolist()}")


if __name__ == "__main__":
    main()
