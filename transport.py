"""
Masalah transportasi: empat metode solusi awal + uji optimalitas MODI.

Replikasi dan verifikasi komputasional atas
Szkutnik-Rogoz dkk. (2021), Energies 14(21), 7010, doi:10.3390/en14217010.

Orientasi matriks mengikuti Tabel 3 artikel:
    baris  i = recipient S1..S8  (permintaan a_i)
    kolom  j = supplier  P1..P6  (pasokan   b_j)

Cara pakai (dari folder induk repositori):
    python src/transport.py
"""
from __future__ import annotations

import csv
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent.parent
EPS = 1e-9
METODE = ["NWC", "Row Minimum", "Least Cost", "VAM"]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def baca_data(folder: Path = ROOT / "data"):
    """Baca matriks biaya, permintaan (baris), dan pasokan (kolom) dari CSV."""
    with open(folder / "biaya.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    kolom = rows[0][1:]
    baris = [r[0] for r in rows[1:]]
    C = np.array([[float(x) for x in r[1:]] for r in rows[1:]])
    with open(folder / "total_baris.csv", newline="", encoding="utf-8") as f:
        a = np.array([float(r[1]) for r in list(csv.reader(f))[1:]])
    with open(folder / "total_kolom.csv", newline="", encoding="utf-8") as f:
        b = np.array([float(r[1]) for r in list(csv.reader(f))[1:]])
    if C.shape != (len(a), len(b)):
        raise ValueError("Ukuran matriks biaya tidak cocok dengan total baris/kolom")
    return C, a, b, baris, kolom


def biaya_total(C, X):
    return float((C * X).sum())


# --------------------------------------------------------------------------
# Metode solusi layak awal
# --------------------------------------------------------------------------
def north_west(C, a, b):
    """North West Corner: mengabaikan biaya, isi dari sel kiri atas."""
    a, b = a.copy(), b.copy()
    m, n = C.shape
    X = np.zeros((m, n))
    i = j = 0
    while i < m and j < n:
        q = min(a[i], b[j])
        if q > 0:
            X[i, j] = q
        a[i] -= q
        b[j] -= q
        if a[i] <= EPS:      # baris habis -> turun
            i += 1
        else:                # kolom habis -> ke kanan
            j += 1
    return X


def row_minimum(C, a, b):
    """Row Minimum: baris demi baris, pilih biaya terkecil yang pasokannya masih ada."""
    a, b = a.copy(), b.copy()
    m, n = C.shape
    X = np.zeros((m, n))
    for i in range(m):
        while a[i] > EPS:
            cand = [j for j in range(n) if b[j] > EPS]
            j = min(cand, key=lambda jj: (C[i, jj], jj))
            q = min(a[i], b[j])
            X[i, j] += q
            a[i] -= q
            b[j] -= q
    return X


def least_cost(C, a, b):
    """Least Cost: pilih sel biaya terkecil di seluruh matriks yang masih aktif."""
    a, b = a.copy(), b.copy()
    m, n = C.shape
    X = np.zeros((m, n))
    while a.sum() > EPS:
        best = None
        for i in range(m):
            if a[i] <= EPS:
                continue
            for j in range(n):
                if b[j] <= EPS:
                    continue
                if best is None or C[i, j] < C[best]:
                    best = (i, j)
        i, j = best
        q = min(a[i], b[j])
        X[i, j] += q
        a[i] -= q
        b[j] -= q
    return X


def _penalti(vals):
    """Selisih dua biaya terkecil; bila hanya satu sel aktif, penaltinya = biaya sel itu."""
    s = sorted(vals)
    return s[1] - s[0] if len(s) > 1 else s[0]


def vam(C, a, b):
    """Vogel's Approximation Method (penalti baris >= penalti kolom -> pilih baris)."""
    a, b = a.copy(), b.copy()
    m, n = C.shape
    X = np.zeros((m, n))
    while a.sum() > EPS:
        baris = [i for i in range(m) if a[i] > EPS]
        kol = [j for j in range(n) if b[j] > EPS]
        r = {i: _penalti([C[i, j] for j in kol]) for i in baris}
        s = {j: _penalti([C[i, j] for i in baris]) for j in kol}
        rk = max(baris, key=lambda i: (r[i], -i))
        sl = max(kol, key=lambda j: (s[j], -j))
        if r[rk] >= s[sl]:
            i = rk
            j = min(kol, key=lambda jj: (C[i, jj], jj))
        else:
            j = sl
            i = min(baris, key=lambda ii: (C[ii, j], ii))
        q = min(a[i], b[j])
        X[i, j] += q
        a[i] -= q
        b[j] -= q
    return X


INISIAL = {"NWC": north_west, "Row Minimum": row_minimum,
           "Least Cost": least_cost, "VAM": vam}


# --------------------------------------------------------------------------
# Basis berbentuk pohon (union-find) dan MODI
# --------------------------------------------------------------------------
class UnionFind:
    def __init__(self, k):
        self.p = list(range(k))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        self.p[rx] = ry
        return True


def bentuk_basis(C, X):
    """Himpunan basis m+n-1 sel yang membentuk pohon.

    Sel positif selalu masuk basis. Jika solusi degenerat (sel positif < m+n-1),
    sel bernilai nol ditambahkan dari biaya terkecil selama tidak membentuk siklus.
    """
    m, n = X.shape
    uf = UnionFind(m + n)
    basis = []
    for i in range(m):
        for j in range(n):
            if X[i, j] > EPS:
                if not uf.union(i, m + j):
                    raise ValueError("Sel positif membentuk siklus: bukan solusi basis")
                basis.append((i, j))
    if len(basis) < m + n - 1:
        sel = sorted(((C[i, j], i, j) for i in range(m) for j in range(n)))
        for _, i, j in sel:
            if len(basis) == m + n - 1:
                break
            if (i, j) not in basis and uf.union(i, m + j):
                basis.append((i, j))
    return basis


def _adjacency(m, n, basis):
    adj = {k: [] for k in range(m + n)}
    for (i, j) in basis:
        adj[i].append(m + j)
        adj[m + j].append(i)
    return adj


def potensial(C, basis):
    """Potensial u_i, v_j dari c_ij = u_i + v_j pada sel basis, dengan u_1 = 0."""
    m, n = C.shape
    adj = _adjacency(m, n, basis)
    nilai = {0: 0.0}
    antrian = deque([0])
    while antrian:
        x = antrian.popleft()
        for y in adj[x]:
            if y in nilai:
                continue
            if x < m:       # x baris, y kolom
                nilai[y] = C[x, y - m] - nilai[x]
            else:           # x kolom, y baris
                nilai[y] = C[y, x - m] - nilai[x]
            antrian.append(y)
    u = np.array([nilai[i] for i in range(m)])
    v = np.array([nilai[m + j] for j in range(n)])
    return u, v


def biaya_peluang(C, u, v):
    """d_ij = c_ij - u_i - v_j. Optimal bila semua d_ij >= 0."""
    return C - u[:, None] - v[None, :]


def cari_siklus(m, n, basis, masuk):
    """Siklus tunggal pada basis + sel masuk, dengan tanda +,-,+,- mulai dari sel masuk."""
    k, l = masuk
    adj = _adjacency(m, n, basis)
    awal, akhir = k, m + l
    induk = {awal: None}
    antrian = deque([awal])
    while antrian:
        x = antrian.popleft()
        if x == akhir:
            break
        for y in adj[x]:
            if y not in induk:
                induk[y] = x
                antrian.append(y)
    jalur = [akhir]
    while induk[jalur[-1]] is not None:
        jalur.append(induk[jalur[-1]])
    jalur.reverse()                      # baris k ... kolom l
    sel = []
    for p, q in zip(jalur[:-1], jalur[1:]):
        sel.append((p, q - m) if p < m else (q, p - m))
    plus = [masuk] + [c for t, c in enumerate(sel) if t % 2 == 1]
    minus = [c for t, c in enumerate(sel) if t % 2 == 0]
    return plus, minus


def modi(C, X, basis, riwayat=True):
    """Iterasi MODI sampai optimal. Mengembalikan X, basis, daftar biaya per iterasi."""
    m, n = C.shape
    X = X.copy()
    basis = list(basis)
    biaya = [biaya_total(C, X)]
    while True:
        u, v = potensial(C, basis)
        d = biaya_peluang(C, u, v)
        # sel basis bernilai 0 secara numerik; abaikan
        i, j = np.unravel_index(np.argmin(d), d.shape)   # paling negatif; seri -> urutan baris
        if d[i, j] >= -EPS:
            return X, basis, biaya, (u, v, d)
        plus, minus = cari_siklus(m, n, basis, (i, j))
        theta = min(X[c] for c in minus)
        keluar = min((c for c in minus if X[c] <= theta + EPS))   # seri theta -> urutan baris
        for c in plus:
            X[c] += theta
        for c in minus:
            X[c] -= theta
        X[keluar] = 0.0
        basis.remove(keluar)
        basis.append((i, j))
        biaya.append(biaya_total(C, X))


# --------------------------------------------------------------------------
# Validasi dengan solver LP standar
# --------------------------------------------------------------------------
def linprog_transport(C, a, b, mode="seimbang"):
    """Selesaikan LP penuh dengan HiGHS.

    mode: "seimbang"     -> semua kendala kesetaraan
          "pasokan_lebih" -> permintaan '=', pasokan '<='
          "pasokan_kurang"-> pasokan '=', permintaan '<='
    """
    m, n = C.shape
    A_baris = np.zeros((m, m * n))
    for i in range(m):
        A_baris[i, i * n:(i + 1) * n] = 1
    A_kolom = np.zeros((n, m * n))
    for j in range(n):
        A_kolom[j, j::n] = 1
    if mode == "seimbang":
        kw = dict(A_eq=np.vstack([A_baris, A_kolom]), b_eq=np.concatenate([a, b]))
    elif mode == "pasokan_lebih":
        kw = dict(A_eq=A_baris, b_eq=a, A_ub=A_kolom, b_ub=b)
    elif mode == "pasokan_kurang":
        kw = dict(A_eq=A_kolom, b_eq=b, A_ub=A_baris, b_ub=a)
    else:
        raise ValueError(mode)
    res = linprog(C.ravel(), bounds=(0, None), method="highs", **kw)
    if res.status != 0:
        raise RuntimeError("linprog gagal: " + res.message)
    return float(res.fun), res.x.reshape(m, n)


def seimbangkan(C, a, b):
    """Tambah baris/kolom dummy berbiaya nol bila total permintaan != total pasokan."""
    sa, sb = a.sum(), b.sum()
    if abs(sa - sb) < EPS:
        return C, a, b, "seimbang"
    m, n = C.shape
    if sb > sa:   # pasokan berlebih -> recipient dummy (baris)
        C2 = np.vstack([C, np.zeros((1, n))])
        return C2, np.append(a, sb - sa), b, "pasokan_lebih"
    C2 = np.hstack([C, np.zeros((m, 1))])   # pasokan kurang -> supplier dummy (kolom)
    return C2, a, np.append(b, sa - sb), "pasokan_kurang"


# --------------------------------------------------------------------------
# Eksperimen
# --------------------------------------------------------------------------
def selesaikan(nama, C, a, b):
    X0 = INISIAL[nama](C, a, b)
    basis = bentuk_basis(C, X0)
    X, basis, biaya, info = modi(C, X0, basis)
    return X0, X, basis, biaya, info


def cek_layak(X, a, b, C=None):
    if (X < -EPS).any():
        raise AssertionError("Ada alokasi negatif")
    if not (np.allclose(X.sum(axis=1), a) and np.allclose(X.sum(axis=0), b)):
        raise AssertionError("Solusi melanggar kendala permintaan/pasokan")


def waktu_rata2(nama, C, a, b, ulang=200):
    t0 = time.perf_counter()
    for _ in range(ulang):
        selesaikan(nama, C, a, b)
    return (time.perf_counter() - t0) / ulang * 1000.0   # ms


def jalankan_utama(C, a, b, baris, kolom):
    """Tabel solusi awal, iterasi MODI, waktu, dan validasi linprog."""
    opt_lp, _ = linprog_transport(C, a, b)
    hasil = {}
    for nama in METODE:
        X0, X, basis, biaya, info = selesaikan(nama, C, a, b)
        cek_layak(X0, a, b)
        cek_layak(X, a, b)
        n_pos = int((X0 > EPS).sum())
        if abs(biaya[-1] - opt_lp) > 1e-6:
            raise AssertionError(f"{nama}: biaya akhir MODI {biaya[-1]} != linprog {opt_lp}")
        if any(biaya[t + 1] > biaya[t] + 1e-9 for t in range(len(biaya) - 1)):
            raise AssertionError(f"{nama}: biaya naik pada suatu iterasi MODI")
        hasil[nama] = dict(X0=X0, X=X, basis=basis, biaya=biaya, info=info,
                           n_positif=n_pos, iterasi=len(biaya) - 1,
                           waktu_ms=waktu_rata2(nama, C, a, b))
    return hasil, opt_lp


def harga_bayangan(C, a, b, u, v, rute):
    """u_i+v_j dari MODI dibandingkan dengan selisih biaya linprog bila a_i dan b_j naik 1."""
    dasar, _ = linprog_transport(C, a, b)
    baris = []
    for (i, j) in rute:
        a2, b2 = a.copy(), b.copy()
        a2[i] += 1
        b2[j] += 1
        nilai, _ = linprog_transport(C, a2, b2)
        baris.append((i, j, u[i] + v[j], nilai - dasar))
    return baris


def sensitivitas_biaya(C, a, b, sel, kenaikan):
    """Biaya optimum dan alokasi pada sel tsb bila biaya sel dinaikkan."""
    out = []
    for dlt in kenaikan:
        C2 = C.copy()
        C2[sel] += dlt
        nilai, X = linprog_transport(C2, a, b)
        out.append((dlt, nilai, X[sel]))
    return out


def batas_kenaikan(C, a, b, sel, maks=5000):
    """Kenaikan terbesar (bilangan bulat) yang masih menjaga rencana lama tetap optimal.

    Selama rencana lama optimal, biaya optimum naik linear: dasar + x_sel * dlt.
    Fungsi biaya optimum konkaf, sehingga pencarian biner valid.
    """
    dasar, X = linprog_transport(C, a, b)
    x0 = X[sel]
    lo, hi = 0, maks
    while lo < hi:
        mid = (lo + hi + 1) // 2
        C2 = C.copy()
        C2[sel] += mid
        nilai, _ = linprog_transport(C2, a, b)
        if abs(nilai - (dasar + x0 * mid)) < 1e-6:
            lo = mid
        else:
            hi = mid - 1
    return lo


def uji_tak_seimbang(C, a, b, kolom_ubah, nilai_baru):
    b2 = b.copy()
    b2[kolom_ubah] = nilai_baru
    C2, a2, b3, mode = seimbangkan(C, a, b2)
    opt_lp, _ = linprog_transport(C, a, b2, mode=mode)
    hasil = {}
    for nama in METODE:
        X0 = INISIAL[nama](C2, a2, b3)
        basis = bentuk_basis(C2, X0)
        X, _, biaya, _ = modi(C2, X0, basis)
        hasil[nama] = biaya[-1]
    return mode, a2, b3, hasil, opt_lp


# --------------------------------------------------------------------------
# Keluaran
# --------------------------------------------------------------------------
def simpan_hasil(hasil, opt_lp, C, a, b, baris, kolom, folder=ROOT / "results"):
    folder.mkdir(exist_ok=True)
    # ringkasan
    with open(folder / "ringkasan.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metode", "biaya_awal", "deviasi_persen", "sel_positif_awal",
                    "iterasi_modi", "waktu_rata2_ms", "biaya_akhir_modi", "linprog"])
        for nama in METODE:
            h = hasil[nama]
            w.writerow([nama, round(h["biaya"][0]),
                        round((h["biaya"][0] - opt_lp) / opt_lp * 100, 2),
                        h["n_positif"], h["iterasi"], round(h["waktu_ms"], 3),
                        round(h["biaya"][-1]), round(opt_lp)])
    # riwayat biaya per iterasi
    panjang = max(len(hasil[n]["biaya"]) for n in METODE)
    with open(folder / "riwayat_biaya.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["iterasi"] + METODE)
        for t in range(panjang):
            w.writerow([t] + [round(hasil[n]["biaya"][t]) if t < len(hasil[n]["biaya"]) else ""
                              for n in METODE])
    # rencana optimal (Tabel 5)
    X = hasil["VAM"]["X"]
    with open(folder / "rencana_optimal.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["recipient", "supplier", "jumlah", "biaya_satuan", "subtotal"])
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                if X[i, j] > EPS:
                    w.writerow([baris[i], kolom[j], int(X[i, j]), int(C[i, j]),
                                int(X[i, j] * C[i, j])])
        w.writerow(["Total", "", int(X.sum()), "", int((X * C).sum())])


def gambar_konvergensi(hasil, opt_lp, folder=ROOT / "figures"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(exist_ok=True)
    gaya = {"NWC": ("o-", "#d62728"), "Row Minimum": ("s-", "#ff7f0e"),
            "Least Cost": ("^-", "#2ca02c"), "VAM": ("D", "#1f77b4")}
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    for nama in METODE:
        mk, wr = gaya[nama]
        y = hasil[nama]["biaya"]
        ax.plot(range(len(y)), y, mk, color=wr, label=nama, markersize=5, linewidth=1.6)
    ax.axhline(opt_lp, color="gray", linestyle="--", linewidth=1)
    ax.text(0.2, opt_lp - 2500, f"optimum = {opt_lp:,.0f}".replace(",", "."), color="gray", fontsize=8)
    ax.set_xlabel("Iterasi MODI")
    ax.set_ylabel("Biaya total (€)")
    ax.set_title("Konvergensi biaya total pada iterasi MODI")
    ax.set_xticks(range(0, max(len(hasil[n]["biaya"]) for n in METODE)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    jalur = folder / "konvergensi.png"
    fig.savefig(jalur)
    plt.close(fig)
    return jalur


def rp(x):
    return f"{x:,.0f}".replace(",", ".")


def main():
    C, a, b, baris, kolom = baca_data()
    m, n = C.shape
    print(f"Data: {m} recipient x {n} supplier | total permintaan {a.sum():.0f}, total pasokan {b.sum():.0f}")

    hasil, opt_lp = jalankan_utama(C, a, b, baris, kolom)
    print(f"\nOptimum linprog (HiGHS): {rp(opt_lp)}")

    print("\n== Tabel solusi awal dan MODI ==")
    print(f"{'Metode':<12}{'Biaya awal':>12}{'Dev (%)':>9}{'Sel+':>6}{'Iter':>6}{'ms':>8}{'Akhir':>10}")
    for nama in METODE:
        h = hasil[nama]
        dev = (h["biaya"][0] - opt_lp) / opt_lp * 100
        print(f"{nama:<12}{rp(h['biaya'][0]):>12}{dev:>9.2f}{h['n_positif']:>6}{h['iterasi']:>6}"
              f"{h['waktu_ms']:>8.3f}{rp(h['biaya'][-1]):>10}")

    print("\n== Biaya total per iterasi MODI ==")
    for nama in METODE:
        print(f"{nama:<12}", " -> ".join(rp(v) for v in hasil[nama]["biaya"]))

    u, v, d = hasil["VAM"]["info"]
    basis = set(hasil["VAM"]["basis"])
    nb = [d[i, j] for i in range(m) for j in range(n) if (i, j) not in basis]
    print(f"\nBiaya peluang terkecil sel non-basis: {min(nb):.0f}"
          f" | sel basis positif: {int((hasil['VAM']['X'] > EPS).sum())} dari {m + n - 1}")
    print("u =", [int(x) for x in u])
    print("v =", [int(x) for x in v])

    print("\n== Harga bayangan: u_i+v_j vs linprog ==")
    rute = [(0, 5), (3, 4), (7, 1), (1, 0)]
    for i, j, uv, lp in harga_bayangan(C, a, b, u, v, rute):
        print(f"  {baris[i]}-{kolom[j]}: u+v = {uv:+.0f} | linprog = {lp:+.0f}")

    print("\n== Sensitivitas biaya rute S2-P1 (15 unit) ==")
    for dlt, nilai, x in sensitivitas_biaya(C, a, b, (1, 0), [0, 100, 200, 400]):
        print(f"  +{dlt:<4} biaya optimum {rp(nilai)} | alokasi S2-P1 = {x:.0f}")
    print(f"  Kenaikan maksimum rencana tetap optimal: +{batas_kenaikan(C, a, b, (1, 0))}")

    print("\n== Kasus tak seimbang (P6 diubah) ==")
    for nilai_baru in (47, 27):
        mode, a2, b3, res, opt = uji_tak_seimbang(C, a, b, 5, nilai_baru)
        print(f"  P6 = {nilai_baru} ({mode}): " +
              ", ".join(f"{k} {rp(vv)}" for k, vv in res.items()) + f" | linprog {rp(opt)}")
        if not all(abs(vv - opt) < 1e-6 for vv in res.values()):
            raise AssertionError("Hasil MODI berbeda dari linprog pada kasus tak seimbang")

    simpan_hasil(hasil, opt_lp, C, a, b, baris, kolom)
    print("\nFile hasil disimpan di results/ dan", gambar_konvergensi(hasil, opt_lp).relative_to(ROOT))


if __name__ == "__main__":
    sys.exit(main())
