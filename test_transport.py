"""Tes otomatis: hasil replikasi harus cocok dengan Tabel 4-7, 9, 14 artikel dan linprog.

Jalankan:  pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import transport as T  # noqa: E402

C, a, b, BARIS, KOLOM = T.baca_data()

TABEL_AWAL = {
    "NWC": [[18, 0, 0, 0, 0, 0], [6, 23, 0, 0, 0, 0], [0, 8, 7, 0, 0, 0], [0, 0, 12, 22, 0, 0],
            [0, 0, 0, 26, 0, 0], [0, 0, 0, 1, 20, 0], [0, 0, 0, 0, 20, 16], [0, 0, 0, 0, 0, 21]],
    "Row Minimum": [[0, 0, 0, 0, 0, 18], [0, 10, 19, 0, 0, 0], [0, 15, 0, 0, 0, 0], [0, 6, 0, 28, 0, 0],
                    [0, 0, 0, 0, 26, 0], [21, 0, 0, 0, 0, 0], [0, 0, 0, 21, 14, 1], [3, 0, 0, 0, 0, 18]],
    "Least Cost": [[0, 0, 0, 0, 0, 18], [3, 0, 4, 0, 3, 19], [0, 0, 15, 0, 0, 0], [0, 31, 0, 3, 0, 0],
                   [0, 0, 0, 0, 26, 0], [21, 0, 0, 0, 0, 0], [0, 0, 0, 36, 0, 0], [0, 0, 0, 10, 11, 0]],
    "VAM": [[0, 0, 0, 0, 0, 18], [15, 10, 4, 0, 0, 0], [0, 0, 15, 0, 0, 0], [0, 0, 0, 13, 21, 0],
            [0, 0, 0, 0, 19, 7], [9, 0, 0, 0, 0, 12], [0, 0, 0, 36, 0, 0], [0, 21, 0, 0, 0, 0]],
}
BIAYA_AWAL = {"NWC": 165109, "Row Minimum": 119478, "Least Cost": 114888, "VAM": 102152}
JALUR_BIAYA = {  # Tabel 14 artikel (NWC, Row Minimum) dan jalur replikasi (Least Cost)
    "NWC": [165109, 162866, 150356, 146232, 138616, 131311, 124333, 120769, 118600, 115072,
            112349, 108137, 102152],
    "Row Minimum": [119478, 118060, 116218, 113397, 106665, 102675, 102201, 102152],
    "Least Cost": [114888, 113931, 108991, 107213, 102201, 102152],
    "VAM": [102152],
}


def test_data_seimbang():
    assert C.shape == (8, 6)
    assert a.sum() == b.sum() == 200


@pytest.mark.parametrize("nama", T.METODE)
def test_solusi_awal_sama_dengan_artikel(nama):
    X = T.INISIAL[nama](C, a, b)
    assert np.array_equal(X, np.array(TABEL_AWAL[nama]))
    assert T.biaya_total(C, X) == BIAYA_AWAL[nama]
    assert (X > 0).sum() == 13          # m + n - 1


@pytest.mark.parametrize("nama", T.METODE)
def test_modi_mencapai_optimum_linprog(nama):
    opt, _ = T.linprog_transport(C, a, b)
    X0, X, basis, biaya, _ = T.selesaikan(nama, C, a, b)
    assert opt == pytest.approx(102152)
    assert biaya[-1] == pytest.approx(opt)
    assert biaya == JALUR_BIAYA[nama]
    assert all(biaya[t + 1] <= biaya[t] for t in range(len(biaya) - 1))
    T.cek_layak(X, a, b)


def test_optimum_tunggal_dan_nondegenerat():
    _, X, basis, _, (u, v, d) = T.selesaikan("VAM", C, a, b)
    bs = set(basis)
    non_basis = [d[i, j] for i in range(8) for j in range(6) if (i, j) not in bs]
    assert min(non_basis) == pytest.approx(7)
    assert (X > 0).sum() == 13


@pytest.mark.parametrize("p6,mode,optimum", [(47, "pasokan_lebih", 102152), (27, "pasokan_kurang", 90752)])
def test_kasus_tak_seimbang(p6, mode, optimum):
    mode_hasil, _, _, hasil, opt_lp = T.uji_tak_seimbang(C, a, b, 5, p6)
    assert mode_hasil == mode
    assert opt_lp == pytest.approx(optimum)
    assert all(v == pytest.approx(optimum) for v in hasil.values())


def test_harga_bayangan_sama_dengan_linprog():
    _, _, _, _, (u, v, d) = T.selesaikan("VAM", C, a, b)
    for _, _, uv, lp in T.harga_bayangan(C, a, b, u, v, [(0, 5), (3, 4), (7, 1), (1, 0)]):
        assert uv == pytest.approx(lp)
