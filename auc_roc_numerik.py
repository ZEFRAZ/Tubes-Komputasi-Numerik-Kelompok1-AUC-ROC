"""
Modul Implementasi Integrasi Numerik & Evaluasi Kurva AUC-ROC (From Scratch)
Topik 11: Evaluasi Metrik Klasifikasi Machine Learning (Area Under ROC Curve / AUC)

Kelompok 1 - Kelas 3A-D4 Teknik Informatika, Politeknik Negeri Bandung (2026):
  1. Cipta Haidar           (241524005)
  2. Johan Avicenna         (241524013)
  3. Muhammad Arrafi Reva   (241524017)
  4. Rangga Muhamad Fajar   (241524026)
  5. Rizki Nurmahamudi      (241524027)

Seluruh algoritma inti di bawah ini dibangun secara mandiri (from scratch) hanya
menggunakan logika pemrograman dasar Python dan struktur larik NumPy (tanpa fungsi
instan sklearn.metrics.roc_auc_score, scipy.integrate, maupun scipy.interpolate).
"""

from __future__ import annotations

import csv
from typing import Tuple

import numpy as np


# =============================================================================
# 1. UTILITAS PEMBACAAN DATA & METRIK KLASIFIKASI DASAR
# =============================================================================

def muat_csv_probabilitas(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Membaca berkas CSV luaran probabilitas prediksi model klasifikasi biner.

    Format kolom CSV yang diharapkan: sample_id, y_true, y_score.
    """
    y_true_list: list[int] = []
    y_score_list: list[float] = []

    with open(filepath, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            y_true_list.append(int(row["y_true"]))
            y_score_list.append(float(row["y_score"]))

    y_true = np.asarray(y_true_list, dtype=np.int64)
    y_score = np.asarray(y_score_list, dtype=np.float64)
    _validasi_input_klasifikasi(y_true, y_score)
    return y_true, y_score


def _validasi_input_klasifikasi(y_true: np.ndarray, y_score: np.ndarray) -> None:
    """Memvalidasi konsistensi dimensi dan keberadaan kedua kelas biner (0 dan 1)."""
    if y_true.ndim != 1 or y_score.ndim != 1:
        raise ValueError("y_true dan y_score harus berupa vektor 1 dimensi.")
    if len(y_true) != len(y_score) or len(y_true) == 0:
        raise ValueError("Panjang y_true dan y_score harus sama dan tidak kosong.")
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            "Dataset wajib memuat minimal satu sampel kelas positif (1) dan negatif (0)."
        )
    if n_pos + n_neg != len(y_true):
        raise ValueError("Label y_true hanya boleh bernilai biner 0 atau 1.")


def hitung_confusion_matrix(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> Tuple[int, int, int, int]:
    """
    Menghitung elemen confusion matrix (TP, FP, TN, FN) pada satu nilai threshold.
    Aturan keputusan: prediksi positif (y_hat = 1) jika y_score >= threshold.
    """
    y_pred = y_score >= threshold
    pos_actual = y_true == 1
    neg_actual = ~pos_actual

    tp = int(np.sum(y_pred & pos_actual))
    fp = int(np.sum(y_pred & neg_actual))
    tn = int(np.sum((~y_pred) & neg_actual))
    fn = int(np.sum((~y_pred) & pos_actual))
    return tp, fp, tn, fn


def hitung_metrik_klasifikasi(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Menghitung metrik klasifikasi dasar (Accuracy, TPR, FPR, Precision, F1)."""
    tp, fp, tn, fn = hitung_confusion_matrix(y_true, y_score, threshold)
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2.0 * precision * tpr / (precision + tpr)) if (precision + tpr) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": accuracy,
        "tpr": tpr,
        "fpr": fpr,
        "precision": precision,
        "f1_score": f1,
    }


# =============================================================================
# 2. KONSTRUKSI KURVA ROC (FROM SCRATCH)
# =============================================================================

def bangun_kurva_roc_naive(
    y_true: np.ndarray,
    y_score: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Membangun kurva ROC dengan skema iterasi langsung (naive nested-loop / O(K*N)).

    Jika `thresholds` tidak diberikan, seluruh nilai unik y_score (diurutkan menurun)
    digunakan bersama titik batas atas (+inf) untuk menjamin titik awal (0, 0).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    _validasi_input_klasifikasi(y_true, y_score)

    n_pos = float(np.sum(y_true == 1))
    n_neg = float(np.sum(y_true == 0))

    if thresholds is None:
        uniq = np.unique(y_score)[::-1]
        thresholds_arr = np.concatenate(([np.inf], uniq))
    else:
        thresholds_arr = np.asarray(thresholds, dtype=np.float64)

    fpr_list: list[float] = []
    tpr_list: list[float] = []

    # Iterasi langsung atas setiap nilai ambang batas (O(K * N))
    for tau in thresholds_arr:
        tp = 0
        fp = 0
        for idx in range(len(y_true)):
            if y_score[idx] >= tau:
                if y_true[idx] == 1:
                    tp += 1
                else:
                    fp += 1
        fpr_list.append(fp / n_neg)
        tpr_list.append(tp / n_pos)

    fpr = np.asarray(fpr_list, dtype=np.float64)
    tpr = np.asarray(tpr_list, dtype=np.float64)

    # Pastikan titik jangkar (0, 0) di awal dan (1, 1) di akhir terjamin
    if fpr[0] > 0.0 or tpr[0] > 0.0:
        fpr = np.concatenate(([0.0], fpr))
        tpr = np.concatenate(([0.0], tpr))
        thresholds_arr = np.concatenate(([np.inf], thresholds_arr))
    if fpr[-1] < 1.0 or tpr[-1] < 1.0:
        fpr = np.concatenate((fpr, [1.0]))
        tpr = np.concatenate((tpr, [1.0]))
        thresholds_arr = np.concatenate((thresholds_arr, [-np.inf]))

    return fpr, tpr, thresholds_arr


def bangun_kurva_roc_sorted(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Membangun kurva ROC eksak dengan algoritma pengurutan & kumulatif O(N log N)
    (Algoritma Fawcett, 2006) yang menangani tied scores secara tepat.

    Sampel dengan nilai probabilitas identik (tied scores) digabungkan pada indeks
    kemunculan terakhir kelompok skor tersebut, menghasilkan segmen diagonal yang
    ekivalen secara matematis dengan rata-rata seluruh permutasi urutan skor identik.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    _validasi_input_klasifikasi(y_true, y_score)

    # 1. Urutkan indeks berdasarkan y_score menurun (mergesort agar deterministik)
    urutan = np.argsort(-y_score, kind="mergesort")
    y_score_sorted = y_score[urutan]
    y_true_sorted = y_true[urutan]

    # 2. Cari indeks batas terakhir untuk setiap kelompok skor unik (handling tied scores)
    beda_skor = np.where(np.diff(y_score_sorted) != 0.0)[0]
    indeks_threshold = np.concatenate((beda_skor, [len(y_true_sorted) - 1]))

    # 3. Akumulasi kumulatif TP dan FP secara vektorisasi
    tps_kumulatif = np.cumsum(y_true_sorted, dtype=np.float64)[indeks_threshold]
    fps_kumulatif = (indeks_threshold + 1).astype(np.float64) - tps_kumulatif

    n_pos = tps_kumulatif[-1]
    n_neg = fps_kumulatif[-1]

    # 4. Normalisasi ke laju TPR dan FPR serta sisipkan titik asal (0, 0)
    fpr = np.concatenate(([0.0], fps_kumulatif / n_neg))
    tpr = np.concatenate(([0.0], tps_kumulatif / n_pos))
    thresholds = np.concatenate(([np.inf], y_score_sorted[indeks_threshold]))

    return fpr, tpr, thresholds


def bangun_kurva_roc_threshold_terbatas(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_thresholds: int,
    strategi: str = "uniform",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Membangun kurva ROC menggunakan jumlah titik threshold terbatas K (misal 10, 50, 500).

    Parameters
    ----------
    n_thresholds : int
        Jumlah titik ambang batas K yang dievaluasi.
    strategi : {'uniform', 'kuantil'}
        - 'uniform' : K titik threshold berjarak seragam pada [1.0, 0.0].
        - 'kuantil' : K titik threshold berdasarkan kuantil distribusi y_score.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    _validasi_input_klasifikasi(y_true, y_score)

    if n_thresholds < 2:
        raise ValueError("n_thresholds minimal bernilai 2.")

    if strategi == "uniform":
        taus = np.linspace(1.0, 0.0, n_thresholds, dtype=np.float64)
    elif strategi == "kuantil":
        kuantil = np.linspace(1.0, 0.0, n_thresholds, dtype=np.float64)
        taus = np.quantile(y_score, kuantil)
    else:
        raise ValueError("Strategi harus 'uniform' atau 'kuantil'.")

    n_pos = float(np.sum(y_true == 1))
    n_neg = float(np.sum(y_true == 0))

    # Evaluasi matriks perbandingan vektorisasi untuk seluruh K threshold
    pred_matrix = y_score[None, :] >= taus[:, None]
    pos_mask = (y_true == 1)[None, :]
    neg_mask = ~pos_mask

    tps = np.sum(pred_matrix & pos_mask, axis=1, dtype=np.float64)
    fps = np.sum(pred_matrix & neg_mask, axis=1, dtype=np.float64)

    fpr = fps / n_neg
    tpr = tps / n_pos

    # Sisipkan titik jangkar (0, 0) dan (1, 1) apabila belum tercakup
    if fpr[0] > 0.0 or tpr[0] > 0.0:
        fpr = np.concatenate(([0.0], fpr))
        tpr = np.concatenate(([0.0], tpr))
        taus = np.concatenate(([np.inf], taus))
    if fpr[-1] < 1.0 or tpr[-1] < 1.0:
        fpr = np.concatenate((fpr, [1.0]))
        tpr = np.concatenate((tpr, [1.0]))
        taus = np.concatenate((taus, [-np.inf]))

    return fpr, tpr, taus


# =============================================================================
# 3. INTEGRASI NUMERIK: KAIDAH TRAPESIUM & KAIDAH SIMPSON 1/3 (FROM SCRATCH)
# =============================================================================

def integrasi_trapesium_loop(x: np.ndarray, y: np.ndarray) -> float:
    """
    Kaidah Trapesium Interval Tak Seragam menggunakan perulangan Python eksplisit.

    Rumus:
        I = sum_{i=0}^{n-1} ((y_i + y_{i+1}) / 2) * (x_{i+1} - x_i)
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("x dan y harus memiliki panjang sama dan minimal 2 titik.")

    luas = 0.0
    for i in range(len(x) - 1):
        dx = x[i + 1] - x[i]
        tinggi_rata2 = 0.5 * (y[i] + y[i + 1])
        luas += tinggi_rata2 * dx
    return float(luas)


def integrasi_trapesium_tak_seragam(x: np.ndarray, y: np.ndarray) -> float:
    """
    Kaidah Trapesium Interval Tak Seragam (Non-Uniform Trapezoidal Rule) tervektorisasi.

    Rumus:
        AUC_Trap = sum_{i=0}^{n-1} ((y_i + y_{i+1}) / 2) * (x_{i+1} - x_i)
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("x dan y harus memiliki panjang sama dan minimal 2 titik.")
    if np.any(np.diff(x) < -1e-12):
        raise ValueError("Koordinat x (FPR) harus terurut menaik (monoton tak turun).")

    dx = x[1:] - x[:-1]
    tinggi_rata2 = 0.5 * (y[:-1] + y[1:])
    return float(np.sum(tinggi_rata2 * dx))


def integrasi_trapesium_seragam(y: np.ndarray, a: float = 0.0, b: float = 1.0) -> float:
    """
    Kaidah Trapesium Komposit pada interval seragam [a, b] dengan n pias:
        I = (h / 2) * [f(x_0) + 2 * sum_{i=1}^{n-1} f(x_i) + f(x_n)]
    """
    y = np.asarray(y, dtype=np.float64)
    n = len(y) - 1
    if n < 1:
        raise ValueError("Minimal dibutuhkan 2 titik (1 pias).")
    h = (b - a) / n
    return float((h / 2.0) * (y[0] + 2.0 * np.sum(y[1:-1]) + y[-1]))


def integrasi_simpson_13(x: np.ndarray, y: np.ndarray, tol_seragam: float = 1e-8) -> float:
    """
    Kaidah Simpson 1/3 Komposit (From Scratch) untuk data berjarak seragam.

    Syarat wajib matematis:
      1. Jumlah sub-interval n = len(x) - 1 harus GENAP dan >= 2.
      2. Jarak antar-simpul h = x_{i+1} - x_i harus seragam (konstan).

    Rumus:
        I = (h / 3) * [f(x_0) + 4*sum_{i ganjil} f(x_i) + 2*sum_{j genap} f(x_j) + f(x_n)]
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("Kaidah Simpson 1/3 membutuhkan minimal 3 titik (n >= 2).")

    n = len(x) - 1
    if n % 2 != 0:
        raise ValueError(
            f"Jumlah sub-interval n={n} bernilai ganjil; Kaidah Simpson 1/3 wajib n genap."
        )

    dx = np.diff(x)
    h = (x[-1] - x[0]) / n
    if np.max(np.abs(dx - h)) > tol_seragam:
        raise ValueError(
            "Kaidah Simpson 1/3 standar mensyaratkan lebar interval h yang seragam."
        )

    jumlah_ganjil = np.sum(y[1:n:2])
    jumlah_genap = np.sum(y[2:n - 1:2])
    return float((h / 3.0) * (y[0] + 4.0 * jumlah_ganjil + 2.0 * jumlah_genap + y[-1]))


# =============================================================================
# 4. PRA-PEMROSESAN & INTERPOLASI KISI SERAGAM (LINEAR & NATURAL CUBIC SPLINE)
# =============================================================================

def deduplikasi_titik_roc(
    fpr: np.ndarray,
    tpr: np.ndarray,
    mode: str = "max",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Menghapus duplikasi koordinat x (FPR) akibat segmen vertikal (Delta x_i = 0)
    agar himpunan titik membentuk fungsi matematis tunggal y = f(x) dengan x terurut
    menaik tegas (strictly increasing), sebagai syarat mutlak interpolasi spline.

    Parameters
    ----------
    mode : {'max', 'mean'}
        - 'max'  : Mempertahankan batas atas (upper envelope / max TPR pada FPR sama).
        - 'mean' : Mengambil rata-rata TPR pada FPR sama.
    """
    fpr = np.asarray(fpr, dtype=np.float64)
    tpr = np.asarray(tpr, dtype=np.float64)

    uniq_x = np.unique(fpr)
    agg_y = np.empty_like(uniq_x)

    for i, ux in enumerate(uniq_x):
        mask = fpr == ux
        if mode == "max":
            agg_y[i] = np.max(tpr[mask])
        elif mode == "mean":
            agg_y[i] = np.mean(tpr[mask])
        else:
            raise ValueError("Mode deduplikasi harus 'max' atau 'mean'.")

    return uniq_x, agg_y


def interpolasi_linear_1d(
    x_data: np.ndarray,
    y_data: np.ndarray,
    x_eval: np.ndarray,
) -> np.ndarray:
    """
    Interpolasi linear sepotong-sepotong 1D (from scratch) untuk memetakan kurva ROC
    dari kisi tak seragam ke kisi seragam x_eval.
    """
    x_data = np.asarray(x_data, dtype=np.float64)
    y_data = np.asarray(y_data, dtype=np.float64)
    x_eval = np.asarray(x_eval, dtype=np.float64)

    # Cari indeks interval [x_data[k], x_data[k+1]] untuk setiap titik x_eval
    idx = np.searchsorted(x_data, x_eval, side="right") - 1
    idx = np.clip(idx, 0, len(x_data) - 2)

    x0 = x_data[idx]
    x1 = x_data[idx + 1]
    y0 = y_data[idx]
    y1 = y_data[idx + 1]

    t = (x_eval - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


def _selesaikan_tridiagonal_thomas(
    sub: np.ndarray,
    diag: np.ndarray,
    sup: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """
    Menyelesaikan sistem persamaan linier tridiagonal A*u = rhs dalam waktu O(m)
    menggunakan Algoritma Thomas (TDMA) secara mandiri (from scratch).
    """
    m = len(diag)
    c_prime = np.zeros(m, dtype=np.float64)
    d_prime = np.zeros(m, dtype=np.float64)

    c_prime[0] = sup[0] / diag[0] if m > 1 else 0.0
    d_prime[0] = rhs[0] / diag[0]

    # Eliminasi maju (forward sweep)
    for i in range(1, m):
        denom = diag[i] - sub[i - 1] * c_prime[i - 1]
        if i < m - 1:
            c_prime[i] = sup[i] / denom
        d_prime[i] = (rhs[i] - sub[i - 1] * d_prime[i - 1]) / denom

    # Substitusi balik (back substitution)
    sol = np.zeros(m, dtype=np.float64)
    sol[-1] = d_prime[-1]
    for i in range(m - 2, -1, -1):
        sol[i] = d_prime[i] - c_prime[i] * sol[i + 1]

    return sol


def interpolasi_cubic_spline_natural(
    x_data: np.ndarray,
    y_data: np.ndarray,
    x_eval: np.ndarray,
    clamp: bool = False,
) -> np.ndarray:
    """
    Interpolasi Natural Cubic Spline (from scratch) dengan syarat batas S''(x_0)=S''(x_m)=0.

    Menyusun sistem persamaan linier tridiagonal untuk momen kelengkungan M_i = S''(x_i)
    dan menyelesaikannya menggunakan Algoritma Thomas. Cocok untuk mengevaluasi perilaku
    kontinuitas C^2 serta fenomena overshoot pada kurva ROC yang memiliki sudut tajam.
    """
    x_data = np.asarray(x_data, dtype=np.float64)
    y_data = np.asarray(y_data, dtype=np.float64)
    x_eval = np.asarray(x_eval, dtype=np.float64)

    n_pts = len(x_data)
    if n_pts < 2:
        raise ValueError("Minimal diperlukan 2 titik untuk interpolasi.")
    if n_pts == 2:
        return interpolasi_linear_1d(x_data, y_data, x_eval)

    h = np.diff(x_data)
    if np.any(h <= 0.0):
        raise ValueError("x_data harus terurut menaik tegas (tanpa duplikasi).")

    # Sistem tridiagonal untuk titik interior i = 1, ..., n_pts - 2
    m = n_pts - 2
    sub = h[1:-1].copy()                      # panjang m - 1
    diag = 2.0 * (h[:-1] + h[1:])             # panjang m
    sup = h[1:-1].copy()                      # panjang m - 1
    rhs = 6.0 * ((y_data[2:] - y_data[1:-1]) / h[1:] - (y_data[1:-1] - y_data[:-2]) / h[:-1])

    M = np.zeros(n_pts, dtype=np.float64)
    if m == 1:
        M[1] = rhs[0] / diag[0]
    else:
        M[1:-1] = _selesaikan_tridiagonal_thomas(sub, diag, sup, rhs)

    # Evaluasi polinomial kubik sepotong-sepotong pada titik x_eval
    idx = np.searchsorted(x_data, x_eval, side="right") - 1
    idx = np.clip(idx, 0, n_pts - 2)

    hi = h[idx]
    dx_kanan = x_data[idx + 1] - x_eval
    dx_kiri = x_eval - x_data[idx]

    y_eval = (
        (M[idx] * (dx_kanan ** 3) + M[idx + 1] * (dx_kiri ** 3)) / (6.0 * hi)
        + (y_data[idx] / hi - (M[idx] * hi) / 6.0) * dx_kanan
        + (y_data[idx + 1] / hi - (M[idx + 1] * hi) / 6.0) * dx_kiri
    )

    if clamp:
        y_eval = np.clip(y_eval, 0.0, 1.0)
    return y_eval


def hitung_auc_simpson_via_resampling(
    fpr: np.ndarray,
    tpr: np.ndarray,
    n_subinterval: int = 200,
    metode_interp: str = "cubic_spline",
    mode_dedup: str = "max",
    clamp: bool = False,
) -> dict[str, object]:
    """
    Menghitung AUC dengan Kaidah Simpson 1/3 melalui tahapan:
      1. Deduplikasi simpul FPR vertikal (Delta x_i = 0) agar menjadi fungsi tunggal.
      2. Resampling ke kisi seragam x_grid pada [0, 1] dengan n_subinterval genap.
      3. Integrasi numerik memakai Kaidah Simpson 1/3 komposit from scratch.
    """
    if n_subinterval % 2 != 0 or n_subinterval < 2:
        raise ValueError("n_subinterval untuk Kaidah Simpson 1/3 harus genap dan >= 2.")

    x_uniq, y_uniq = deduplikasi_titik_roc(fpr, tpr, mode=mode_dedup)
    x_grid = np.linspace(0.0, 1.0, n_subinterval + 1, dtype=np.float64)

    if metode_interp == "linear":
        y_grid = interpolasi_linear_1d(x_uniq, y_uniq, x_grid)
    elif metode_interp == "cubic_spline":
        y_grid = interpolasi_cubic_spline_natural(x_uniq, y_uniq, x_grid, clamp=clamp)
    else:
        raise ValueError("metode_interp harus 'linear' atau 'cubic_spline'.")

    auc_val = integrasi_simpson_13(x_grid, y_grid)
    overshoot_atas = float(max(0.0, np.max(y_grid) - 1.0))
    undershoot_bawah = float(max(0.0, 0.0 - np.min(y_grid)))

    return {
        "auc": auc_val,
        "x_grid": x_grid,
        "y_grid": y_grid,
        "n_unique_fpr": len(x_uniq),
        "overshoot_atas": overshoot_atas,
        "undershoot_bawah": undershoot_bawah,
        "max_y": float(np.max(y_grid)),
        "min_y": float(np.min(y_grid)),
    }


# =============================================================================
# 5. VERIFIKASI PROBABILISTIK WILCOXON-MANN-WHITNEY U (FROM SCRATCH)
# =============================================================================

def hitung_auc_mann_whitney(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Menghitung nilai AUC secara probabilistik melalui statistik Wilcoxon-Mann-Whitney U:
        AUC = (1 / (N_+ * N_-)) * sum_{i in +} sum_{j in -} [I(s_i > s_j) + 0.5*I(s_i == s_j)]

    Digunakan sebagai verifikasi teoritis independen bahwa integrasi geometris
    Kaidah Trapesium tak seragam identik dengan definisi probabilistik AUC.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    _validasi_input_klasifikasi(y_true, y_score)

    pos_scores = y_score[y_true == 1]
    neg_scores = y_score[y_true == 0]

    # Perbandingan berpasangan tervektorisasi (efisien untuk N <= 5000)
    lebih_besar = np.sum(pos_scores[:, None] > neg_scores[None, :], dtype=np.float64)
    sama_persis = np.sum(pos_scores[:, None] == neg_scores[None, :], dtype=np.float64)

    return float((lebih_besar + 0.5 * sama_persis) / (len(pos_scores) * len(neg_scores)))
