"""
Generator Dataset Uji Probabilitas Prediksi Klasifikasi Biner (Topik 11: AUC-ROC)
Kelompok 1 - Kelas 3A-D4 Teknik Informatika, Politeknik Negeri Bandung (2026)

Menghasilkan tiga berkas CSV luaran probabilitas prediksi model klasifikasi biner
pada skenario data tidak seimbang (imbalanced data: 25% kelas positif, 75% kelas negatif,
total N = 1000 sampel) dalam studi kasus deteksi transaksi penipuan (fraud detection):
  1. model_a_sangat_baik.csv : Model klasifikasi performa sangat baik (AUC > 0.90)
  2. model_b_sedang.csv      : Model klasifikasi performa sedang (AUC ~ 0.70 - 0.75)
  3. model_c_acak.csv        : Model klasifikasi acak / random guessing (AUC ~ 0.50)

Skor probabilitas dibulatkan ke 4 digit desimal untuk merepresentasikan luaran model
nyata yang memiliki nilai skor identik (tied scores) sebagai uji edge-case algoritma ROC.
"""

from __future__ import annotations

import csv
import os
import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Fungsi aktivasi logistik (sigmoid) untuk memetakan skor logit ke [0, 1]."""
    return 1.0 / (1.0 + np.exp(-z))


def buat_dataset_probabilitas(
    n_total: int = 1000,
    proporsi_positif: float = 0.25,
    seed: int = 2026,
    output_dir: str = "data",
) -> dict[str, str]:
    """
    Menghasilkan dan menyimpan 3 berkas CSV data uji probabilitas model klasifikasi.

    Parameters
    ----------
    n_total : int
        Jumlah total sampel uji per berkas CSV (default 1000).
    proporsi_positif : float
        Proporsi label kelas positif y=1 untuk mensimulasikan data tidak seimbang.
    seed : int
        Nilai seed generator bilangan acak agar eksperimen 100% reproducible.
    output_dir : str
        Direktori penyimpanan berkas CSV.

    Returns
    -------
    dict[str, str]
        Pemetaan nama model ke path absolut berkas CSV yang dihasilkan.
    """
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    n_pos = int(round(n_total * proporsi_positif))
    n_neg = n_total - n_pos

    # Susun label ground truth lalu acak urutan baris agar realistis
    y_true = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
    perm = rng.permutation(n_total)
    y_true = y_true[perm]

    pos_mask = y_true == 1
    neg_mask = y_true == 0

    # 1. Model A (Sangat Baik): pemisahan distribusi logit tinggi -> AUC ~ 0.94 - 0.96
    logit_a = np.empty(n_total, dtype=np.float64)
    logit_a[neg_mask] = rng.normal(loc=-1.35, scale=1.00, size=n_neg)
    logit_a[pos_mask] = rng.normal(loc=1.25, scale=1.05, size=n_pos)
    score_a = np.round(np.clip(_sigmoid(logit_a), 0.0001, 0.9999), 4)

    # 2. Model B (Sedang): distribusi cukup tumpang tindih -> AUC ~ 0.72 - 0.74
    logit_b = np.empty(n_total, dtype=np.float64)
    logit_b[neg_mask] = rng.normal(loc=-0.45, scale=1.10, size=n_neg)
    logit_b[pos_mask] = rng.normal(loc=0.50, scale=1.15, size=n_pos)
    score_b = np.round(np.clip(_sigmoid(logit_b), 0.0001, 0.9999), 4)

    # 3. Model C (Acak / Random Guessing): distribusi identik -> AUC ~ 0.50
    logit_c = rng.normal(loc=0.0, scale=1.00, size=n_total)
    score_c = np.round(np.clip(_sigmoid(logit_c), 0.0001, 0.9999), 4)

    konfigurasi = {
        "model_a_sangat_baik": score_a,
        "model_b_sedang": score_b,
        "model_c_acak": score_c,
    }

    paths: dict[str, str] = {}
    for nama, skor in konfigurasi.items():
        csv_path = os.path.abspath(os.path.join(output_dir, f"{nama}.csv"))
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["sample_id", "y_true", "y_score"])
            for idx in range(n_total):
                writer.writerow([f"TRX-{idx + 1:04d}", int(y_true[idx]), f"{skor[idx]:.4f}"])
        paths[nama] = csv_path

    return paths


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    hasil = buat_dataset_probabilitas(output_dir=data_dir)
    for k, p in hasil.items():
        print(f"Dataset dibuat [{k}]: {p}")
