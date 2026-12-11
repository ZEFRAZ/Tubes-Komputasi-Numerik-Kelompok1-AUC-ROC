"""
Skrip Eksekusi Seluruh Eksperimen & Visualisasi Topik 11 (AUC-ROC)
Kelompok 1 - Kelas 3A-D4 Teknik Informatika, Politeknik Negeri Bandung (2026)

Menjalankan 6 skenario eksperimen terstruktur, menyimpan hasil numerik lengkap ke
results/experiment_results.json serta log teks, dan menghasilkan 8 grafik ilmiah
beresolusi 300 DPI di folder figures/.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
import numpy as np
import scipy
from scipy import integrate as sp_integrate
from scipy import interpolate as sp_interpolate
from scipy import stats as sp_stats

try:
    import sklearn
    from sklearn.metrics import roc_auc_score, roc_curve
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

from generate_datasets import buat_dataset_probabilitas
from auc_roc_numerik import (
    muat_csv_probabilitas,
    hitung_metrik_klasifikasi,
    bangun_kurva_roc_naive,
    bangun_kurva_roc_sorted,
    bangun_kurva_roc_threshold_terbatas,
    integrasi_trapesium_loop,
    integrasi_trapesium_tak_seragam,
    integrasi_trapesium_seragam,
    integrasi_simpson_13,
    deduplikasi_titik_roc,
    hitung_auc_simpson_via_resampling,
    hitung_auc_mann_whitney,
)

# Konfigurasi gaya visualisasi ilmiah (seragam & profesional)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

PALETTE = {
    "A": "#1B4F72",   # Biru tua akademis (Model A)
    "B": "#D35400",   # Oranye hangat (Model B)
    "C": "#7F8C8D",   # Abu-abu netral (Model C)
    "trap": "#1F618D",
    "simp_lin": "#1E8449",
    "simp_spl": "#B03A2E",
    "accent": "#6C3483",
}


# =============================================================================
# PEMBUATAN DIAGRAM ALIR (GAMBAR 3.1)
# =============================================================================

def buat_gambar_3_1_flowchart(output_path: str) -> None:
    """Membuat Gambar 3.1: Diagram Alir (Flowchart) Standar ISO 5807 / ANSI Metodologi Topik 11."""
    fig, ax = plt.subplots(figsize=(10.4, 12.1))
    ax.set_xlim(-0.1, 10.1)
    ax.set_ylim(-0.55, 12.35)
    ax.axis("off")

    # Warna bersih standar diagram alir akademis
    C_TERM_FC, C_TERM_EC = "#1B4F72", "#1B4F72"
    C_IO_FC, C_IO_EC = "#EBF5FB", "#1F618D"
    C_PROC_FC, C_PROC_EC = "#FFFFFF", "#2C3E50"
    C_DEC_FC, C_DEC_EC = "#FEF9E7", "#B7950B"
    C_LINE = "#2C3E50"

    def terminator(x, y, w, h, text, fs=9.8):
        """Simbol Terminator ISO 5807: kapsul/oval (ujung setengah lingkaran penuh)."""
        p = FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={h / 2.0}",
            facecolor=C_TERM_FC, edgecolor=C_TERM_EC, linewidth=1.6
        )
        ax.add_patch(p)
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="white")

    def io_box(x, y, w, h, text, skew=0.34, fs=8.7):
        """Simbol Input/Output ISO 5807: Jajar Genjang (Parallelogram)."""
        pts = [
            (x - w / 2 + skew, y + h / 2),
            (x + w / 2 + skew, y + h / 2),
            (x + w / 2 - skew, y - h / 2),
            (x - w / 2 - skew, y - h / 2),
        ]
        p = Polygon(pts, closed=True, facecolor=C_IO_FC, edgecolor=C_IO_EC, linewidth=1.6)
        ax.add_patch(p)
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, color="#17202A", linespacing=1.28)

    def process_box(x, y, w, h, text, fs=8.5, ec=C_PROC_EC, fc=C_PROC_FC):
        """Simbol Proses ISO 5807: Persegi Panjang siku tajam 90 derajat."""
        p = Rectangle((x - w / 2, y - h / 2), w, h, facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(p)
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, color="#17202A", linespacing=1.28)

    def decision_box(x, y, w, h, text, fs=8.7):
        """Simbol Keputusan ISO 5807: Belah Ketupat (Diamond)."""
        pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
        p = Polygon(pts, closed=True, facecolor=C_DEC_FC, edgecolor=C_DEC_EC, linewidth=1.6)
        ax.add_patch(p)
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="#17202A", linespacing=1.22)

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.52", color=C_LINE, lw=1.45, shrinkA=0, shrinkB=0)
        )

    # Judul di atas diagram
    ax.text(
        5.0, 12.02,
        "Diagram Alir (Flowchart) Komputasi Numerik Kurva ROC dan Integrasi AUC",
        ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1B4F72"
    )

    # 1. Terminator: MULAI
    terminator(5.0, 11.30, 2.8, 0.54, "MULAI")

    # 2. Input (Jajar Genjang): Dataset CSV
    io_box(
        5.0, 10.16, 7.2, 0.88,
        "Input: Dataset Probabilitas Prediksi (3 Berkas CSV)\n"
        "Model A (Sangat Baik), Model B (Sedang), Model C (Acak)\n"
        "N = 1.000 Sampel (25% Positif : 75% Negatif)"
    )

    # 3. Proses (Persegi Panjang siku tajam): Konstruksi Kurva ROC
    process_box(
        5.0, 8.80, 7.8, 1.02,
        "Konstruksi Pasangan Koordinat Kurva ROC (FPR, TPR) From Scratch\n"
        "• Mode Eksak: Pengurutan Menurun + Akumulasi Kumulatif O(N log N) & Tied Scores\n"
        "• Mode Variasi Ambang Batas: K = {10, 50, 500} (Strategi Uniform & Kuantil)"
    )

    # 4. Keputusan (Belah Ketupat): Pemilihan Jalur Integrasi
    decision_box(5.0, 7.20, 4.1, 1.38, "Gunakan Integrasi\nKisi Seragam\n(Simpson 1/3)?")

    # 5A. Proses Kiri (Persegi Panjang): Trapesium Tak Seragam
    process_box(
        2.35, 5.56, 4.30, 1.38,
        "Jalur A: Kaidah Trapesium Interval Tak Seragam\n"
        "(Langsung pada Titik ROC Asli Δxᵢ Bervariasi)\n"
        "AUC_Trap = Σ [ (yᵢ + yᵢ₊₁) / 2 ] · (xᵢ₊₁ − xᵢ)\n"
        "Implementasi: Versi Loop Eksplisit & Vektorisasi NumPy",
        fs=8.3, ec="#1B4F72"
    )

    # 5B. Proses Kanan (Persegi Panjang): Pra-pemrosesan + Simpson 1/3
    process_box(
        7.65, 5.98, 4.30, 0.96,
        "Jalur B1: Deduplikasi FPR (Δxᵢ = 0) & Resampling\n"
        "• Interpolasi Linear 1D pada kisi seragam (n genap)\n"
        "• Natural Cubic Spline (Algoritma Thomas O(m))",
        fs=8.3, ec="#922B21"
    )
    process_box(
        7.65, 4.68, 4.30, 0.98,
        "Jalur B2: Kaidah Simpson 1/3 Komposit (h seragam)\n"
        "AUC_Simp = (h/3)[y₀ + 4Σy_ganjil + 2Σy_genap + yₙ]\n"
        "Deteksi Overshoot (TPR > 1) & Galat Aproksimasi",
        fs=8.3, ec="#922B21"
    )

    # 6. Proses (Persegi Panjang): Validasi & Benchmark
    process_box(
        5.0, 3.00, 7.8, 1.04,
        "Validasi Silang, Verifikasi Orde Galat & Benchmark Kinerja\n"
        "• Validasi ≥ 6 Digit Desimal vs sklearn.metrics.roc_auc_score, roc_curve & SciPy\n"
        "• Uji Orde Konvergensi O(h²) vs O(h⁴) pada f(x) = 1 − (1−x)⁵ & Uji Stabilitas"
    )

    # 7. Output (Jajar Genjang): Visualisasi & Laporan
    io_box(
        5.0, 1.66, 7.2, 0.88,
        "Output: Kurva ROC Berarsir AUC, Grafik Konvergensi Galat,\n"
        "Tabel Komparasi Model, Log Validasi & Laporan Tugas Besar"
    )

    # 8. Terminator: SELESAI
    terminator(5.0, 0.58, 2.8, 0.54, "SELESAI")

    # Flowlines / Panah penghubung ortogonal presisi
    arrow(5.0, 11.03, 5.0, 10.60)
    arrow(5.0, 9.72, 5.0, 9.31)
    arrow(5.0, 8.29, 5.0, 7.89)

    # Cabang kiri dari Decision ke Jalur A (Tidak)
    ax.plot([2.95, 2.35], [7.20, 7.20], color=C_LINE, lw=1.45)
    arrow(2.35, 7.20, 2.35, 6.25)
    ax.text(
        1.68, 7.56, "Tidak\n(Interval Tak Seragam)",
        fontsize=8.3, fontweight="bold", color="#1B4F72", ha="center", va="center"
    )

    # Cabang kanan dari Decision ke Jalur B1 -> B2 (Ya)
    ax.plot([7.05, 7.65], [7.20, 7.20], color=C_LINE, lw=1.45)
    arrow(7.65, 7.20, 7.65, 6.46)
    ax.text(
        8.32, 7.56, "Ya\n(Kisi Seragam, n genap)",
        fontsize=8.3, fontweight="bold", color="#922B21", ha="center", va="center"
    )
    arrow(7.65, 5.50, 7.65, 5.17)

    # Penggabungan kembali ke Proses Validasi
    ax.plot([2.35, 2.35], [4.87, 3.84], color=C_LINE, lw=1.45)
    ax.plot([7.65, 7.65], [4.19, 3.84], color=C_LINE, lw=1.45)
    ax.plot([2.35, 7.65], [3.84, 3.84], color=C_LINE, lw=1.45)
    arrow(5.0, 3.84, 5.0, 3.52)

    arrow(5.0, 2.48, 5.0, 2.10)
    arrow(5.0, 1.22, 5.0, 0.85)

    # Legenda simbol standar ISO 5807 di bagian bawah
    ly = -0.18
    ax.plot([0.2, 9.8], [0.12, 0.12], color="#D5D8DC", lw=0.9, ls="--")
    # 1. Mini Terminator
    ax.add_patch(FancyBboxPatch((0.55, ly - 0.11), 0.58, 0.22, boxstyle="round,pad=0.0,rounding_size=0.11",
                                facecolor=C_TERM_FC, edgecolor=C_TERM_EC, lw=1.1))
    ax.text(1.22, ly, "Terminator (Mulai/Selesai)", fontsize=7.8, va="center", ha="left", color="#2C3E50")
    # 2. Mini Input/Output
    ax.add_patch(Polygon([(3.38, ly + 0.11), (3.92, ly + 0.11), (3.80, ly - 0.11), (3.26, ly - 0.11)],
                         closed=True, facecolor=C_IO_FC, edgecolor=C_IO_EC, lw=1.1))
    ax.text(4.02, ly, "Input / Output (Data)", fontsize=7.8, va="center", ha="left", color="#2C3E50")
    # 3. Mini Proses
    ax.add_patch(Rectangle((5.72, ly - 0.11), 0.56, 0.22, facecolor=C_PROC_FC, edgecolor=C_PROC_EC, lw=1.1))
    ax.text(6.38, ly, "Proses", fontsize=7.8, va="center", ha="left", color="#2C3E50")
    # 4. Mini Keputusan
    ax.add_patch(Polygon([(7.52, ly + 0.14), (7.86, ly), (7.52, ly - 0.14), (7.18, ly)],
                         closed=True, facecolor=C_DEC_FC, edgecolor=C_DEC_EC, lw=1.1))
    ax.text(7.96, ly, "Keputusan (Decision)", fontsize=7.8, va="center", ha="left", color="#2C3E50")

    plt.tight_layout(pad=0.25)
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# GAMBAR 3.2: DISTRIBUSI PROBABILITAS PREDIKSI 3 MODEL
# =============================================================================

def buat_gambar_3_2_distribusi(datasets: dict, output_path: str) -> None:
    """Membuat Gambar 3.2: Distribusi Probabilitas Kelas Positif vs Negatif (Model A, B, C)."""
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), sharey=True)
    judul_map = {
        "A": "Model A: Performa Sangat Baik\n(Pemisahan Kelas Tajam)",
        "B": "Model B: Performa Sedang\n(Tumpang Tindih Moderat)",
        "C": "Model C: Klasifikasi Acak\n(Distribusi Identik)",
    }

    bins = np.linspace(0.0, 1.0, 26)
    for ax, kode in zip(axes, ["A", "B", "C"]):
        y_true = datasets[kode]["y_true"]
        y_score = datasets[kode]["y_score"]
        neg = y_score[y_true == 0]
        pos = y_score[y_true == 1]

        ax.hist(neg, bins=bins, density=True, alpha=0.55, color="#2E86C1", edgecolor="#1B4F72",
                linewidth=0.6, label=f"Negatif (y=0, n={len(neg)})")
        ax.hist(pos, bins=bins, density=True, alpha=0.55, color="#E74C3C", edgecolor="#922B21",
                linewidth=0.6, label=f"Positif (y=1, n={len(pos)})")
        ax.axvline(0.5, color="#2C3E50", linestyle="--", linewidth=1.2, label="Threshold τ = 0,5")

        ax.set_title(judul_map[kode], pad=8)
        ax.set_xlabel("Skor Probabilitas Prediksi (s)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 4.35)
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

        # Anotasi mean masing-masing kelas di ruang kosong kiri atas
        ax.text(
            0.03, 0.85,
            f"μ₀ = {np.mean(neg):.3f}\nμ₁ = {np.mean(pos):.3f}",
            transform=ax.transAxes, fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9F9", edgecolor="#BDC3C7")
        )

    axes[0].set_ylabel("Kerapatan Probabilitas (Density)")
    fig.suptitle(
        "Distribusi Skor Probabilitas Prediksi Kelas Negatif vs Positif pada Tiga Skenario Dataset Uji (N = 1.000)",
        fontsize=11.5, fontweight="bold", y=1.03
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# GAMBAR 4.1: KURVA ROC LENGKAP DENGAN BIDANG ARSIRAN AUC
# =============================================================================

def buat_gambar_4_1_roc_arsiran(res_sk1: dict, output_path: str) -> None:
    """Membuat Gambar 4.1: 3 Subplot Kurva ROC Berarsir AUC + 1 Panel Overlay Gabungan."""
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 9.2))
    ax_list = [axes[0, 0], axes[0, 1], axes[1, 0]]
    label_model = {
        "A": ("Model A — Performa Sangat Baik", PALETTE["A"]),
        "B": ("Model B — Performa Sedang", PALETTE["B"]),
        "C": ("Model C — Klasifikasi Acak", PALETTE["C"]),
    }

    for ax, kode in zip(ax_list, ["A", "B", "C"]):
        d = res_sk1[kode]
        fpr = d["fpr"]
        tpr = d["tpr"]
        auc_t = d["auc_trap"]
        auc_ref = d["auc_sklearn"] if HAS_SKLEARN else d["auc_scipy_mwu"]
        ref_label = "AUC sklearn  " if HAS_SKLEARN else "AUC SciPy MWU"
        nama, warna = label_model[kode]

        ax.plot(fpr, tpr, color=warna, linewidth=2.2, label=f"Kurva ROC ({kode})")
        ax.fill_between(fpr, tpr, 0.0, color=warna, alpha=0.22, label=f"Bidang AUC = {auc_t:.6f}")
        ax.plot([0, 1], [0, 1], color="#7F8C8D", linestyle="--", linewidth=1.2, label="Garis Acak (AUC = 0,5)")

        # Tandai titik operasi pada threshold 0.5
        ax.scatter(
            [d["metrik_05"]["fpr"]], [d["metrik_05"]["tpr"]],
            color="#C0392B", zorder=5, s=48, edgecolors="white", linewidth=0.9,
            label=f"Titik τ=0,5 (FPR={d['metrik_05']['fpr']:.2f}, TPR={d['metrik_05']['tpr']:.2f})"
        )

        ax.set_title(nama)
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("True Positive Rate (TPR / Recall)")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.03)
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=8.3)

        info_box = (
            f"AUC Trapesium : {auc_t:.6f}\n"
            f"{ref_label} : {auc_ref:.6f}\n"
            f"|ΔAUC|        : {abs(auc_t - auc_ref):.2e}"
        )
        ax.text(
            0.46, 0.34, info_box,
            fontsize=8.2, family="monospace",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#FDFEFE", edgecolor=warna, alpha=0.95)
        )

    # Panel ke-4: Overlay Perbandingan Ketiga Model
    ax_all = axes[1, 1]
    for kode in ["A", "B", "C"]:
        d = res_sk1[kode]
        nama, warna = label_model[kode]
        ax_all.plot(
            d["fpr"], d["tpr"], color=warna, linewidth=2.3,
            label=f"Model {kode} (AUC = {d['auc_trap']:.6f})"
        )
    ax_all.plot([0, 1], [0, 1], color="#2C3E50", linestyle=":", linewidth=1.4, label="Random Baseline (AUC = 0,500000)")
    ax_all.fill_between(
        res_sk1["A"]["fpr"], res_sk1["A"]["tpr"], 0.0,
        color=PALETTE["A"], alpha=0.08
    )
    ax_all.set_title("Perbandingan Gabungan Kurva ROC Ketiga Model")
    ax_all.set_xlabel("False Positive Rate (FPR)")
    ax_all.set_ylabel("True Positive Rate (TPR / Recall)")
    ax_all.set_xlim(-0.01, 1.01)
    ax_all.set_ylim(-0.01, 1.03)
    ax_all.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5)

    fig.suptitle(
        "Visualisasi Kurva ROC dan Bidang Arsiran Area Under Curve (AUC) Hasil Integrasi Trapesium From Scratch",
        fontsize=12, fontweight="bold", y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# GAMBAR 4.2: PENGARUH VARIASI JUMLAH THRESHOLD (10, 50, 500, ALL UNIQUE)
# =============================================================================

def buat_gambar_4_2_variasi_threshold(res_sk1: dict, res_sk2: dict, output_path: str) -> None:
    """Membuat Gambar 4.2: Kurva ROC untuk K=10, 50, 500 vs Eksak & Grafik Galat Absolut."""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.6))

    # Panel atas kiri: Model A (Uniform K=10, 50, 500 vs All Unique)
    gaya_k = {
        10: ("#C0392B", "--", "o", 4.5, 1.6),
        50: ("#D35400", "-.", "s", 2.5, 1.6),
        500: ("#1E8449", ":", None, 0, 2.0),
    }

    for ax, kode, judul in [
        (axes[0, 0], "A", "Model A (Sangat Baik) — Variasi Jumlah Threshold Uniform"),
        (axes[0, 1], "B", "Model B (Sedang) — Variasi Jumlah Threshold Uniform"),
    ]:
        ref = res_sk1[kode]
        ax.plot(ref["fpr"], ref["tpr"], color="#17202A", linewidth=2.2,
                label=f"All Unique (Eksak, AUC={ref['auc_trap']:.6f})", zorder=2)
        for k in [10, 50, 500]:
            item = res_sk2[kode]["uniform"][k]
            col, ls, mk, ms, lw = gaya_k[k]
            ax.plot(
                item["fpr"], item["tpr"], color=col, linestyle=ls,
                marker=mk, markersize=ms, linewidth=lw,
                label=f"K={k} (AUC={item['auc']:.6f}, |Δ|={item['err_abs']:.2e})",
                zorder=3
            )
        ax.set_title(judul)
        ax.set_xlabel("False Positive Rate (FPR)")
        ax.set_ylabel("True Positive Rate (TPR)")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.03)
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0)

    # Panel bawah kiri: Galat Absolut Uniform Threshold terhadap K (log-log)
    ks_sweep = res_sk2["ks_sweep"]
    ax_err_u = axes[1, 0]
    for kode, nama in [("A", "Model A (Sangat Baik)"), ("B", "Model B (Sedang)"), ("C", "Model C (Acak)")]:
        errs = [max(res_sk2[kode]["sweep_uniform"][k], 1e-16) for k in ks_sweep]
        ax_err_u.loglog(ks_sweep, errs, marker="o", linewidth=2.0, markersize=5.5,
                        color=PALETTE[kode], label=nama)
    ax_err_u.axvline(10, color="#7F8C8D", linestyle=":", linewidth=1.0)
    ax_err_u.axvline(50, color="#7F8C8D", linestyle=":", linewidth=1.0)
    ax_err_u.axvline(500, color="#7F8C8D", linestyle=":", linewidth=1.0)
    ax_err_u.set_title("Penurunan Galat Absolut AUC (Strategi Threshold Uniform)")
    ax_err_u.set_xlabel("Jumlah Titik Threshold (K) [Skala Log]")
    ax_err_u.set_ylabel("Galat Absolut |AUC(K) − AUC_eksak| [Skala Log]")
    ax_err_u.legend(loc="lower left", frameon=True, facecolor="white")

    # Panel bawah kanan: Bar Chart Perbandingan Galat Uniform vs Kuantil pada K=10, 50, 500 (Model A)
    ax_cmp = axes[1, 1]
    k_target = [10, 50, 500]
    x_pos = np.arange(len(k_target))
    w = 0.34
    err_u_a = [res_sk2["A"]["uniform"][k]["err_abs"] for k in k_target]
    err_q_a = [res_sk2["A"]["kuantil"][k]["err_abs"] for k in k_target]

    b1 = ax_cmp.bar(x_pos - w / 2, err_u_a, width=w, color="#C0392B", alpha=0.85, label="Threshold Uniform")
    b2 = ax_cmp.bar(x_pos + w / 2, err_q_a, width=w, color="#1F618D", alpha=0.85, label="Threshold Kuantil")
    ax_cmp.set_yscale("log")
    ax_cmp.set_xticks(x_pos)
    ax_cmp.set_xticklabels([f"K = {k}" for k in k_target])
    ax_cmp.set_title("Perbandingan Galat Strategi Threshold Uniform vs Kuantil (Model A)")
    ax_cmp.set_xlabel("Jumlah Titik Threshold (K)")
    ax_cmp.set_ylabel("Galat Absolut |ΔAUC| [Skala Log]")
    ax_cmp.legend(loc="upper right", frameon=True, facecolor="white")

    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax_cmp.text(
                bar.get_x() + bar.get_width() / 2.0, h * 1.22,
                f"{h:.2e}", ha="center", va="bottom", fontsize=7.6, rotation=0
            )
    ax_cmp.set_ylim(1e-6, max(err_u_a + err_q_a) * 5.5)

    fig.suptitle(
        "Analisis Sensitivitas Variasi Jumlah Titik Threshold (K = 10, 50, 500) terhadap Akurasi Estimasi AUC",
        fontsize=12, fontweight="bold", y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# GAMBAR 4.3: TRAPESIUM TAK SERAGAM VS SIMPSON 1/3 (CUBIC SPLINE & LINEAR)
# =============================================================================

def buat_gambar_4_3_trapesium_vs_simpson(res_sk1: dict, res_sk3: dict, output_path: str) -> None:
    """Membuat Gambar 4.3: Perbandingan Trapesium vs Simpson 1/3 + Zoom Overshoot Cubic Spline."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4))

    # Panel 1: Kurva Penuh Model A (ROC Asli vs Resampling Linear vs Cubic Spline, n=1000)
    ax1 = axes[0]
    dA = res_sk1["A"]
    sA_lin = res_sk3["A"]["linear"][1000]
    sA_spl = res_sk3["A"]["cubic_spline_raw"][1000]

    ax1.plot(dA["fpr"], dA["tpr"], color="#17202A", lw=2.0, label=f"Trapesium Asli ({dA['auc_trap']:.6f})")
    ax1.plot(sA_lin["x_grid"], sA_lin["y_grid"], color=PALETTE["simp_lin"], lw=1.6, ls="--",
             label=f"Linear + Simpson ({sA_lin['auc']:.6f})")
    ax1.plot(sA_spl["x_grid"], sA_spl["y_grid"], color=PALETTE["simp_spl"], lw=1.4, ls="-", alpha=0.88,
             label=f"Cubic Spline + Simpson ({sA_spl['auc']:.6f})")
    ax1.axhline(1.0, color="#7F8C8D", ls=":", lw=1.0)
    ax1.set_title("Kurva ROC Model A: Trapesium vs Resampling (n=1000)")
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (TPR)")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.05)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.6)

    # Panel 2: Zoom-in Area Overshoot Cubic Spline pada Model A (n=1000)
    ax2 = axes[1]
    y_spl = sA_spl["y_grid"]
    x_spl = sA_spl["x_grid"]
    idx_peak = int(np.argmax(y_spl))
    x_center = x_spl[idx_peak]
    x_lo = max(0.0, x_center - 0.06)
    x_hi = min(1.0, x_center + 0.06)

    ax2.plot(dA["fpr"], dA["tpr"], color="#17202A", lw=2.0, marker=".", markersize=4.5,
             label="Kurva ROC Empiris (Asli)")
    ax2.plot(sA_lin["x_grid"], sA_lin["y_grid"], color=PALETTE["simp_lin"], lw=1.6, ls="--",
             label="Interpolasi Linear (Monotonik)")
    ax2.plot(x_spl, y_spl, color=PALETTE["simp_spl"], lw=1.8,
             label="Natural Cubic Spline (Overshoot)")
    ax2.axhline(1.0, color="#C0392B", ls="--", lw=1.1, label="Batas Fisik Maksimum (TPR = 1,0)")
    ax2.fill_between(x_spl, 1.0, np.maximum(y_spl, 1.0), color="#E74C3C", alpha=0.32)
    ax2.set_xlim(x_lo, x_hi)
    mask_z = (x_spl >= x_lo) & (x_spl <= x_hi)
    y_min_zoom = max(0.95, float(np.min(y_spl[mask_z])) - 0.002)
    ax2.set_ylim(y_min_zoom, max(1.0012, sA_spl["max_y"] + 0.0008))
    ax2.set_title("Zoom-in Fenomena Overshoot Cubic Spline (n=1000)")
    ax2.set_xlabel("False Positive Rate (FPR)")
    ax2.set_ylabel("True Positive Rate (TPR)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.4)
    if sA_spl["max_y"] > 1.0:
        ax2.annotate(
            f"Overshoot!\nTPR = {sA_spl['max_y']:.4f} (> 1.0)",
            xy=(x_spl[idx_peak], sA_spl["max_y"]),
            xytext=(max(x_lo + 0.008, x_spl[idx_peak] - 0.045), sA_spl["max_y"] - 0.0018),
            arrowprops=dict(arrowstyle="->", color="#922B21", lw=1.3),
            fontsize=7.9, fontweight="bold", color="#922B21",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FDEDEC", edgecolor="#922B21")
        )

    # Panel 3: Bar Chart Galat Absolut Metode Simpson (n_grid=1000) pada Model A, B, C
    ax3 = axes[2]
    models = ["Model A\n(Sangat Baik)", "Model B\n(Sedang)", "Model C\n(Acak)"]
    x_pos = np.arange(3)
    w = 0.26
    err_lin = [res_sk3[m]["linear"][1000]["err_abs"] for m in ["A", "B", "C"]]
    err_spl_raw = [res_sk3[m]["cubic_spline_raw"][1000]["err_abs"] for m in ["A", "B", "C"]]
    err_spl_clp = [res_sk3[m]["cubic_spline_clamped"][1000]["err_abs"] for m in ["A", "B", "C"]]

    ax3.bar(x_pos - w, err_lin, width=w, color=PALETTE["simp_lin"], label="Simpson (Linear)")
    ax3.bar(x_pos, err_spl_raw, width=w, color=PALETTE["simp_spl"], label="Simpson (Cubic Spline Raw)")
    ax3.bar(x_pos + w, err_spl_clp, width=w, color="#8E44AD", label="Simpson (Cubic Spline Clamp)")
    ax3.set_yscale("log")
    ax3.set_ylim(1e-5, 5e-3)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(models)
    ax3.set_title("Galat Absolut Simpson 1/3 (n = 1.000)\nterhadap Trapesium Eksak")
    ax3.set_ylabel("Galat Absolut |AUC_Simp − AUC_Trap| [Skala Log]")
    ax3.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.5)

    fig.suptitle(
        "Analisis Komparasi Kaidah Trapesium Tak Seragam versus Kaidah Simpson 1/3 Berbasis Resampling Kisi Seragam",
        fontsize=11.8, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# GAMBAR 4.4: VERIFIKASI EMPIRIS ORDE KONVERGENSI O(h^2) VS O(h^4)
# =============================================================================

def buat_gambar_4_4_orde_konvergensi(res_sk4: dict, res_sk3: dict, output_path: str) -> None:
    """Membuat Gambar 4.4: Orde Konvergensi Analitik O(h^2) vs O(h^4) & Kontras Kurva ROC Empiris."""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))

    # Panel Kiri: Kurva ROC Analitik Mulus f(x) = 1 - (1 - x)^5 (AUC eksak = 5/6)
    ax1 = axes[0]
    hs = np.array(res_sk4["h_values"])
    e_trap = np.array(res_sk4["err_trap"])
    e_simp = np.array(res_sk4["err_simp"])

    ax1.loglog(hs, e_trap, "o-", color=PALETTE["trap"], lw=2.2, markersize=6,
               label=f"Kaidah Trapesium (Orde empiris p ≈ {res_sk4['slope_trap']:.2f})")
    ax1.loglog(hs, e_simp, "s-", color=PALETTE["simp_spl"], lw=2.2, markersize=6,
               label=f"Kaidah Simpson 1/3 (Orde empiris p ≈ {res_sk4['slope_simp']:.2f})")

    # Garis referensi teoretis O(h^2) dan O(h^4)
    ref_h2 = (e_trap[0] / (hs[0] ** 2)) * (hs ** 2) * 1.8
    ref_h4 = (e_simp[0] / (hs[0] ** 4)) * (hs ** 4) * 2.5
    ax1.loglog(hs, ref_h2, "--", color="#5DADE2", lw=1.2, alpha=0.85, label="Garis Acuan Teoretis O(h²)")
    ax1.loglog(hs, ref_h4, ":", color="#E67E22", lw=1.3, alpha=0.9, label="Garis Acuan Teoretis O(h⁴)")

    ax1.invert_xaxis()
    ax1.set_title("Kurva ROC Analitik Mulus $f(x) = 1 - (1-x)^5$\n(Syarat $f \\in C^4[0,1]$ Terpenuhi, $\\mathrm{AUC}_{\\mathrm{eksak}} = 5/6$)")
    ax1.set_xlabel("Lebar Pias h = 1/n (Mengecil ke Kanan) [Skala Log]")
    ax1.set_ylabel("Galat Absolut |I_num − I_eksak| [Skala Log]")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.1)

    # Panel Kanan: Kontras pada Kurva ROC Empiris Diskrit (Model A) saat n_grid diperbesar
    ax2 = axes[1]
    grids = res_sk3["grids_extended"]
    h_emp = [1.0 / g for g in grids]
    err_emp_lin = [res_sk3["A"]["linear_ext"][g] for g in grids]
    err_emp_spl = [res_sk3["A"]["spline_ext"][g] for g in grids]

    ax2.loglog(h_emp, err_emp_lin, "o-", color=PALETTE["simp_lin"], lw=2.1, markersize=6,
               label="Simpson 1/3 (Resampling Linear)")
    ax2.loglog(h_emp, err_emp_spl, "s-", color=PALETTE["simp_spl"], lw=2.1, markersize=6,
               label="Simpson 1/3 (Resampling Cubic Spline)")
    ax2.axhline(1.11e-16, color=PALETTE["trap"], ls="--", lw=1.6,
                label="Trapesium Tak Seragam Asli (Presisi Mesin ~10⁻¹⁶)")

    ax2.invert_xaxis()
    ax2.set_title("Kurva ROC Empiris Diskrit (Model A, N = 1.000)\n(Tidak Mulus / C⁰: Orde O(h⁴) Tidak Tercapai)")
    ax2.set_xlabel("Lebar Kisi Resampling h = 1/n_grid [Skala Log]")
    ax2.set_ylabel("Galat Absolut terhadap AUC Eksak [Skala Log]")
    ax2.set_ylim(1e-17, 1e-1)
    ax2.legend(loc="center left", frameon=True, facecolor="white", fontsize=8.0)

    fig.suptitle(
        "Verifikasi Orde Konvergensi Galat Integrasi Numerik: Kurva Analitik Mulus versus Kurva ROC Empiris Diskrit",
        fontsize=11.5, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# GAMBAR 4.5: KINERJA KOMPUTASI (WAKTU EKSEKUSI & SPEEDUP)
# =============================================================================

def buat_gambar_4_5_kinerja(res_sk6: dict, output_path: str) -> None:
    """Membuat Gambar 4.5: Skalabilitas Waktu Eksekusi (ms) dan Rasio Percepatan (Speedup)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))

    ns = res_sk6["sample_sizes"]
    t_naive = [res_sk6["timings"][n]["naive_ms"] for n in ns]
    t_vec = [res_sk6["timings"][n]["sorted_trap_ms"] for n in ns]
    t_simp_lin = [res_sk6["timings"][n]["simpson_lin_ms"] for n in ns]
    t_simp_spl = [res_sk6["timings"][n]["simpson_spl_ms"] for n in ns]
    speedups = [res_sk6["timings"][n]["speedup_sorted_vs_naive"] for n in ns]

    ax1 = axes[0]
    ax1.semilogy(ns, t_naive, "o-", color="#C0392B", lw=2.2, markersize=6,
                 label="ROC Naive O(K·N) + Trapesium Loop")
    ax1.semilogy(ns, t_simp_spl, "^-", color="#8E44AD", lw=2.0, markersize=6,
                 label="ROC Sorted + Cubic Spline + Simpson 1/3")
    ax1.semilogy(ns, t_simp_lin, "s-", color=PALETTE["simp_lin"], lw=2.0, markersize=6,
                 label="ROC Sorted + Linear + Simpson 1/3")
    ax1.semilogy(ns, t_vec, "D-", color=PALETTE["trap"], lw=2.3, markersize=6,
                 label="ROC Sorted O(N log N) + Trapesium Vektorisasi")

    ax1.set_title("Waktu Eksekusi Komputasi AUC-ROC vs Ukuran Sampel N")
    ax1.set_xlabel("Jumlah Sampel Uji (N)")
    ax1.set_ylabel("Waktu Eksekusi Rata-rata (ms) [Skala Log]")
    ax1.set_xticks(ns)
    ax1.set_ylim(min(t_vec) * 0.45, max(t_naive) * 18.0)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8)

    ax2 = axes[1]
    bars = ax2.bar([str(n) for n in ns], speedups, color=PALETTE["trap"], alpha=0.88, width=0.52)
    ax2.set_title("Rasio Percepatan (Speedup) Algoritma Sorted O(N log N)\nterhadap Implementasi Naive Nested-Loop O(K·N)")
    ax2.set_xlabel("Jumlah Sampel Uji (N)")
    ax2.set_ylabel("Faktor Percepatan (kali lebih cepat)")
    for b, sp in zip(bars, speedups):
        ax2.text(
            b.get_x() + b.get_width() / 2.0, b.get_height() * 1.03,
            f"{sp:.1f}×", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1B4F72"
        )
    ax2.set_ylim(0, max(speedups) * 1.18)

    fig.suptitle(
        "Evaluasi Efisiensi Algoritma dan Kinerja Waktu Komputasi pada Berbagai Ukuran Dataset",
        fontsize=11.6, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# GAMBAR B.1 (LAMPIRAN): DISTRIBUSI KETIDAKSERAGAMAN Δx_i & VALIDASI 3 ARAH
# =============================================================================

def buat_gambar_b_1_dx_distribusi(res_sk1: dict, output_path: str) -> None:
    """Membuat Gambar B.1: Histogram Ketidakseragaman Interval Δx_i pada Kurva ROC Aktual."""
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    for ax, kode, judul in [
        (axes[0], "A", "Model A (Sangat Baik)"),
        (axes[1], "B", "Model B (Sedang)"),
        (axes[2], "C", "Model C (Acak)"),
    ]:
        dx = np.diff(res_sk1[kode]["fpr"])
        n_zero = int(np.sum(dx == 0.0))
        dx_pos = dx[dx > 0.0]
        ax.hist(dx * 1000.0, bins=25, color=PALETTE[kode], alpha=0.80, edgecolor="white")
        ax.set_title(f"{judul}\n(Segmen Vertikal Δx=0: {n_zero}/{len(dx)})")
        ax.set_xlabel("Lebar Interval Δxᵢ = ΔFPRᵢ (× 10⁻³)")
        ax.set_ylabel("Frekuensi Segmen")
        ax.set_xlim(-0.2, 4.4)
        ax.text(
            0.47, 0.70,
            f"Min(Δx>0): {np.min(dx_pos):.4f}\n"
            f"Max(Δx)  : {np.max(dx):.4f}\n"
            f"Std(Δx)  : {np.std(dx):.4f}",
            transform=ax.transAxes, fontsize=8.0, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9F9", edgecolor="#BDC3C7")
        )

    fig.suptitle(
        "Bukti Empiris Ketidakseragaman Lebar Interval Δxᵢ (ΔFPR) pada Kurva ROC Aktual (N = 1.000)",
        fontsize=11.4, fontweight="bold", y=1.03
    )
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# =============================================================================
# EKSEKUSI UTAMA SELURUH EKSPERIMEN
# =============================================================================

def jalankan_semua_eksperimen() -> dict:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    fig_dir = os.path.join(base_dir, "figures")
    res_dir = os.path.join(base_dir, "results")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    print("=" * 78)
    print("EKSEKUSI EKSPERIMEN TUGAS BESAR KOMPUTASI NUMERIK — TOPIK 11 (AUC-ROC)")
    print("Kelompok 1 | Kelas 3A-D4 Teknik Informatika | Politeknik Negeri Bandung")
    print("=" * 78)
    print(f"Python       : {sys.version.split()[0]} ({platform.platform()})")
    print(f"NumPy        : {np.__version__}")
    print(f"Matplotlib   : {matplotlib.__version__}")
    print(f"SciPy        : {scipy.__version__}")
    print(f"scikit-learn : {sklearn.__version__ if HAS_SKLEARN else 'TIDAK TERSEDIA'}")
    print("-" * 78)

    # -------------------------------------------------------------------------
    # LANGKAH 0: BANGKITKAN & MUAT 3 DATASET CSV
    # -------------------------------------------------------------------------
    csv_paths = buat_dataset_probabilitas(n_total=1000, proporsi_positif=0.25, seed=2026, output_dir=data_dir)
    map_kode = {
        "A": ("Model A (Sangat Baik)", csv_paths["model_a_sangat_baik"]),
        "B": ("Model B (Sedang)", csv_paths["model_b_sedang"]),
        "C": ("Model C (Acak)", csv_paths["model_c_acak"]),
    }

    datasets = {}
    for kode, (label, path) in map_kode.items():
        yt, ys = muat_csv_probabilitas(path)
        datasets[kode] = {"label": label, "path": path, "y_true": yt, "y_score": ys}

    # Buat Gambar 3.1 (Flowchart) & Gambar 3.2 (Distribusi Dataset)
    buat_gambar_3_1_flowchart(os.path.join(fig_dir, "fig_3_1_flowchart.png"))
    buat_gambar_3_2_distribusi(datasets, os.path.join(fig_dir, "fig_3_2_distribusi_skor.png"))
    print("[OK] Dataset CSV dibangkitkan & Gambar 3.1, 3.2 selesai dibuat.")

    # -------------------------------------------------------------------------
    # SKENARIO 1: EVALUASI AUC-ROC 3 MODEL + VALIDASI 6 DIGIT DESIMAL + DUMMY
    # -------------------------------------------------------------------------
    print("\n--- SKENARIO 1: Evaluasi AUC-ROC 3 Model & Validasi Silang ---")
    res_sk1: dict = {}
    # Dummy majority classifier (selalu prediksi 0)
    y_true_ref = datasets["A"]["y_true"]
    dummy_scores = np.zeros_like(y_true_ref, dtype=np.float64)
    dummy_metrik = hitung_metrik_klasifikasi(y_true_ref, dummy_scores, threshold=0.5)
    dummy_fpr, dummy_tpr, _ = bangun_kurva_roc_sorted(y_true_ref, dummy_scores)
    dummy_auc = integrasi_trapesium_tak_seragam(dummy_fpr, dummy_tpr)
    print(f"  Dummy Majority (selalu y_hat=0) -> Accuracy={dummy_metrik['accuracy']*100:.2f}%, "
          f"Recall/TPR={dummy_metrik['tpr']*100:.2f}%, AUC={dummy_auc:.6f}")

    for kode in ["A", "B", "C"]:
        yt = datasets[kode]["y_true"]
        ys = datasets[kode]["y_score"]
        fpr, tpr, th = bangun_kurva_roc_sorted(yt, ys)
        auc_trap = integrasi_trapesium_tak_seragam(fpr, tpr)
        auc_loop = integrasi_trapesium_loop(fpr, tpr)
        auc_mwu = hitung_auc_mann_whitney(yt, ys)
        auc_scipy_trap = float(sp_integrate.trapezoid(tpr, fpr))
        # Validasi eksternal independen via scipy.stats.mannwhitneyu (ekuivalen eksak roc_auc_score)
        pos_s = ys[yt == 1]
        neg_s = ys[yt == 0]
        u_stat = sp_stats.mannwhitneyu(pos_s, neg_s, method="asymptotic").statistic
        auc_scipy_mwu = float(u_stat / (len(pos_s) * len(neg_s)))
        auc_sk = float(roc_auc_score(yt, ys)) if HAS_SKLEARN else None
        if HAS_SKLEARN:
            fpr_sk, tpr_sk, _ = roc_curve(yt, ys, drop_intermediate=False)
            max_diff_fpr_sk = float(np.max(np.abs(fpr - fpr_sk))) if len(fpr) == len(fpr_sk) else None
            max_diff_tpr_sk = float(np.max(np.abs(tpr - tpr_sk))) if len(tpr) == len(tpr_sk) else None
        else:
            max_diff_fpr_sk = None
            max_diff_tpr_sk = None
        metrik_05 = hitung_metrik_klasifikasi(yt, ys, threshold=0.5)

        dx = np.diff(fpr)
        n_unique_scores = int(len(np.unique(ys)))
        n_ties = int(len(ys) - n_unique_scores)
        n_vert_seg = int(np.sum(dx == 0.0))
        dx_pos = dx[dx > 0.0]

        res_sk1[kode] = {
            "label": datasets[kode]["label"],
            "n_samples": int(len(yt)),
            "n_pos": int(np.sum(yt == 1)),
            "n_neg": int(np.sum(yt == 0)),
            "n_unique_scores": n_unique_scores,
            "n_tied_samples": n_ties,
            "n_roc_points": int(len(fpr)),
            "n_segments": int(len(dx)),
            "n_vertical_segments_dx0": n_vert_seg,
            "dx_min_pos": float(np.min(dx_pos)),
            "dx_median": float(np.median(dx)),
            "dx_mean": float(np.mean(dx)),
            "dx_max": float(np.max(dx)),
            "dx_std": float(np.std(dx)),
            "auc_trap": auc_trap,
            "auc_trap_loop": auc_loop,
            "auc_mwu": auc_mwu,
            "auc_scipy_trap": auc_scipy_trap,
            "auc_scipy_mwu": auc_scipy_mwu,
            "auc_sklearn": auc_sk,
            "diff_trap_vs_scipy_trap": float(abs(auc_trap - auc_scipy_trap)),
            "diff_trap_vs_scipy_mwu": float(abs(auc_trap - auc_scipy_mwu)),
            "diff_trap_vs_sklearn": float(abs(auc_trap - auc_sk)) if auc_sk is not None else None,
            "max_diff_fpr_vs_sklearn": max_diff_fpr_sk,
            "max_diff_tpr_vs_sklearn": max_diff_tpr_sk,
            "diff_trap_vs_mwu": float(abs(auc_trap - auc_mwu)),
            "diff_loop_vs_vec": float(abs(auc_trap - auc_loop)),
            "metrik_05": metrik_05,
            "fpr": fpr,
            "tpr": tpr,
        }
        ref_val = auc_sk if auc_sk is not None else auc_scipy_mwu
        ref_tag = "sklearn" if auc_sk is not None else "SciPy-MWU"
        print(
            f"  Model {kode}: AUC_Trap={auc_trap:.10f} | {ref_tag}={ref_val:.10f} | "
            f"SciPy-Trap={auc_scipy_trap:.10f} | |Δ|={abs(auc_trap - ref_val):.2e} | "
            f"Acc(0.5)={metrik_05['accuracy']*100:.2f}% | Pts={len(fpr)}, Vert(Δx=0)={n_vert_seg}"
        )

    buat_gambar_4_1_roc_arsiran(res_sk1, os.path.join(fig_dir, "fig_4_1_roc_shaded_models.png"))
    buat_gambar_b_1_dx_distribusi(res_sk1, os.path.join(fig_dir, "fig_b_1_distribusi_dx.png"))

    # -------------------------------------------------------------------------
    # SKENARIO 2: VARIASI JUMLAH THRESHOLD K = 10, 50, 500 (UNIFORM & KUANTIL)
    # -------------------------------------------------------------------------
    print("\n--- SKENARIO 2: Variasi Jumlah Titik Threshold (10, 50, 500) ---")
    ks_main = [10, 50, 500]
    ks_sweep = [5, 10, 20, 50, 100, 200, 500, 1000]
    res_sk2: dict = {"ks_main": ks_main, "ks_sweep": ks_sweep}

    for kode in ["A", "B", "C"]:
        yt = datasets[kode]["y_true"]
        ys = datasets[kode]["y_score"]
        auc_ref = res_sk1[kode]["auc_trap"]
        res_sk2[kode] = {"uniform": {}, "kuantil": {}, "sweep_uniform": {}}

        for strat in ["uniform", "kuantil"]:
            for k in ks_main:
                fpr_k, tpr_k, _ = bangun_kurva_roc_threshold_terbatas(yt, ys, n_thresholds=k, strategi=strat)
                auc_k = integrasi_trapesium_tak_seragam(fpr_k, tpr_k)
                err_abs = abs(auc_k - auc_ref)
                err_rel = (err_abs / auc_ref) * 100.0
                res_sk2[kode][strat][k] = {
                    "auc": auc_k,
                    "err_abs": err_abs,
                    "err_rel_pct": err_rel,
                    "n_points": int(len(fpr_k)),
                    "fpr": fpr_k,
                    "tpr": tpr_k,
                }
                print(
                    f"  Model {kode} [{strat:7s} K={k:3d}]: AUC={auc_k:.6f} | "
                    f"Galat Abs={err_abs:.6f} ({err_rel:.4f}%)"
                )

        for k in ks_sweep:
            fpr_k, tpr_k, _ = bangun_kurva_roc_threshold_terbatas(yt, ys, n_thresholds=k, strategi="uniform")
            auc_k = integrasi_trapesium_tak_seragam(fpr_k, tpr_k)
            res_sk2[kode]["sweep_uniform"][k] = float(abs(auc_k - auc_ref))

    # Hitung agregat MAE, MSE, dan RMSE lintas 3 model untuk tiap K utama
    res_sk2["agregat"] = {"uniform": {}, "kuantil": {}}
    for strat in ["uniform", "kuantil"]:
        for k in ks_main:
            errs = np.array([res_sk2[c][strat][k]["err_abs"] for c in ["A", "B", "C"]], dtype=np.float64)
            res_sk2["agregat"][strat][k] = {
                "mae": float(np.mean(errs)),
                "mse": float(np.mean(errs ** 2)),
                "rmse": float(np.sqrt(np.mean(errs ** 2))),
            }
        print(
            f"  Agregat [{strat:7s}] RMSE: K=10 -> {res_sk2['agregat'][strat][10]['rmse']:.6f} | "
            f"K=50 -> {res_sk2['agregat'][strat][50]['rmse']:.6f} | "
            f"K=500 -> {res_sk2['agregat'][strat][500]['rmse']:.6f}"
        )

    buat_gambar_4_2_variasi_threshold(res_sk1, res_sk2, os.path.join(fig_dir, "fig_4_2_variasi_threshold.png"))

    # -------------------------------------------------------------------------
    # SKENARIO 3: TRAPESIUM TAK SERAGAM VS SIMPSON 1/3 (LINEAR & CUBIC SPLINE)
    # -------------------------------------------------------------------------
    print("\n--- SKENARIO 3: Komparasi Trapesium vs Simpson 1/3 (Linear & Cubic Spline) ---")
    grids_main = [50, 200, 1000]
    grids_ext = [10, 20, 50, 100, 200, 500, 1000, 2000]
    res_sk3: dict = {"grids_main": grids_main, "grids_extended": grids_ext}

    for kode in ["A", "B", "C"]:
        fpr = res_sk1[kode]["fpr"]
        tpr = res_sk1[kode]["tpr"]
        auc_ref = res_sk1[kode]["auc_trap"]
        res_sk3[kode] = {
            "linear": {},
            "cubic_spline_raw": {},
            "cubic_spline_clamped": {},
            "linear_ext": {},
            "spline_ext": {},
        }

        for g in grids_main:
            r_lin = hitung_auc_simpson_via_resampling(fpr, tpr, n_subinterval=g, metode_interp="linear")
            r_spl_raw = hitung_auc_simpson_via_resampling(fpr, tpr, n_subinterval=g, metode_interp="cubic_spline", clamp=False)
            r_spl_clp = hitung_auc_simpson_via_resampling(fpr, tpr, n_subinterval=g, metode_interp="cubic_spline", clamp=True)

            # Metrik galat kurva (MAE & RMSE) Spline terhadap poligon linear upper-envelope pada kisi sama
            y_ref_grid = r_lin["y_grid"]
            for key_name, r_obj in [
                ("linear", r_lin),
                ("cubic_spline_raw", r_spl_raw),
                ("cubic_spline_clamped", r_spl_clp),
            ]:
                err_abs = abs(r_obj["auc"] - auc_ref)
                err_rel = (err_abs / auc_ref) * 100.0
                diff_curve = r_obj["y_grid"] - y_ref_grid
                r_obj["err_abs"] = err_abs
                r_obj["err_rel_pct"] = err_rel
                r_obj["curve_mae_vs_lin"] = float(np.mean(np.abs(diff_curve)))
                r_obj["curve_rmse_vs_lin"] = float(np.sqrt(np.mean(diff_curve ** 2)))
                res_sk3[kode][key_name][g] = r_obj

            print(
                f"  Model {kode} [n={g:4d}]: Lin={r_lin['auc']:.6f} (|Δ|={r_lin['err_abs']:.2e}) | "
                f"SplRaw={r_spl_raw['auc']:.6f} (|Δ|={r_spl_raw['err_abs']:.2e}, RMSE_k={r_spl_raw['curve_rmse_vs_lin']:.2e}, maxY={r_spl_raw['max_y']:.4f}) | "
                f"SplClp={r_spl_clp['auc']:.6f} (|Δ|={r_spl_clp['err_abs']:.2e})"
            )

        # Analisis stabilitas numerik matriks tridiagonal Natural Cubic Spline (dominansi diagonal & kappa_2)
        xu_stab, _ = deduplikasi_titik_roc(fpr, tpr, mode="max")
        h_s = np.diff(xu_stab)
        m_s = len(xu_stab) - 2
        A_tri = np.diag(2.0 * (h_s[:-1] + h_s[1:]))
        A_tri += np.diag(h_s[1:-1], k=1) + np.diag(h_s[1:-1], k=-1)
        dom_margin = np.min(np.abs(np.diag(A_tri)) - (np.sum(np.abs(A_tri), axis=1) - np.abs(np.diag(A_tri))))
        cond_num = float(np.linalg.cond(A_tri))
        res_sk3[kode]["stability"] = {
            "matrix_dim": int(m_s),
            "strictly_diagonally_dominant": bool(dom_margin > 0.0),
            "min_diag_dominance_margin": float(dom_margin),
            "condition_number_l2": cond_num,
        }
        print(
            f"  Stabilitas Tridiagonal Model {kode}: dim={m_s}x{m_s}, "
            f"strict_diag_dom={dom_margin > 0.0}, kappa_2(A)={cond_num:.3f}"
        )

        for g in grids_ext:
            r_l = hitung_auc_simpson_via_resampling(fpr, tpr, n_subinterval=g, metode_interp="linear")
            r_s = hitung_auc_simpson_via_resampling(fpr, tpr, n_subinterval=g, metode_interp="cubic_spline", clamp=False)
            res_sk3[kode]["linear_ext"][g] = float(abs(r_l["auc"] - auc_ref))
            res_sk3[kode]["spline_ext"][g] = float(abs(r_s["auc"] - auc_ref))

    buat_gambar_4_3_trapesium_vs_simpson(res_sk1, res_sk3, os.path.join(fig_dir, "fig_4_3_trapesium_vs_simpson_spline.png"))

    # -------------------------------------------------------------------------
    # SKENARIO 4: VERIFIKASI ORDE KONVERGENSI O(h^2) VS O(h^4) PADA FUNGSI MULUS
    # -------------------------------------------------------------------------
    print("\n--- SKENARIO 4: Verifikasi Orde Konvergensi pada Kurva Analitik f(x)=1-(1-x)^5 ---")
    auc_analitik_eksak = 5.0 / 6.0  # integral_0^1 (1 - (1-x)^5) dx = 5/6
    n_list = [4, 8, 16, 32, 64, 128, 256]
    h_vals, err_trap_list, err_simp_list = [], [], []
    orde_trap_list, orde_simp_list = [None], [None]

    for idx, n in enumerate(n_list):
        x_u = np.linspace(0.0, 1.0, n + 1, dtype=np.float64)
        y_u = 1.0 - (1.0 - x_u) ** 5
        i_trap = integrasi_trapesium_seragam(y_u, 0.0, 1.0)
        i_simp = integrasi_simpson_13(x_u, y_u)
        et = abs(i_trap - auc_analitik_eksak)
        es = abs(i_simp - auc_analitik_eksak)
        h_vals.append(1.0 / n)
        err_trap_list.append(et)
        err_simp_list.append(es)
        if idx > 0:
            ot = float(np.log2(err_trap_list[idx - 1] / et)) if et > 0 else 0.0
            os_val = float(np.log2(err_simp_list[idx - 1] / es)) if es > 0 else 0.0
            orde_trap_list.append(ot)
            orde_simp_list.append(os_val)
            print(f"  n={n:3d} (h={1/n:.5f}): E_Trap={et:.3e} (p={ot:.3f}) | E_Simp={es:.3e} (p={os_val:.3f})")
        else:
            print(f"  n={n:3d} (h={1/n:.5f}): E_Trap={et:.3e} (p=  -  ) | E_Simp={es:.3e} (p=  -  )")

    # Kemiringan regresi log-log keseluruhan
    slope_trap = float(np.polyfit(np.log(h_vals), np.log(err_trap_list), 1)[0])
    slope_simp = float(np.polyfit(np.log(h_vals), np.log(err_simp_list), 1)[0])
    print(f"  Kemiringan Regresi Log-Log: Trapesium = {slope_trap:.4f} (~2.0), Simpson 1/3 = {slope_simp:.4f} (~4.0)")

    res_sk4 = {
        "auc_eksak": auc_analitik_eksak,
        "n_list": n_list,
        "h_values": h_vals,
        "err_trap": err_trap_list,
        "err_simp": err_simp_list,
        "orde_trap": orde_trap_list,
        "orde_simp": orde_simp_list,
        "slope_trap": slope_trap,
        "slope_simp": slope_simp,
    }
    buat_gambar_4_4_orde_konvergensi(res_sk4, res_sk3, os.path.join(fig_dir, "fig_4_4_orde_konvergensi_analitik.png"))

    # -------------------------------------------------------------------------
    # SKENARIO 5: VERIFIKASI KESETARAAN IMPLEMENTASI & UJI EDGE CASES
    # -------------------------------------------------------------------------
    print("\n--- SKENARIO 5: Verifikasi Kesetaraan & Uji Edge Cases ---")
    # Kesetaraan naive vs sorted pada Model A
    fpr_n, tpr_n, _ = bangun_kurva_roc_naive(datasets["A"]["y_true"], datasets["A"]["y_score"])
    auc_naive_a = integrasi_trapesium_loop(fpr_n, tpr_n)
    diff_naive_sorted = abs(auc_naive_a - res_sk1["A"]["auc_trap"])

    # Edge cases
    y_edge = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int64)
    # 1. Perfect classifier
    f_perf, t_perf, _ = bangun_kurva_roc_sorted(y_edge, np.array([0.95, 0.90, 0.85, 0.80, 0.20, 0.15, 0.10, 0.05]))
    auc_perf = integrasi_trapesium_tak_seragam(f_perf, t_perf)
    # 2. Inverse classifier
    f_inv, t_inv, _ = bangun_kurva_roc_sorted(y_edge, np.array([0.05, 0.10, 0.15, 0.20, 0.80, 0.85, 0.90, 0.95]))
    auc_inv = integrasi_trapesium_tak_seragam(f_inv, t_inv)
    # 3. All tied scores
    f_tie, t_tie, _ = bangun_kurva_roc_sorted(y_edge, np.full(8, 0.5))
    auc_tie = integrasi_trapesium_tak_seragam(f_tie, t_tie)
    # 4. Guard Simpson 1/3 pada interval tak seragam & n ganjil
    simpson_rejects_nonuniform = False
    try:
        integrasi_simpson_13(res_sk1["A"]["fpr"], res_sk1["A"]["tpr"])
    except ValueError:
        simpson_rejects_nonuniform = True

    simpson_rejects_odd = False
    try:
        integrasi_simpson_13(np.linspace(0, 1, 4), np.linspace(0, 1, 4))  # n=3 (ganjil)
    except ValueError:
        simpson_rejects_odd = True

    # Verifikasi Cubic Spline & Simpson 1/3 buatan sendiri vs SciPy reference
    x_u_a, y_u_a = deduplikasi_titik_roc(res_sk1["A"]["fpr"], res_sk1["A"]["tpr"], mode="max")
    x_g_200 = np.linspace(0.0, 1.0, 201, dtype=np.float64)
    y_spl_own = res_sk3["A"]["cubic_spline_raw"][200]["y_grid"]
    y_spl_scipy = sp_interpolate.CubicSpline(x_u_a, y_u_a, bc_type="natural")(x_g_200)
    max_diff_spline_vs_scipy = float(np.max(np.abs(y_spl_own - y_spl_scipy)))
    auc_simp_own = res_sk3["A"]["cubic_spline_raw"][200]["auc"]
    auc_simp_scipy = float(sp_integrate.simpson(y_spl_own, x=x_g_200))
    diff_simpson_vs_scipy = float(abs(auc_simp_own - auc_simp_scipy))

    res_sk5 = {
        "auc_naive_model_a": auc_naive_a,
        "auc_sorted_model_a": res_sk1["A"]["auc_trap"],
        "diff_naive_vs_sorted": float(diff_naive_sorted),
        "max_diff_spline_vs_scipy": max_diff_spline_vs_scipy,
        "diff_simpson_vs_scipy": diff_simpson_vs_scipy,
        "edge_perfect_auc": auc_perf,
        "edge_inverse_auc": auc_inv,
        "edge_all_ties_auc": auc_tie,
        "simpson_rejects_nonuniform": simpson_rejects_nonuniform,
        "simpson_rejects_odd_n": simpson_rejects_odd,
    }
    print(f"  Kesetaraan Naive vs Sorted (Model A) : |Δ| = {diff_naive_sorted:.2e}")
    print(f"  Verifikasi Cubic Spline vs SciPy     : maks |Δy| = {max_diff_spline_vs_scipy:.2e}")
    print(f"  Verifikasi Simpson 1/3 vs SciPy      : |ΔAUC| = {diff_simpson_vs_scipy:.2e}")
    print(f"  Edge Perfect={auc_perf:.6f}, Inverse={auc_inv:.6f}, All-Ties={auc_tie:.6f}")
    print(f"  Guard Simpson (tolak tak seragam={simpson_rejects_nonuniform}, tolak n ganjil={simpson_rejects_odd})")

    # -------------------------------------------------------------------------
    # SKENARIO 6: BENCHMARK KINERJA KOMPUTASI (WAKTU EKSEKUSI & SPEEDUP)
    # -------------------------------------------------------------------------
    print("\n--- SKENARIO 6: Benchmark Kinerja Komputasi (Waktu Eksekusi) ---")
    sample_sizes = [500, 1000, 2500, 5000]
    rng_b = np.random.default_rng(77)
    timings = {}

    for n_sz in sample_sizes:
        n_p = n_sz // 4
        n_n = n_sz - n_p
        yt_b = np.concatenate([np.ones(n_p, dtype=np.int64), np.zeros(n_n, dtype=np.int64)])
        ys_b = np.round(np.concatenate([
            1.0 / (1.0 + np.exp(-rng_b.normal(1.2, 1.0, n_p))),
            1.0 / (1.0 + np.exp(-rng_b.normal(-1.2, 1.0, n_n))),
        ]), 4)

        # Warm-up
        _f, _t, _ = bangun_kurva_roc_sorted(yt_b, ys_b)
        _ = integrasi_trapesium_tak_seragam(_f, _t)

        # 1. Naive O(K*N) + Loop (jumlah iterasi dibatasi untuk N besar agar cepat)
        n_rep_naive = 3 if n_sz <= 1000 else 1
        t0 = time.perf_counter()
        for _ in range(n_rep_naive):
            fn, tn, _ = bangun_kurva_roc_naive(yt_b, ys_b)
            _ = integrasi_trapesium_loop(fn, tn)
        t_naive_ms = ((time.perf_counter() - t0) / n_rep_naive) * 1000.0

        # 2. Sorted O(N log N) + Trapesium Vektorisasi
        n_rep = 30
        t0 = time.perf_counter()
        for _ in range(n_rep):
            fs, ts, _ = bangun_kurva_roc_sorted(yt_b, ys_b)
            _ = integrasi_trapesium_tak_seragam(fs, ts)
        t_sorted_ms = ((time.perf_counter() - t0) / n_rep) * 1000.0

        # 3. Sorted + Simpson 1/3 (Linear, n=200)
        t0 = time.perf_counter()
        for _ in range(n_rep):
            fs, ts, _ = bangun_kurva_roc_sorted(yt_b, ys_b)
            _ = hitung_auc_simpson_via_resampling(fs, ts, n_subinterval=200, metode_interp="linear")
        t_simp_lin_ms = ((time.perf_counter() - t0) / n_rep) * 1000.0

        # 4. Sorted + Simpson 1/3 (Cubic Spline, n=200)
        t0 = time.perf_counter()
        for _ in range(n_rep):
            fs, ts, _ = bangun_kurva_roc_sorted(yt_b, ys_b)
            _ = hitung_auc_simpson_via_resampling(fs, ts, n_subinterval=200, metode_interp="cubic_spline")
        t_simp_spl_ms = ((time.perf_counter() - t0) / n_rep) * 1000.0

        speedup = t_naive_ms / t_sorted_ms
        timings[n_sz] = {
            "naive_ms": t_naive_ms,
            "sorted_trap_ms": t_sorted_ms,
            "simpson_lin_ms": t_simp_lin_ms,
            "simpson_spl_ms": t_simp_spl_ms,
            "speedup_sorted_vs_naive": speedup,
            "ratio_spl_vs_trap": t_simp_spl_ms / t_sorted_ms,
        }
        print(
            f"  N={n_sz:5d}: Naive={t_naive_ms:8.2f} ms | Sorted+Trap={t_sorted_ms:6.3f} ms "
            f"({speedup:6.1f}x) | Simp-Lin={t_simp_lin_ms:6.3f} ms | Simp-Spline={t_simp_spl_ms:6.3f} ms"
        )

    res_sk6 = {"sample_sizes": sample_sizes, "timings": timings}
    buat_gambar_4_5_kinerja(res_sk6, os.path.join(fig_dir, "fig_4_5_kinerja_komputasi.png"))

    # -------------------------------------------------------------------------
    # SIMPAN RINGKASAN HASIL EKSPERIMEN KE JSON (BERSIH TANPA ARRAY BESAR)
    # -------------------------------------------------------------------------
    def _strip_arrays(obj):
        if isinstance(obj, np.ndarray):
            return None
        if isinstance(obj, dict):
            return {
                str(k): _strip_arrays(v)
                for k, v in obj.items()
                if not isinstance(v, np.ndarray)
            }
        if isinstance(obj, list):
            return [_strip_arrays(v) for v in obj]
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return obj

    ringkasan = {
        "env": {
            "python": sys.version.split()[0],
            "os": platform.platform(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__ if HAS_SKLEARN else None,
        },
        "dummy_majority": {
            "accuracy": dummy_metrik["accuracy"],
            "tpr": dummy_metrik["tpr"],
            "fpr": dummy_metrik["fpr"],
            "auc": dummy_auc,
        },
        "skenario_1": _strip_arrays(res_sk1),
        "skenario_2": _strip_arrays(res_sk2),
        "skenario_3": _strip_arrays(res_sk3),
        "skenario_4": _strip_arrays(res_sk4),
        "skenario_5": _strip_arrays(res_sk5),
        "skenario_6": _strip_arrays(res_sk6),
    }

    json_path = os.path.join(res_dir, "experiment_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(ringkasan, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print("[SELESAI] Seluruh eksperimen berhasil. Hasil disimpan di:")
    print("  results/experiment_results.json")
    print("=" * 78)
    return ringkasan


class _TeeStream:
    """Mengalirkan output print ke terminal sekaligus buffer UTF-8 untuk execution_log.txt."""

    def __init__(self, primary, buffer):
        self._primary = primary
        self._buffer = buffer

    def write(self, data: str) -> int:
        self._primary.write(data)
        self._buffer.write(data)
        return len(data)

    def flush(self) -> None:
        self._primary.flush()
        self._buffer.flush()


if __name__ == "__main__":
    import io
    _log_buf = io.StringIO()
    _orig_stdout = sys.stdout
    sys.stdout = _TeeStream(_orig_stdout, _log_buf)
    try:
        jalankan_semua_eksperimen()
    finally:
        sys.stdout = _orig_stdout
        _base = os.path.dirname(os.path.abspath(__file__))
        _log_path = os.path.join(_base, "results", "execution_log.txt")
        os.makedirs(os.path.dirname(_log_path), exist_ok=True)
        with open(_log_path, "w", encoding="utf-8", newline="\n") as _lf:
            _lf.write(_log_buf.getvalue())
