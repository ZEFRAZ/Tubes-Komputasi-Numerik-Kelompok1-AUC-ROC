# Tugas Besar Komputasi Numerik — Topik 11 (AUC-ROC)

**Implementasi dan Analisis Komparasi Integrasi Numerik Kaidah Trapesium serta Kaidah Simpson 1/3 untuk Komputasi Metrik Evaluasi *Area Under Curve* (AUC-ROC) pada Model Klasifikasi Biner**

## Anggota Kelompok 1 — Kelas 3A-D4 Teknik Informatika
Program Studi D4 Teknik Informatika, Jurusan Teknik Komputer dan Informatika, Politeknik Negeri Bandung (2026):

| No | NIM | Nama Lengkap |
| :-: | :---: | :--- |
| 1 | `241524005` | Cipta Haidar |
| 2 | `241524013` | Johan Avicenna |
| 3 | `241524017` | Muhammad Arrafi Reva |
| 4 | `241524026` | Rangga Muhamad Fajar |
| 5 | `241524027` | Rizki Nurmahamudi |

---

## Ringkasan Proyek

Seluruh algoritma inti komputasi numerik pada repositori ini dibangun secara mandiri (***from scratch***) menggunakan Python dan larik dasar NumPy tanpa bergantung pada fungsi instan `sklearn.metrics.roc_auc_score`, `scipy.integrate`, maupun `scipy.interpolate`:

1. **Konstruksi Kurva ROC (*From Scratch*)**:
   - Skema *naive nested-loop* $O(K \cdot N)$ untuk pembanding edukatif.
   - Skema pengurutan menurun dan akumulasi kumulatif $O(N \log N)$ (Algoritma Fawcett, 2006) dengan penanganan akurat skor probabilitas identik (*tied scores*).
   - Skema evaluasi variasi jumlah *threshold* terbatas ($K \in \{10, 50, 500\}$, strategi *uniform* dan *kuantil*).
2. **Integrasi Numerik (*From Scratch*)**:
   - **Kaidah Trapesium Interval Tak Seragam** (*Non-Uniform Trapezoidal Rule*) versi *loop* eksplisit dan vektorisasi NumPy.
   - **Kaidah Simpson 1/3 Komposit** dengan validasi ketat jumlah pias $n$ genap dan keseragaman interval $h$.
   - **Pra-pemrosesan & Interpolasi Kisi Seragam**: deduplikasi segmen vertikal ($\Delta x_i = 0$), Interpolasi Linear 1D, dan **Natural Cubic Spline** berbasis solver tridiagonal **Algoritma Thomas ($O(m)$)**.
3. **Verifikasi Independen**:
   - Verifikasi probabilistik **Wilcoxon-Mann-Whitney U** (*from scratch*).
   - Validasi silang presisi numerik terhadap pustaka referensi resmi (`scipy.stats.mannwhitneyu`, `scipy.integrate.trapezoid`, `scipy.integrate.simpson`, `scipy.interpolate.CubicSpline`, serta deteksi otomatis `sklearn.metrics.roc_auc_score` apabila `scikit-learn` terpasang).

---

## Struktur Repositori

```text
.
├── auc_roc_numerik.py         # Modul inti algoritma numerik (from scratch)
├── generate_datasets.py       # Generator deterministik 3 dataset CSV (seed=2026)
├── run_experiments.py         # Skrip eksekusi 6 skenario eksperimen & 8 grafik 300 DPI
├── requirements.txt           # Daftar dependensi Python
├── data/
│   ├── model_a_sangat_baik.csv  # Dataset probabilitas Model A (AUC > 0,90)
│   ├── model_b_sedang.csv       # Dataset probabilitas Model B (AUC ≈ 0,72)
│   └── model_c_acak.csv         # Dataset probabilitas Model C (AUC ≈ 0,48)
├── figures/                   # 8 grafik ilmiah beresolusi 300 DPI
└── results/
    ├── experiment_results.json  # Rekapitulasi data numerik seluruh 6 skenario
    └── execution_log.txt        # Log eksekusi aktual terminal
```

---

## Cara Menjalankan Program (Live Demo)

```bash
# 1. Clone repositori
git clone https://github.com/ZEFRAZ/Tubes-Komputasi-Numerik-Kelompok1-AUC-ROC.git
cd Tubes-Komputasi-Numerik-Kelompok1-AUC-ROC

# 2. Pasang dependensi
pip install -r requirements.txt

# 3. Jalankan seluruh eksperimen, validasi, dan pembuatan grafik
python run_experiments.py
```

---

## Ringkasan Hasil Eksperimen Utama

| Model Klasifikasi | Accuracy ($\tau=0{,}5$) | AUC Trapesium (*From Scratch*) | AUC Referensi (SciPy MWU / Trapezoid) | Selisih Absolut $|\Delta\text{AUC}|$ |
| :--- | :---: | :---: | :---: | :---: |
| **Model A (Sangat Baik)** | 91,20% | `0.9656266667` | `0.9656266667` | $2{,}22 \times 10^{-16}$ |
| **Model B (Sedang)** | 67,20% | `0.7224400000` | `0.7224400000` | $0{,}00$ |
| **Model C (Klasifikasi Acak)** | 48,40% | `0.4836800000` | `0.4836800000` | $0{,}00$ |
| **Dummy Majority ($\hat{y}=0$)** | 75,00% | `0.5000000000` | `0.5000000000` | $0{,}00$ |

- **Orde Konvergensi Analitik** pada $f(x) = 1 - (1-x)^5$ ($\text{AUC}_{\text{eksak}} = 5/6$): Trapesium $p = 1{,}9977 \approx O(h^2)$, Simpson 1/3 $p = 4{,}0000 \approx O(h^4)$.
- **Kecepatan Komputasi ($N = 5.000$)**: Algoritma ROC *Sorted* $O(N \log N)$ + Trapesium Vektorisasi berjalan dalam **0,788 ms** (**6.540,4× lebih cepat** daripada *naive nested-loop* 5.155,58 ms, dan **50,2× lebih cepat** daripada pipeline Cubic Spline + Simpson 1/3).
