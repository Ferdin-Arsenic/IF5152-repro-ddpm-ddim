# Reproduksi DDPM dan Trade-off Langkah Sampling–FID DDIM pada CIFAR-10

Ferdin Arsenarendra Purtadi (13523117)\
Program Studi Teknik Informatika, Sekolah Teknik Elektro dan Informatika, Institut Teknologi Bandung\
Proyek Individu IF5152 Deep Learning for Computer Vision, Track G1

***Abstrak*—Pada proyek ini direproduksi trade-off antara jumlah langkah sampling dan FID dari DDIM [2, Tabel 1], serta FID dan IS dari DDPM [1, Tabel 1], dengan bobot EMA resmi model DDPM CIFAR-10. Dari 15 sel tabel DDIM yang dijalankan, 10 sel memiliki selisih FID ≤ 0,22 dan 11 sel ≤ 0,7, sedangkan empat sel sisanya dibahas di Bagian III-A. DDPM 1000 langkah dengan 50k sampel menghasilkan FID 3,18 (paper 3,17) dan IS 9,49 (paper 9,46 ± 0,11). Replikasi pertama sempat meleset 1,3–2,6× dari paper, dan setelah ditelusuri ternyata checkpoint HuggingFace `google/ddpm-cifar10-32` berisi bobot non-EMA. Model yang dilatih dari nol selama 150k langkah (19% anggaran paper) mencapai FID 8,26 pada 10k sampel, sedangkan training penuh 800k langkah diproyeksikan membutuhkan kurang lebih 23–32 jam di A100.**

***Kata kunci*—model difusi, DDPM, DDIM, FID, EMA, reproduksibilitas.**

## I. Klaim Paper yang Ditargetkan

Pada bagian ini akan dirangkum klaim kedua paper yang direproduksi, beserta setup yang dipakai untuk mencapainya.

**DDPM.** Klaim utama yang ditargetkan adalah FID 3,17 dan IS 9,46 ± 0,11 untuk CIFAR-10 unconditional dengan objektif L_simple [1, Tabel 1]. Kedua angka tersebut dihitung dari 50.000 sampel terhadap set *train* [1, Lamp. B]. Setup training yang ditargetkan adalah sebagai berikut :

**TABEL I.** Setup training DDPM [1] yang ditargetkan

| Parameter | Nilai | Sumber |
|------|----------|--------|
| Langkah difusi T, jadwal β | 1000, linear 10⁻⁴ → 0,02 | [1, §4] |
| Arsitektur | U-Net 35,7 juta parameter, dropout 0,1 | [1, Lamp. B] |
| Optimizer, batch | Adam, lr 2·10⁻⁴, batch 128 | [1, Lamp. B] |
| Langkah training, EMA | 800k langkah, EMA decay 0,9999 | [1, Lamp. B] |
| Augmentasi | random horizontal flip | [1, Lamp. B] |
| Warmup, grad clip | 5000 langkah, norma 1,0 | **tidak ada di paper**, dari kode resmi [6] |
| Hardware | TPU v3-8, 21 langkah/detik (10,6 jam untuk 800k) | [1, Lamp. B] |

**DDIM.** Pada DDIM [2, Tabel 1], model DDPM yang sama ("pretrained checkpoints from the original DDPM implementation" [2, Lamp. D.1]) disample dengan S langkah. Terdapat tiga varian sampler, yakni η = 0 (DDIM deterministik), η = 1 (setara variansi posterior DDPM), dan σ̂ (DDPM dengan variansi besar σ̂²_τi = 1 − ᾱ_τi/ᾱ_τi−1) [2, §5]. Subsekuens τ untuk CIFAR-10 dipilih kuadratik, yakni τ_i = ⌊c·i²⌋ (*"We used quadratic for CIFAR10"* [2, Lamp. D.2]). Jumlah sampel FID tidak disebutkan di paper DDIM, sehingga dipakai 50k sampel seperti DDPM. Semua angka paper di laporan ini sudah dicocokkan dengan teks arXiv.

## II. Lingkungan dan Analisis Gap Implementasi

**Lingkungan.** Run utama dijalankan di Google Colab dengan GPU **NVIDIA A100-SXM4-40GB**. Smoke test dan sebagian sel non-EMA (Bagian IV-B) dijalankan di **L4 24 GB**, dan GPU yang dipakai tercatat per baris di `results/*.csv`. Versi perangkat lunak yang dipakai adalah Python 3.13.16, PyTorch 2.14.1+cu130 (CUDA 13.0, cuDNN 92801), diffusers 0.43.0 [4], torch-fidelity 0.4.0 [5], dan driver 580.82.07 (`results/env_colab*.json`). Seed yang dipakai adalah 0, dan noise awal x_T dibangkitkan dengan generator CPU yang diberi seed per chunk, sehingga semua sampler dan nilai S memakai noise awal yang sama. FID dan IS dihitung dengan torch-fidelity (Inception port TensorFlow, sama seperti FID resmi) terhadap 50k gambar *train* CIFAR-10.

**Gap implementasi.** Selama replikasi, ditemukan beberapa hal yang tidak tertulis jelas di paper maupun di checkpoint publik. Gap tersebut dirangkum pada Tabel II.

**TABEL II.** Gap implementasi yang ditemukan

| # | Gap | Dampak terukur | Penanganan |
|--|------------|---|-------|
| G-1 | `google/ddpm-cifar10-32` (HF) berisi bobot **non-EMA**. Sebanyak 328/328 tensor identik dengan checkpoint resmi `cifar10` dan 0 tensor identik dengan `ema_cifar10` (MD5 terverifikasi). Runner resmi DDIM [7] memuat `ema_cifar10`. | FID 1,3–2,6× lebih buruk (IV-B) | `src/ema_weights.py` membangun UNet diffusers dari `ema_cifar10`. |
| G-2 | Pola τ. Paper menulis τ_i = ⌊c·i²⌋ dengan τ terakhir "dekat dengan T", sedangkan kode resmi [7] `int(linspace(0, √(0,8T), S)²)` berakhir di **800** dan memiliki timestep duplikat (no-op, langkah unik 49 untuk S = 50 dan 96 untuk S = 100). | Tidak diukur terpisah | Rumus kode resmi dipakai. DDIM dijalankan lewat `src/ddim_manual.py` karena `DDIMScheduler` hanya mendukung lompatan seragam. |
| G-3 | Sampler DDPM resmi meng-clamp x̂₀ ke [−1, 1], sedangkan sampler DDIM tidak. | Tidak diukur terpisah | Mengikuti kode resmi. |
| G-4 | Dropout 0,1, warmup, dan grad clip tidak ada di `config.json` HF, dan dua yang terakhir juga tidak ada di paper. | Hanya training (III-B) | Diset di `src/train.py` sesuai kode resmi [6]. |
| G-5 | Skrip kuliah `05_denoising_diffusion_model.py` **bukan setup paper**, karena memakai class-conditional + CFG (p_uncond 0,15, w = 2,0), jadwal cosine, base channel 48 (paper 128), AdamW, dan EMA 0,999. | Tidak sebanding dengan Tabel 1 [1] | Hanya dipakai sebagai bahan belajar. |

**Verifikasi sampler.** Untuk memastikan sampler benar, dilakukan dua pengecekan. Pertama-tama, DDIM manual dibandingkan dengan `diffusers.DDIMScheduler` (S = 50, 16 gambar, GPU). Selisih maksimumnya 6,8·10⁻⁴ (η = 0) dan 4,5·10⁻⁴ (η = 1), masih sesuai dengan noise TF32/cuDNN, sedangkan di CPU selisihnya 0 dan 8,5·10⁻⁷ (`results/ddim_manual_check.json`). Selanjutnya, sampler DDPM σ̂ dari diffusers dibandingkan baris per baris dengan `ddpm_steps` resmi [7]. Mean posterior, variansi 1 − ᾱ_t/ᾱ_t′, clamp x̂₀, dan aturan tanpa noise di t = 0 ternyata identik.

## III. Hasil Replikasi

### A. Model Pretrained (EMA) vs Paper

Pada bagian ini akan dibandingkan FID model EMA resmi dengan Tabel 1 DDIM. Seluruh FID pada Tabel III dihitung dari 50k sampel, kecuali sel bertanda † (10k sampel). Data diambil dari `results/e1_fid_table_ema.csv`, dan log per sel tersimpan di `results/logs/`.

**TABEL III.** FID model EMA resmi vs DDIM [2, Tabel 1]

| Sampler | S = 10 | S = 20 | S = 50 | S = 100 | S = 1000 |
|---|---|---|---|---|---|
| DDIM η = 0, replikasi | **13,53** | **6,97** | **4,72** | **4,21** | 6,25 † |
| DDIM η = 0, paper | 13,36 | 6,84 | 4,67 | 4,16 | 4,04 |
| DDIM η = 1, replikasi | **41,12** | **18,15** | **8,15** | **5,82** | 6,66 † |
| DDIM η = 1, paper | 41,07 | 18,36 | 8,01 | 5,78 | 4,73 |
| DDPM σ̂, replikasi | 269,53 | 134,65 | **32,63** | 9,33 | **3,18** / 5,25 † |
| DDPM σ̂, paper | 367,43 | 133,37 | 32,72 | 9,99 | 3,17 |

IS DDPM σ̂ dengan S = 1000 dan 50k sampel adalah **9,49 ± 0,13** (paper 9,46 ± 0,11).

![FID vs langkah](results/plots/fig1_fid_vs_steps.png)\
*Gambar 1. FID terhadap jumlah langkah. Garis penuh adalah hasil replikasi, garis putus-putus adalah angka paper.*

Berdasarkan Tabel III dan Gambar 1, diketahui hal-hal sebagai berikut :

- **DDIM dengan S ≤ 100** : selisihnya −0,21 sampai +0,17, atau ≤ 2% dari nilai paper. Variansi antar-seed tidak diukur, sehingga selisih ini tidak diklaim sebagai "masih dalam noise".
- **DDIM dengan S = 1000 (†)** : selisihnya diperkirakan berasal dari bias jumlah sampel FID, bukan dari model (Bagian IV-C). Hal ini didukung oleh sel DDPM σ̂ S = 1000 yang memberi 5,25 pada 10k sampel dan 3,18 pada 50k sampel.
- **DDPM σ̂ dengan S = 10 (269,5 vs 367,4)** : penyebabnya belum terjelaskan. Perbedaan implementasi dan pola τ sudah disingkirkan (Bagian II). Dugaan yang tersisa dan belum diuji adalah angka paper berasal dari versi kode lain, atau variansi seed pada FID yang bernilai ratusan. Pada kedua kemungkinan tersebut, sampelnya tetap hampir tidak bermakna (IS 1,7).
- **DDPM σ̂ dengan S = 20 (+1,28, ≈1%) dan S = 100 (−0,66, ≈7%)** : penyebabnya juga belum diketahui. Jumlah langkah unik 96 pada S = 100 **tidak** menjelaskannya, karena kode resmi memiliki duplikat yang sama.

### B. Training dari Nol (Skala Diperkecil)

Selain memakai model pretrained, model juga dilatih dari nol untuk melihat seberapa jauh setup paper dapat diikuti dengan anggaran Colab. Arsitektur dan hyperparameter mengikuti Tabel I, dengan satu-satunya penyimpangan yakni **autocast bf16**. Training 150k langkah selesai dalam 4,30 jam di A100 (`results/logs/e5_train_log.csv`). FID snapshot EMA diukur dengan DDIM η = 0, S = 100, dan **10k sampel** (`results/e5_fid.csv`), dengan hasil sebagai berikut :

**TABEL IV.** FID dan IS selama training dari nol

| Langkah | 25k | 50k | 100k | 150k | Resmi (800k)* |
|---|---|---|---|---|---|
| FID | 157,3 | 35,9 | 10,0 | **8,26** | 4,21 |
| IS | 3,62 | 6,71 | 8,05 | 8,35 | 9,04 |

\* Model EMA resmi, 50k sampel.

Berdasarkan Tabel IV dan Gambar 2, diketahui bahwa loss mendatar di kurang lebih 0,03 sejak langkah ke-25k, padahal FID masih turun dari 157 ke 8. Hal ini menunjukkan bahwa **loss L_simple tidak bisa dipakai untuk menilai kualitas sampel**. Hal ini diperkirakan terjadi karena loss dirata-rata atas t yang seragam sehingga didominasi t besar yang mudah, sedangkan kualitas detail ditentukan oleh error di t kecil dan oleh EMA (yang butuh kurang lebih 10k langkah untuk mengejar bobot terbaru).

Perbandingan 8,26 dengan 4,21 juga **tidak setara**, karena jumlah sampelnya berbeda (10k vs 50k). Dengan bias n dari Bagian IV-C (kurang lebih 2 poin), model resmi pada 10k sampel **diperkirakan** memiliki FID sekitar 6,3. Oleh karena itu, sisa selisih kurang lebih 2 poin konsisten dengan anggaran training yang hanya 19%.

![Training](results/plots/fig4_training.png)\
*Gambar 2. Kiri: loss L_simple. Kanan: FID selama training.*

### C. Alasan Training Penuh Tidak Direplikasi

Untuk memperkirakan biaya training penuh, diukur kecepatan dan memori pada 300 langkah pertama di A100 dengan batch 128 (`results/logs/e5_bench_*.csv`). Hasilnya sebagai berikut :

**TABEL V.** Kecepatan dan memori training di A100

| Presisi | Langkah/detik | Puncak VRAM | Proyeksi 800k langkah |
|----|---|-----|------|
| fp32 (setup paper) | 7,05 | 7,56 GB | ±31,5 jam |
| bf16 autocast | 9,8 | 6,36 GB | ±22,7 jam (terukur: 150k = 4,30 jam) |

Berdasarkan Tabel V, diketahui bahwa **VRAM bukan penghambat**, karena puncak `max_memory_allocated` 7,6 GB masih muat di T4 16 GB. **Penghambatnya adalah waktu**, yakni 23–32 jam tanpa henti di A100, dibandingkan kurang lebih 10,6 jam di TPU v3-8 pada paper. Sesi Colab dibatasi maksimal 12 jam, sehingga training penuh membutuhkan minimal 2–3 sesi A100 dengan resume. T4 tidak memiliki bf16 yang cepat sehingga diperkirakan butuh jauh lebih banyak sesi, tetapi **kecepatan T4 tidak diukur**. Evaluasi juga mahal, karena satu sel FID 50k dengan S = 1000 membutuhkan **15.509 detik (4,3 jam) A100**. Oleh karena itu, diputuskan untuk melatih 150k langkah saja dan memakai checkpoint EMA resmi untuk mereproduksi tabel utama.

## IV. Studi Diagnostik dan Ablasi

### A. Ablasi Wajib FID dan Waktu Sampling DDPM vs DDIM

Pada bagian ini akan dibandingkan kualitas dan biaya waktu DDPM serta DDIM untuk setiap jumlah langkah S. Waktu diukur untuk 1000 gambar di A100 dengan batch 1000 (`results/e3_timing.csv`).

**TABEL VI.** Waktu sampling dan FID per jumlah langkah S

| S | Detik / 1000 gbr. (DDIM / DDPM) | Speed-up | FID DDIM η = 0 | FID DDPM σ̂ |
|---|---|---|---|---|
| 1000 | 307,0 / 309,8 | 1× | 4,04* | 3,18 |
| 100 | 30,7 / 29,7 | 10× | 4,21 | 9,33 |
| 50 | 15,3 / 15,2 | 20× | 4,72 | 32,63 |
| 20 | 6,1 / 6,2 | 50× | 6,97 | 134,65 |
| 10 | 3,1 / 3,1 | 100× | 13,53 | 269,53 |

\* Angka paper, karena angka replikasi hanya tersedia pada 10k sampel. Pada S = 50 dan 100, DDIM memanggil U-Net 50 dan 100 kali (termasuk duplikat no-op, sama seperti kode resmi), sedangkan DDPM 49 dan 96 kali. Hal ini menjadi sumber selisih waktu ≤ 3%.

![FID vs waktu](results/plots/fig2_fid_vs_time.png)\
*Gambar 3. Kualitas terhadap biaya waktu sampling.*

Berdasarkan Tabel VI dan Gambar 3, diperoleh dua insight sebagai berikut :

- **Biaya per langkah DDIM dan DDPM praktis identik**, yakni kurang lebih 0,31 detik per 1000 gambar per langkah, karena keduanya memanggil U-Net satu kali per langkah. Waktu sampling linear terhadap S. Oleh karena itu, **seluruh keunggulan DDIM ada di kualitas per langkah, bukan di kecepatan per langkah**.
- **DDIM 100 langkah hampir menyamai DDPM 1000 langkah.** Pada 100 langkah (10× lebih cepat), DDIM hanya kehilangan 1,0 poin FID dibandingkan DDPM 1000 langkah, sedangkan DDPM 100 langkah kehilangan 6,2 poin. Sebaliknya, pada S = 1000 justru DDPM σ̂ yang terbaik (3,18 vs 4,04).

**Mekanisme.** DDPM ancestral menyuntikkan noise baru di setiap langkah dengan variansi 1 − ᾱ_t/ᾱ_t′. Saat langkah dilompati, variansi ini membesar dan tidak sempat dihapus oleh langkah berikutnya. Sebaliknya, DDIM η = 0 hanya bergantung pada marginal q(x_t | x₀), yakni satu-satunya hal yang dilatih oleh L_simple, sehingga tidak menambah noise dan trajektorinya merupakan diskretisasi ODE yang mulus. Bukti langsungnya, dengan model dan τ yang sama, penambahan kembali noise (η = 1) menaikkan FID S = 10 dari 13,5 ke 41,1. Gambar 4 memakai x_T yang sama di semua sel. Menurut [2, §5.2], η = 0 mempertahankan konten tingkat tinggi untuk τ yang berbeda.

Berdasarkan Gambar 4, diketahui bahwa pada DDIM η = 0 konten sampel hampir tidak berubah terhadap S, yakni 4 dari 6 posisi menampilkan objek yang sama dari S = 10 sampai S = 1000, sedangkan langkah tambahan cenderung hanya mempertajam detail. Hal ini sesuai dengan klaim [2, §5.2]. Sebaliknya, pada DDIM η = 1 objeknya berganti antar-S. Hal ini diperkirakan terjadi karena noise yang disuntikkan di setiap langkah berbeda ketika jumlah langkahnya berbeda. Sampel DDPM σ̂ pada S = 10 dan 20 masih dipenuhi noise berwarna, sesuai dengan FID 269,53 dan 134,65, dan noise tersebut baru hilang pada S = 1000. Selain itu, pada S yang sama komposisi sampel DDPM σ̂ cenderung sama dengan DDIM η = 1 (paling jelas pada S = 50–1000). Hal ini diperkirakan terjadi karena kedua sampler memakai x_T dan urutan noise per langkah yang sama dan hanya berbeda pada besar variansinya, tetapi dugaan ini belum diuji.

![Sampel](results/plots/fig5_samples.png)\
*Gambar 4. Enam sampel pertama per sel (model EMA, x_T sama di setiap posisi).*

### B. Ablasi EMA (Temuan Akar Masalah)

Pada ablasi ini, arsitektur, sampler, τ, dan seed dibuat sama, sedangkan bobotnya berbeda, yakni non-EMA (`google/ddpm-cifar10-32`) dan EMA (`ema_cifar10`) dari training resmi yang sama. Hasilnya ditunjukkan pada Tabel VII.

**TABEL VII.** FID DDIM η = 0 (50k sampel) untuk bobot non-EMA dan EMA

| Bobot | S = 10 | S = 20 | S = 50 | S = 100 |
|---|---|---|---|---|
| Non-EMA | 22,80 | 13,12 | 9,69 | 8,91 |
| EMA | **13,53** | **6,97** | **4,72** | **4,21** |
| Paper [2] | 13,36 | 6,84 | 4,67 | 4,16 |

Untuk DDPM σ̂ S = 1000 (10k sampel), FID non-EMA adalah 14,43 dan FID EMA 5,25. Data diambil dari `results/e1_fid_table.csv` dan `results/e1_fid_table_ema.csv`, dan plotnya ada di `results/plots/fig3_ema_vs_raw.png`.

Berdasarkan Tabel VII, diketahui bahwa EMA **memotong FID 41–53%** pada S = 10–100. Efek ini lebih besar daripada beda DDIM 20 langkah dengan 100 langkah, padahal paper DDPM hanya menyebut EMA dalam satu kalimat. Hal ini diperkirakan terjadi karena EMA dengan decay 0,9999 merata-ratakan bobot atas kurang lebih 10k langkah terakhir, sehingga fluktuasi dari update terakhir teredam.

**Cara terdeteksi.** Pada tabel pertama, semua sel S = 20–100 meleset searah, yakni 1,3–2,6× dari paper. Kesalahan yang sistematis di semua sampler menunjukkan bahwa sumber masalahnya ada di model, bukan di sampler. Oleh karena itu, tensor checkpoint HF kemudian dibandingkan dengan kedua checkpoint resmi, dan ternyata identik dengan versi non-EMA (G-1).

### C. Variansi FID terhadap Jumlah Sampel

Pada spesifikasi tugas, "FID variance 1k vs 50k" disebut sebagai salah satu titik rawan. Oleh karena itu, dibandingkan dua pasangan pengukuran dengan model dan sampler yang sama, tetapi jumlah sampel n berbeda. Sampel n kecil merupakan subset dari sampel 50k karena seed dan batch-nya sama.

**TABEL VIII.** FID pada n kecil vs n = 50k

| Model, sampler | n kecil | n = 50k | Selisih |
|--------|-------|---|---|
| Non-EMA, DDIM η = 0, S = 50 (L4) | 38,97 (n = 1k) | 9,69 | +29,3 |
| EMA, DDPM σ̂, S = 1000 (A100) | 5,25 (n = 10k) | 3,18 | +2,07 |

Berdasarkan Tabel VIII, diketahui bahwa FID **bias ke atas** pada n kecil. Hal ini terjadi karena mean dan kovarians fitur Inception diestimasi dari sampel yang lebih sedikit, dan biasnya kira-kira sebanding dengan 1/n [3]. Kedua pasangan konsisten dengan hubungan tersebut, dengan koefisien kurang lebih 3,0·10⁴ dan 2,6·10⁴ (angka 1k diambil dari `results/smoke_fid.csv`). Dengan koefisien ini, FID DDIM η = 0 S = 1000 pada 50k sampel **diperkirakan** 3,9–4,2 (paper 4,04). Angka ini merupakan perkiraan, bukan hasil pengukuran.

Hal ini berarti FID dari 1k sampel bisa meleset puluhan poin dan **tidak boleh** dibandingkan langsung dengan angka paper. Studi lengkap (beberapa seed per n dan implementasi FID kedua) belum sempat dijalankan.

## V. Audit Penggunaan AI Coding Tool

**Tool.** Claude Code (Anthropic) di VS Code dipakai untuk menulis kode di `src/`, notebook Colab, dan draf dokumen. Eksekusi eksperimen dan pengecekan hasil dilakukan sendiri oleh penulis, lewat smoke test CPU, perbandingan dengan kode resmi, dan pencocokan setiap angka dengan CSV. Seluruh isi laporan ini telah dibaca dan disetujui oleh penulis. Log lengkap ada di `docs/ai-audit-log.md`.

**Tugas yang dipercepat.** Terdapat tiga tugas yang paling terbantu, yakni sebagai berikut :

1. Pipeline sampling yang bisa diresume per chunk di Google Drive. Runtime memang sempat putus satu kali tepat setelah sampling DDPM 50k, dan pemulihannya cukup dengan menghitung FID.
2. Sampler DDIM manual beserta uji kesetaraannya dengan diffusers.
3. Konversi bobot EMA resmi ke format diffusers.

**Bug dan halusinasi dari AI.** Berikut kesalahan AI yang ditemukan beserta cara menemukannya :

- **Halusinasi fakta "checkpoint HF adalah EMA".** Pada spesifikasi awal yang ditulis AI, `google/ddpm-cifar10-32` disebut sebagai *"the official DDPM CIFAR-10 EMA checkpoint"*. Klaim ini salah, sehingga grid E1 pertama (15 sel, kurang lebih 7 jam GPU untuk sampling saja) berjalan pada model yang keliru. Cara ditemukan dan buktinya ada di Bagian IV-B dan G-1. Pelajaran yang diambil adalah checkpoint pretrained harus diverifikasi terhadap sumber resminya sebelum run panjang.
- **Detail paper yang salah.** Oleh AI dituliskan bahwa DDIM memakai lompatan linear seragam, padahal pada [2, Lamp. D.2] disebutkan pola kuadratik untuk CIFAR-10. Kesalahan ini ditemukan sebelum run GPU pertama, saat membaca opsi `quad` di kode resmi.
- **Silent failure pada label GPU.** Saat run dilanjutkan, GPU *saat ini* dituliskan oleh sampler ke `meta.json`. Perbaikan dari AI belum dicommit, sehingga versi lama yang dipakai pada run A100. Akibatnya, 7 sel yang diukur di L4 tercatat sebagai A100. Yang terdampak hanya kolom waktu dan GPU, sedangkan FID tidak. Kolom tersebut sudah dikoreksi, dan sel campuran L4+A100 tidak dipakai untuk analisis waktu.
- **Hipotesis salah di draf laporan ini.** Pada draf AI, gap σ̂ S = 100 diduga disebabkan oleh "hanya 96 langkah unik". Setelah kode resmi diperiksa, ternyata kode resmi memiliki duplikat yang sama, sehingga hipotesis tersebut dibuang. Pada draf yang sama juga dituliskan rasio "1,3–2,1× di semua sel" yang tidak cocok dengan CSV, dan rasio tersebut sudah dihitung ulang.

**Refleksi.** Output AI paling dapat dipercaya untuk kode yang hasilnya langsung bisa diuji, misalnya pipeline sampling dan konversi bobot yang dicek lewat smoke test dan uji kesetaraan. Sebaliknya, klaim AI tentang fakta di luar kode, seperti isi checkpoint dan detail paper, ternyata paling sering salah dan paling mahal akibatnya, karena satu klaim yang tidak dicek menghabiskan kurang lebih 7 jam GPU. Oleh karena itu, pada proyek berikutnya setiap klaim AI tentang checkpoint, paper, atau angka akan dicocokkan terlebih dahulu dengan sumber primernya sebelum run panjang dijalankan.

## VI. Keterbatasan dan Reproduksi

**Keterbatasan.** Beberapa hal belum dikerjakan, yakni studi variansi FID antar-seed dan antar-implementasi (baru ada dua pasangan n di Bagian IV-C), run 50k untuk DDIM S = 1000, uji hipotesis gap σ̂ S = 10, pengukuran kecepatan di T4, dan uji resume training di GPU. Training tidak pernah putus, sehingga jalur resume belum pernah terpakai. Oleh karena itu, selisih kecil di Bagian III-A dan perkiraan di Bagian IV-C harus dibaca dengan hati-hati, dan kelima hal tersebut masih perlu dikerjakan bila tersedia waktu GPU tambahan.

**Reproduksi.** Kode, CSV, dan log tersedia di repo `Ferdin-Arsenic/IF5152-repro-ddpm-ddim`, dan perintah per eksperimen ada di `README.md`. Notebook `00_env_and_smoke.ipynb` dan `01_pretrained_and_scratch.ipynb` menyimpan output asli semua run, termasuk sel pemulihan setelah runtime putus. Gambar 1–3 dibuat dengan `python -m src.plots`, sedangkan Gambar 4 dengan `python -m src.plots --samples <Drive>/if5152_g1/samples`.

## Referensi

[1] J. Ho, A. Jain, and P. Abbeel, "Denoising diffusion probabilistic models," in *Proc. NeurIPS*, 2020, pp. 6840–6851.

[2] J. Song, C. Meng, and S. Ermon, "Denoising diffusion implicit models," in *Proc. ICLR*, 2021.

[3] M. J. Chong and D. Forsyth, "Effectively unbiased FID and Inception Score and where to find them," in *Proc. CVPR*, 2020.

[4] P. von Platen *et al.*, "Diffusers: State-of-the-art diffusion models," 2022. [Online]. Available: https://github.com/huggingface/diffusers

[5] A. Obukhov *et al.*, "High-fidelity performance metrics for generative models in PyTorch," 2020. [Online]. Available: https://github.com/toshas/torch-fidelity

[6] J. Ho, "diffusion: Official DDPM implementation (TensorFlow)." [Online]. Available: https://github.com/hojonathanho/diffusion

[7] J. Song, "ddim: Official DDIM implementation (PyTorch)." [Online]. Available: https://github.com/ermongroup/ddim
