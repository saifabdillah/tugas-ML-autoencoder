# Autoencoder Fashion-MNIST
**Training di Kaggle | Rekonstruksi via Terminal**

> Tugas Individu — Pembelajaran Mesin  
> Topik: Autoencoder untuk Rekonstruksi dan Generasi Citra Fashion-MNIST

---

## Identitas

- **Nama  :** Saif Abdillah Syahid
- **NIM   :** 442023611022

---

## Deskripsi Proyek

Proyek ini mengimplementasikan model **Autoencoder** pada dataset **Fashion-MNIST** menggunakan PyTorch.  
Training dilakukan di **Kaggle Notebook**, dan rekonstruksi/generasi citra dijalankan melalui **terminal/command prompt**.

### Eksperimen Latent Dimension

| Latent Dim | Deskripsi |
|:---:|---|
| 2 | Sangat kecil — cocok untuk visualisasi 2D latent space |
| 8 | Sedang — keseimbangan kompresi dan kualitas |
| 32 | Besar — rekonstruksi paling detail (model default) |

---

## Struktur Folder

```
nama_nim_autoencoder/
├── autoencoder-fashion-mnist.ipynb     # Notebook training (Kaggle)
├── autoencoder_fashion_mnist.pth       # Model lengkap (latent_dim=32)
├── encoder_fashion_mnist.pth           # Encoder saja
├── decoder_fashion_mnist.pth           # Decoder saja
├── reconstruct.py                      # Program terminal — Opsi A
├── generate_from_decoder.py            # Program terminal — Opsi B
├── original.png                        # Gambar asli hasil reconstruct.py
├── reconstructed.png                   # Gambar rekonstruksi
├── comparison.png                      # Perbandingan original vs rekonstruksi
├── generated_image.png                 # Gambar dari generate_from_decoder.py
├── requirements.txt
└── README.md
```

---

## Environment

| Komponen | Versi |
|---|---|
| Python | 3.9+ |
| PyTorch | ≥ 2.0.0 |
| torchvision | ≥ 0.15.0 |
| matplotlib | ≥ 3.5.0 |
| numpy | ≥ 1.21.0 |

---

## Instalasi

```bash
pip install -r requirements.txt
```

---

## Cara Menjalankan Training di Kaggle

1. Buka [Kaggle](https://www.kaggle.com) → **New Notebook**
2. Upload file `autoencoder-fashion-mnist.ipynb`
3. Aktifkan GPU: *Settings → Accelerator → GPU T4 x2*
4. Jalankan semua sel: *Run All*
5. Unduh file model `.pth` dari panel output Kaggle

---

## Cara Menjalankan dari Terminal

### Opsi A — Rekonstruksi (Autoencoder Penuh)

```bash
python reconstruct.py --model autoencoder_fashion_mnist.pth --index 25
```

Output: `original.png`, `reconstructed.png`, `comparison.png`

### Opsi B — Generasi dari Decoder

```bash
python generate_from_decoder.py --decoder autoencoder_fashion_mnist_latent2.pth --z1 0.5 --z2 -1.2 --latent_dim 2
```

Output: `generated_image.png`

---

## Arsitektur

```
Encoder: 784 → 256 (ReLU) → 128 (ReLU) → latent_dim
Decoder: latent_dim → 128 (ReLU) → 256 (ReLU) → 784 (Tanh)
Loss: MSELoss | Optimizer: Adam (lr=1e-3) | Epochs: 30
```

---

## Referensi

1. Goodfellow, I., et al. (2016). *Deep Learning*. MIT Press.
2. PyTorch Docs: https://pytorch.org/docs/
3. Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist
