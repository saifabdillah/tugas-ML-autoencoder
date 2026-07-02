"""
reconstruct.py
==============
Program terminal untuk merekonstruksi citra Fashion-MNIST menggunakan
model Autoencoder yang sudah dilatih.

Cara menjalankan:
    python reconstruct.py --model autoencoder_fashion_mnist.pth --index 10
    python reconstruct.py --model autoencoder_fashion_mnist.pth --index 25 --latent_dim 32
    python reconstruct.py --model autoencoder_fashion_mnist.pth --index 0 --latent_dim 2 --show

Opsi argumen:
    --model      : path ke file model .pth (wajib)
    --index      : indeks gambar dalam test dataset Fashion-MNIST (default: 0)
    --latent_dim : ukuran latent dimension sesuai saat training (default: 32)
    --show       : tampilkan gambar setelah disimpan (opsional)
"""

import argparse
import sys
import os
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# Definisi Arsitektur (harus sama persis dengan saat training)
# ============================================================

class Encoder(nn.Module):
    def __init__(self, latent_dim):
        super(Encoder, self).__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, latent_dim):
        super(Decoder, self).__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 784),
            nn.Tanh()
        )

    def forward(self, z):
        out = self.net(z)
        return out.view(-1, 1, 28, 28)


class Autoencoder(nn.Module):
    def __init__(self, latent_dim):
        super(Autoencoder, self).__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)
        self.latent_dim = latent_dim

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)


# ============================================================
# Nama kelas Fashion-MNIST
# ============================================================

CLASS_NAMES = [
    'T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]


def save_image_tensor(tensor, path):
    """Simpan tensor gambar (1, H, W) atau (H, W) ke file PNG."""
    arr = tensor.squeeze().numpy()
    # Denormalisasi dari [-1,1] ke [0,1]
    arr = arr * 0.5 + 0.5
    arr = np.clip(arr, 0.0, 1.0)
    plt.imsave(path, arr, cmap='gray', vmin=0, vmax=1)


def main():
    parser = argparse.ArgumentParser(
        description='Rekonstruksi citra Fashion-MNIST menggunakan Autoencoder terlatih.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--model',      type=str, required=True,
                        help='Path ke file model autoencoder (.pth)')
    parser.add_argument('--index',      type=int, default=0,
                        help='Indeks gambar pada test set Fashion-MNIST (0–9999, default: 0)')
    parser.add_argument('--latent_dim', type=int, default=32,
                        help='Ukuran latent dimension (harus sesuai saat training, default: 32)')
    parser.add_argument('--show',       action='store_true',
                        help='Tampilkan gambar setelah disimpan')
    args = parser.parse_args()

    # --- Validasi file model ---
    if not os.path.isfile(args.model):
        print(f'[ERROR] File model tidak ditemukan: {args.model}')
        sys.exit(1)

    if not (0 <= args.index <= 9999):
        print(f'[ERROR] Indeks harus antara 0 dan 9999, bukan: {args.index}')
        sys.exit(1)

    print('=' * 55)
    print('  Autoencoder Fashion-MNIST — Rekonstruksi Citra')
    print('=' * 55)
    print(f'  Model      : {args.model}')
    print(f'  Index      : {args.index}')
    print(f'  Latent dim : {args.latent_dim}')
    print()

    # --- Device ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'  Device     : {device}')

    # --- Load model ---
    print(f'  Memuat model...')
    model = Autoencoder(latent_dim=args.latent_dim)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.to(device)
    model.eval()
    print(f'  Model berhasil dimuat! (latent_dim={args.latent_dim})')
    total_params = sum(p.numel() for p in model.parameters())
    print(f'  Total parameter: {total_params:,}')

    # --- Load dataset ---
    print(f'\n  Memuat dataset Fashion-MNIST...')
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    test_dataset = torchvision.datasets.FashionMNIST(
        root='./data', train=False, download=True, transform=transform
    )
    print(f'  Dataset dimuat: {len(test_dataset)} gambar')

    # --- Ambil gambar sesuai indeks ---
    img_tensor, label = test_dataset[args.index]
    class_name = CLASS_NAMES[label]
    print(f'\n  Gambar index {args.index}: {class_name} (label={label})')

    # --- Rekonstruksi ---
    img_input = img_tensor.unsqueeze(0).to(device)  # (1, 1, 28, 28)

    with torch.no_grad():
        latent_vector = model.encode(img_input)
        img_recon     = model.decode(latent_vector)

    latent_np = latent_vector.cpu().numpy().flatten()
    print(f'  Latent vector (dim={args.latent_dim}): {np.round(latent_np, 4).tolist()}')

    # Hitung MSE
    mse = nn.MSELoss()(img_recon.cpu(), img_input.cpu()).item()
    print(f'  MSE rekonstruksi: {mse:.6f}')

    # --- Simpan gambar ---
    # 1. original.png
    save_image_tensor(img_tensor, 'original.png')
    print('\n  Gambar disimpan:')
    print('    ✓ original.png')

    # 2. reconstructed.png
    save_image_tensor(img_recon.cpu().squeeze(), 'reconstructed.png')
    print('    ✓ reconstructed.png')

    # 3. comparison.png (berdampingan)
    orig_arr  = img_tensor.squeeze().numpy() * 0.5 + 0.5
    recon_arr = img_recon.cpu().squeeze().numpy() * 0.5 + 0.5
    orig_arr  = np.clip(orig_arr, 0, 1)
    recon_arr = np.clip(recon_arr, 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))

    axes[0].imshow(orig_arr, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title(f'Original\n({class_name})', fontsize=11, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(recon_arr, cmap='gray', vmin=0, vmax=1)
    axes[1].set_title(f'Rekonstruksi\n(MSE={mse:.4f})', fontsize=11, fontweight='bold')
    axes[1].axis('off')

    # Difference map
    diff = np.abs(orig_arr - recon_arr)
    im = axes[2].imshow(diff, cmap='hot', vmin=0, vmax=diff.max())
    axes[2].set_title('Peta Perbedaan\n(|Original - Rekonstruksi|)', fontsize=11, fontweight='bold')
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.suptitle(
        f'Rekonstruksi Autoencoder Fashion-MNIST\n'
        f'Index={args.index} | Kelas={class_name} | Latent Dim={args.latent_dim}',
        fontsize=12, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig('comparison.png', dpi=150, bbox_inches='tight')
    print('    ✓ comparison.png')

    print('\n  Selesai! File output:')
    for fname in ['original.png', 'reconstructed.png', 'comparison.png']:
        size_kb = os.path.getsize(fname) / 1024
        print(f'    {fname} ({size_kb:.1f} KB)')

    if args.show:
        plt.show()
    else:
        plt.close()

    print('\n' + '=' * 55)
    print('  Rekonstruksi selesai!')
    print('=' * 55)


if __name__ == '__main__':
    main()
