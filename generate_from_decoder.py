import argparse
import sys
import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt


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


def tensor_to_image(tensor):
    """Konversi tensor gambar ke numpy array [0,1]."""
    arr = tensor.squeeze().cpu().numpy()
    arr = arr * 0.5 + 0.5  # denormalisasi [-1,1] → [0,1]
    return np.clip(arr, 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser(
        description='Generate citra Fashion-MNIST dari latent vector menggunakan Decoder.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--decoder',     type=str, required=True,
                        help='Path ke file decoder (.pth)')
    parser.add_argument('--latent_dim',  type=int, default=32,
                        help='Ukuran latent dimension (default: 32)')
    parser.add_argument('--z1',          type=float, default=None,
                        help='Nilai z1 (untuk latent_dim=2)')
    parser.add_argument('--z2',          type=float, default=None,
                        help='Nilai z2 (untuk latent_dim=2)')
    parser.add_argument('--latent',      type=str, default=None,
                        help='Latent vector sebagai string angka dipisah koma, misal "0.5,-1.2,0.3"')
    parser.add_argument('--random',      action='store_true',
                        help='Gunakan latent vector acak')
    parser.add_argument('--n_random',    type=int, default=8,
                        help='Jumlah gambar acak (default: 8)')
    parser.add_argument('--interpolate', action='store_true',
                        help='Mode interpolasi latent space (hanya untuk dim=2)')
    parser.add_argument('--show',        action='store_true',
                        help='Tampilkan gambar setelah disimpan')
    parser.add_argument('--output',      type=str, default='generated_image.png',
                        help='Nama file output (default: generated_image.png)')
    args = parser.parse_args()

    # --- Validasi ---
    if not os.path.isfile(args.decoder):
        print(f'[ERROR] File decoder tidak ditemukan: {args.decoder}')
        sys.exit(1)

    print('=' * 55)
    print('  Autoencoder Decoder — Generate Citra Fashion-MNIST')
    print('=' * 55)
    print(f'  Decoder    : {args.decoder}')
    print(f'  Latent dim : {args.latent_dim}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'  Device     : {device}')

    # --- Load decoder ---
    print('\n  Memuat decoder...')
    decoder = Decoder(latent_dim=args.latent_dim)
    state_dict = torch.load(args.decoder, map_location=device)
    keys = list(state_dict.keys())
    if any(k.startswith('decoder.') for k in keys):
        # File adalah autoencoder penuh — ekstrak bagian decoder saja
        decoder_state = {k.replace('decoder.', ''): v
                         for k, v in state_dict.items() if k.startswith('decoder.')}
        decoder.load_state_dict(decoder_state)
        print('  Terdeteksi: file autoencoder penuh, decoder berhasil diekstrak!')
    else:
        # File adalah decoder saja
        decoder.load_state_dict(state_dict)
        print('  Terdeteksi: file decoder saja.')
    decoder.to(device)
    decoder.eval()
    total_params = sum(p.numel() for p in decoder.parameters())
    print(f'  Decoder berhasil dimuat! (total param: {total_params:,})')

    # ============================================================
    # MODE 1: Interpolasi latent space (dim=2)
    # ============================================================
    if args.interpolate:
        if args.latent_dim != 2:
            print('[WARNING] Mode interpolasi optimal untuk latent_dim=2.')

        print('\n  Mode: Interpolasi Latent Space')
        n_steps = 15
        z_range = np.linspace(-3, 3, n_steps)
        z1_vals = np.linspace(-2.5, 2.5, 8)
        z2_vals = np.linspace(-2.5, 2.5, 8)

        fig, axes = plt.subplots(len(z2_vals), len(z1_vals),
                                  figsize=(len(z1_vals) * 1.4, len(z2_vals) * 1.4))

        for i, z2 in enumerate(reversed(z2_vals)):
            for j, z1 in enumerate(z1_vals):
                if args.latent_dim == 2:
                    z_vec = torch.tensor([[z1, z2]], dtype=torch.float32).to(device)
                else:
                    z_vec = torch.zeros(1, args.latent_dim).to(device)
                    z_vec[0, 0] = z1
                    z_vec[0, 1] = z2

                with torch.no_grad():
                    generated = decoder(z_vec)

                img = tensor_to_image(generated)
                axes[i, j].imshow(img, cmap='gray', vmin=0, vmax=1)
                axes[i, j].axis('off')

        plt.suptitle(f'Interpolasi Latent Space (dim={args.latent_dim})\n'
                      'Grid z₁ × z₂ dari -2.5 hingga 2.5',
                      fontsize=13, fontweight='bold')
        plt.tight_layout()
        out_path = 'interpolation_grid.png'
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f'\n  Interpolasi disimpan: {out_path}')
        if args.show:
            plt.show()
        else:
            plt.close()
        return

    # ============================================================
    # MODE 2: Latent vector acak
    # ============================================================
    if args.random:
        print(f'\n  Mode: Generate {args.n_random} Gambar dari Latent Vector Acak')
        np.random.seed(None)  # benar-benar acak setiap kali

        n = args.n_random
        z_random = torch.randn(n, args.latent_dim).to(device)

        with torch.no_grad():
            generated_batch = decoder(z_random)

        cols = min(n, 8)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.8, rows * 2.0))
        if rows == 1:
            axes = axes.reshape(1, -1)

        for idx in range(n):
            r, c = divmod(idx, cols)
            img = tensor_to_image(generated_batch[idx])
            axes[r, c].imshow(img, cmap='gray', vmin=0, vmax=1)
            axes[r, c].set_title(
                f'z={np.round(z_random[idx].cpu().numpy()[:2], 1).tolist()}...',
                fontsize=6
            )
            axes[r, c].axis('off')

        # Sembunyikan axes kosong
        for idx in range(n, rows * cols):
            r, c = divmod(idx, cols)
            axes[r, c].axis('off')

        plt.suptitle(f'Generasi Citra dari Latent Vector Acak\n(latent_dim={args.latent_dim})',
                      fontsize=12, fontweight='bold')
        plt.tight_layout()
        out_path = args.output if args.output != 'generated_image.png' else 'random_generated.png'
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f'\n  Gambar acak disimpan: {out_path}')
        if args.show:
            plt.show()
        else:
            plt.close()

        # Simpan juga satu gambar individual sebagai generated_image.png
        single_img = tensor_to_image(generated_batch[0])
        plt.imsave('generated_image.png', single_img, cmap='gray', vmin=0, vmax=1)
        print(f'  Gambar tunggal disimpan: generated_image.png')
        return

    # ============================================================
    # MODE 3: Latent vector eksplisit dari argumen
    # ============================================================

    # Parse latent vector
    if args.z1 is not None and args.z2 is not None and args.latent_dim == 2:
        z_values = [args.z1, args.z2]
        print(f'\n  Mode: Latent Vector Manual (z1={args.z1}, z2={args.z2})')
    elif args.latent is not None:
        try:
            z_values = [float(v.strip()) for v in args.latent.split(',')]
        except ValueError:
            print(f'[ERROR] Format --latent tidak valid. Gunakan format: "0.5,-1.2,0.3"')
            sys.exit(1)
        print(f'\n  Mode: Latent Vector dari String')
    elif args.z1 is not None or args.z2 is not None:
        print('[ERROR] Untuk latent_dim=2 gunakan --z1 dan --z2 bersama-sama.')
        sys.exit(1)
    else:
        # Default: vector nol
        z_values = [0.0] * args.latent_dim
        print(f'\n  Mode: Latent Vector Default (semua nol)')

    # Validasi panjang latent vector
    if len(z_values) != args.latent_dim:
        print(f'[ERROR] Panjang latent vector ({len(z_values)}) '
              f'tidak sesuai dengan latent_dim ({args.latent_dim})')
        print(f'        Berikan tepat {args.latent_dim} nilai.')
        sys.exit(1)

    z_array = np.array(z_values, dtype=np.float32)
    z_tensor = torch.tensor(z_array, dtype=torch.float32).unsqueeze(0).to(device)

    print(f'  Latent vector: {np.round(z_array, 4).tolist()}')

    # --- Generate gambar ---
    with torch.no_grad():
        generated = decoder(z_tensor)

    img_arr = tensor_to_image(generated)

    # --- Tampilkan dan simpan ---
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    # Gambar hasil generasi
    axes[0].imshow(img_arr, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title(f'Gambar Hasil Generasi\n(Latent Dim={args.latent_dim})',
                       fontsize=11, fontweight='bold')
    axes[0].axis('off')

    # Visualisasi latent vector
    axes[1].bar(range(len(z_array)), z_array, color='steelblue', edgecolor='black', linewidth=0.5)
    axes[1].axhline(y=0, color='black', linewidth=0.8, linestyle='--')
    axes[1].set_title(f'Latent Vector (dim={args.latent_dim})', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Dimensi')
    axes[1].set_ylabel('Nilai')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.suptitle('Generate Citra dari Decoder — Fashion-MNIST', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches='tight')

    # Simpan juga gambar saja (tanpa grafik latent)
    plt.imsave('generated_image.png', img_arr, cmap='gray', vmin=0, vmax=1)

    size_kb = os.path.getsize(args.output) / 1024
    print(f'\n  Gambar disimpan:')
    print(f'    ✓ {args.output} ({size_kb:.1f} KB)')
    print(f'    ✓ generated_image.png')

    if args.show:
        plt.show()
    else:
        plt.close()

    print('\n' + '=' * 55)
    print('  Generasi selesai!')
    print('=' * 55)


if __name__ == '__main__':
    main()