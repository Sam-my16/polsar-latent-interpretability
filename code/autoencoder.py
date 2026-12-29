"""Complex-valued residual autoencoder for PolSAR patches.

Based on the architecture of Gabot et al. (2024), https://doi.org/10.1109/RADAR58436.2024.10993988

Input: the six unique elements of the coherency matrix (T11, T22, T33, T12, T13, T23) as complex
channels, in 64 x 64 patches. Latent: a vector of 1024 complex numbers.

    encoder   4 residual blocks, 64 x 64 -> 8 x 8, 16 -> 128 channels
    latent    complex linear layer, 128 x 8 x 8 -> 1024, and another one back
    decoder   3 upsampling + residual blocks, 8 x 8 -> 64 x 64, and a final 1 x 1 convolution

Run this file to check the shapes with a random patch:

    python code/autoencoder.py
"""
import torch
import torchcvnn.nn as c_nn
from torch import nn


class ResidualBlock(nn.Module):
    """conv - norm - CReLU - conv - norm, plus a shortcut, then CReLU.

    The shortcut is a 1 x 1 convolution with normalization, or the identity if the block changes
    neither the number of channels nor the size.
    """

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1,
                      dtype=torch.complex64),
            c_nn.BatchNorm2d(out_channels),
            c_nn.CReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1,
                      dtype=torch.complex64),
            c_nn.BatchNorm2d(out_channels),
        )
        if in_channels == out_channels and stride == 1:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False,
                          dtype=torch.complex64),
                c_nn.BatchNorm2d(out_channels),
            )
        self.activation = c_nn.CReLU()      # ReLU on the real and imaginary parts, separately

    def forward(self, x):
        return self.activation(self.main(x) + self.shortcut(x))


class ComplexAutoencoder(nn.Module):
    """Residual autoencoder with a complex latent vector."""

    def __init__(self, in_channels=6, base_channels=16, num_levels=4, latent_dim=1024,
                 patch_size=64):
        super().__init__()
        # Each level after the first one halves the size and doubles the channels
        channels = [base_channels * 2 ** level for level in range(num_levels)]
        latent_side = patch_size // 2 ** (num_levels - 1)
        feature_shape = (channels[-1], latent_side, latent_side)
        num_features = channels[-1] * latent_side ** 2

        encoder = [ResidualBlock(in_channels, channels[0])]
        for level in range(1, num_levels):
            encoder.append(ResidualBlock(channels[level - 1], channels[level], stride=2))
        self.encoder = nn.Sequential(*encoder)

        self.to_latent = nn.Sequential(
            nn.Flatten(), nn.Linear(num_features, latent_dim, dtype=torch.complex64))
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, num_features, dtype=torch.complex64),
            nn.Unflatten(1, feature_shape))

        decoder = []
        for level in reversed(range(1, num_levels)):
            decoder.append(c_nn.Upsample(scale_factor=2, mode='nearest'))
            decoder.append(ResidualBlock(channels[level], channels[level - 1]))
        decoder.append(nn.Conv2d(channels[0], in_channels, kernel_size=1, dtype=torch.complex64))
        self.decoder = nn.Sequential(*decoder)

    def encode(self, x):
        """(patches, channels, size, size) -> (patches, latent_dim), both complex."""
        return self.to_latent(self.encoder(x))

    def decode(self, z):
        return self.decoder(self.from_latent(z))

    def forward(self, x):
        z = self.encode(x)
        return z, self.decode(z)


def main():
    model = ComplexAutoencoder().eval()
    patch = torch.randn(1, 6, 64, 64, dtype=torch.complex64)
    with torch.no_grad():
        z, output = model(patch)
    # The diagonal of T is real, so a patch holds 3 + 2 * 3 = 9 real values per pixel
    input_values = 9 * 64 * 64
    latent_values = 2 * z.shape[1]
    print(f'input {tuple(patch.shape)}, latent {tuple(z.shape)}, output {tuple(output.shape)}')
    print(f'{input_values} -> {latent_values} real values: {input_values / latent_values:.0f}x')


if __name__ == '__main__':
    main()
