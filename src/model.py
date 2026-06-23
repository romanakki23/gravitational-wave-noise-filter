import torch
import torch.nn as nn

class Conv1DDenoisingAutoencoder(nn.Module):
    """
    1-D convolutional autoencoder for strain denoising.
    Input shape: (batch, 1, window_size)
    Output shape: (batch, 1, window_size)
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, padding=4),
            nn.GELU(),
            nn.Conv1d(16, 24, kernel_size=7, stride=2, padding=3),
            nn.GELU(),
            nn.Conv1d(24, 32, kernel_size=7, stride=2, padding=3),
            nn.GELU(),
            nn.ConvTranspose1d(32, 24, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(24, 16, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv1d(16, 1, kernel_size=9, padding=4),
        )

    def forward(self, x):
        return self.net(x)
