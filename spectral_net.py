"""
Spectral graph network used as DIGNN's predictor (STEP 3).

Rebuilt from the text of Jiang et al. 2024 (Meas. Sci. Technol. 35, 116141), eqs. (2)-(5). The authors'
code is not available, so this is a re-implementation, not their model:

    Y = FC( IGFT( g(Lambda) * IDFT( Conv1D( DFT( GFT(x) ) ) ) ) )

From the paper : one graph per input window; nodes = sensors; edge weight = 1 - Pearson r; normalized
                 Laplacian; GFT -> DFT -> two-layer 1D CNN -> IDFT -> spectral graph filter g -> IGFT ->
                 fully connected output; window of 36 points (6 h).
Our own choices: 16 channels; kernel size 3; g = learned Chebyshev polynomial of order 3 per channel; output
                 layer shared by all nodes (hidden size 64) plus one bias per sensor; the sign of each
                 eigenvector is fixed by the sum of its cubes, which does not depend on the sensor order.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralDIGNN(nn.Module):
    def __init__(self, num_sensors, window, channels=16, order=3, hidden=64):
        super().__init__()
        self.window, self.channels = window, channels
        self.conv1 = nn.Conv1d(2, 2 * channels, 3, padding=1)
        self.conv2 = nn.Conv1d(2 * channels, 2 * channels, 3, padding=1)
        self.theta = nn.Parameter(torch.randn(order + 1, channels) * 0.1)   # Chebyshev coefficients of g
        self.theta.data[0] += 1.0                                           # start close to the identity filter
        self.fc1 = nn.Linear(channels * window, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        self.bias = nn.Parameter(torch.zeros(num_sensors))

    @staticmethod
    def graph(x):
        """x (batch, time, sensors) -> eigenvalues (batch, sensors) and eigenvectors (batch, sensors, sensors)
        of the normalized Laplacian of each window's own correlation-distance graph."""
        c = x - x.mean(1, keepdim=True)
        c = c / c.norm(dim=1, keepdim=True).clamp_min(1e-6)
        eye = torch.eye(x.shape[2], device=x.device)
        w = (1 - torch.bmm(c.transpose(1, 2), c)).clamp_min(0) * (1 - eye)
        d = w.sum(-1).clamp_min(1e-6).rsqrt()
        lap = eye - d.unsqueeze(2) * w * d.unsqueeze(1)
        # 24 x 24 matrices: faster on the CPU than on the GPU
        lam, u = torch.linalg.eigh((lap + lap.transpose(1, 2)).cpu().double() / 2)
        sign = torch.where((u ** 3).sum(1, keepdim=True) < 0, -1.0, 1.0)
        return lam.float().to(x.device), (u * sign).float().to(x.device)

    def forward(self, x):
        B, L, N = x.shape
        # eigh cannot handle NaN. A window with a missing value still gives a NaN prediction below, which the
        # pipeline interpolates, exactly as with the attention-LSTM.
        with torch.no_grad():
            lam, u = self.graph(torch.nan_to_num(x))
        h = torch.fft.rfft(torch.bmm(u.transpose(1, 2), x.transpose(1, 2)), dim=-1, norm='ortho')    # GFT, DFT
        h = torch.stack([h.real, h.imag], 2).reshape(B * N, 2, -1)
        h = self.conv2(F.relu(self.conv1(h))).reshape(B, N, self.channels, 2, -1)                    # 1D CNN
        h = torch.fft.irfft(torch.complex(h[:, :, :, 0], h[:, :, :, 1]), n=L, dim=-1, norm='ortho')  # IDFT
        t = [torch.ones_like(lam), lam - 1]                                 # Chebyshev basis, eigenvalues in [0, 2]
        while len(t) < len(self.theta):
            t.append(2 * (lam - 1) * t[-1] - t[-2])
        g = torch.stack(t[:len(self.theta)], -1) @ self.theta                                        # g(Lambda)
        h = torch.einsum('bnk,bkcl->bncl', u, g.unsqueeze(-1) * h)                                   # filter, IGFT
        return self.fc2(F.relu(self.fc1(h.flatten(2)))).squeeze(-1) + self.bias
