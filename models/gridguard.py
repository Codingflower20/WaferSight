"""
GridGuardNet — multi-branch restoration + 2x super-resolution architecture.

Handles speckle noise, Gaussian noise, and 2x downsampling in a single
forward pass. 712,140 trainable parameters (96% of 740k budget).

Design summary:
  - Global bicubic residual skip: network only learns the correction.
  - Tri-branch feature extraction:
      * NAFBlocks (Restormer-family, SimpleGate) for texture
      * MDTA channel-attention (O(C^2), safe at any resolution) for periodic structure
      * Reflect-padded conv blocks for sharp edges
  - Nonlinear reconstruction stack + PixelShuffle 2x upsample.
  - Eval-only output clamp (gradient-preserving during training).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """Activation-free block with SimpleGate + depthwise conv + residual."""
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c * 2, kernel_size=1)
        self.dwconv = nn.Conv2d(c * 2, c * 2, kernel_size=3, padding=1, groups=c * 2)
        self.sg = SimpleGate()
        self.conv2 = nn.Conv2d(c, c, kernel_size=1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.dwconv(out)
        out = self.sg(out)
        out = self.conv2(out)
        return out + x


class MDTA(nn.Module):
    """Restormer-style multi-head channel attention. O(C^2) softmax, so safe
    at any spatial resolution (128, 256, 512)."""
    def __init__(self, channels, num_heads=4):
        super().__init__()
        assert channels % num_heads == 0
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.qkv_dwconv = nn.Conv2d(
            channels * 3, channels * 3,
            kernel_size=3, padding=1, groups=channels * 3, bias=False,
        )
        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(b, self.num_heads, c // self.num_heads, h * w)
        k = k.reshape(b, self.num_heads, c // self.num_heads, h * w)
        v = v.reshape(b, self.num_heads, c // self.num_heads, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.project_out(out) + x


class EdgeBlock(nn.Module):
    """Reflect-padded conv residual pathway for boundary preservation."""
    def __init__(self, c):
        super().__init__()
        self.reflect_pad = nn.ReflectionPad2d(1)
        self.conv = nn.Conv2d(c, c, kernel_size=3, padding=0)

    def forward(self, x):
        return self.conv(self.reflect_pad(x)) + x


class GridGuardNet(nn.Module):
    """
    Multi-branch parallel restoration + 2x SR network with bicubic skip.

    Handles both 128x128 -> 256x256 and 256x256 -> 512x512 in a single
    forward pass (input-shape agnostic).
    """
    def __init__(
        self,
        in_c=1,
        out_c=1,
        base_channels=96,
        n_texture=6,
        n_periodic=2,
        n_edge=4,
        n_reconstruct=3,
    ):
        super().__init__()
        self.input_conv = nn.Conv2d(in_c, base_channels, kernel_size=3, padding=1)
        self.layer_norm = nn.GroupNorm(1, base_channels)

        self.branch_texture = nn.Sequential(
            *[NAFBlock(base_channels) for _ in range(n_texture)]
        )
        self.branch_periodic = nn.Sequential(
            *[MDTA(base_channels, num_heads=4) for _ in range(n_periodic)]
        )
        self.branch_edge = nn.Sequential(
            *[EdgeBlock(base_channels) for _ in range(n_edge)]
        )

        self.fusion = nn.Conv2d(base_channels * 3, base_channels, kernel_size=1)
        self.reconstruct = nn.Sequential(
            *[NAFBlock(base_channels) for _ in range(n_reconstruct)]
        )

        self.pixel_shuffle_conv = nn.Conv2d(base_channels, out_c * 4, kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(2)

    def forward(self, x):
        # Global bicubic base (coarse solution)
        base = F.interpolate(x, scale_factor=2, mode='bicubic', align_corners=False)

        # Feature extraction
        feat = self.input_conv(x)
        feat = self.layer_norm(feat)

        b_tex = self.branch_texture(feat)
        b_per = self.branch_periodic(feat)
        b_edg = self.branch_edge(feat)

        # Fuse and refine
        fused = self.fusion(torch.cat([b_tex, b_per, b_edg], dim=1))
        fused = self.reconstruct(fused)

        # Upsample residual, add to bicubic base
        res = self.pixel_shuffle(self.pixel_shuffle_conv(fused))
        out = base + res

        # Clamp to [0, 1] only in eval mode (gradient-preserving during training).
        if not self.training:
            out = torch.clamp(out, 0.0, 1.0)
        return out


if __name__ == "__main__":
    m = GridGuardNet()
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"Params: {n:,} / 740,000  ({100 * n / 740000:.1f}%)")
    m.eval()
    for sz in (128, 256):
        x = torch.randn(1, 1, sz, sz)
        y = m(x)
        print(f"{sz}x{sz} -> {tuple(y.shape)}  OK")
