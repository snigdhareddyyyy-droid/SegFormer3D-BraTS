"""SegFormer3D: hierarchical transformer encoder + all-MLP decoder.

Shapes use B = batch, C = channels, N = D*H*W tokens.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class OverlapPatchEmbed3D(nn.Module):
    """Halve the resolution with an overlapping convolution, then flatten to tokens."""

    def __init__(self, in_ch, dim):
        super().__init__()
        self.proj = nn.Conv3d(in_ch, dim, 3, stride=2, padding=1)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.proj(x)
        shape = x.shape[2:]
        return self.norm(x.flatten(2).transpose(1, 2)), shape


class EfficientAttention(nn.Module):
    """Self-attention whose keys/values are downsampled by ``sr_ratio`` per axis.

    Cost falls from O(N^2) to O(N^2 / sr_ratio^3).
    """

    def __init__(self, dim, num_heads, sr_ratio):
        super().__init__()
        self.num_heads = num_heads
        self.sr_ratio = sr_ratio
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        if sr_ratio > 1:
            self.sr = nn.Conv3d(dim, dim, sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x, shape):
        B, N, C = x.shape
        ctx = x
        if self.sr_ratio > 1:
            ctx = self.sr(x.transpose(1, 2).reshape(B, C, *shape))
            ctx = self.norm(ctx.flatten(2).transpose(1, 2))
        q = self.q(x).reshape(B, N, self.num_heads, -1).transpose(1, 2)
        k, v = self.kv(ctx).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(B, N, C))


class SeparableDWConv3d(nn.Module):
    """Depth-wise 3x3x3 receptive field, factorised into a 3x3 and a 1D convolution.

    Grouped ``Conv3d`` is very slow on Apple's MPS backend; this form was ~50x faster there
    (7 ms vs 369 ms, forward + backward, 128 channels at 32^3, batch 2, M4 Pro).
    """

    def __init__(self, dim):
        super().__init__()
        self.plane = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.axis = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)

    def forward(self, x, shape):
        B, N, C = x.shape
        D, H, W = shape
        x = self.plane(x.reshape(B * D, H, W, C).permute(0, 3, 1, 2))
        x = x.reshape(B, D, C, H * W).permute(0, 3, 2, 1).reshape(-1, C, D)
        return self.axis(x).reshape(B, H * W, C, D).permute(0, 3, 1, 2).reshape(B, N, C)


class MixFFN(nn.Module):
    """MLP with a depth-wise convolution, which supplies positional information."""

    def __init__(self, dim, ratio=4):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * ratio)
        self.dwconv = SeparableDWConv3d(dim * ratio)
        self.fc2 = nn.Linear(dim * ratio, dim)

    def forward(self, x, shape):
        return self.fc2(F.gelu(self.dwconv(self.fc1(x), shape)))


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, sr_ratio, mix_ffn):
        super().__init__()
        self.mix_ffn = mix_ffn
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientAttention(dim, num_heads, sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MixFFN(dim) if mix_ffn else nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )

    def forward(self, x, shape):
        x = x + self.attn(self.norm1(x), shape)
        y = self.norm2(x)
        return x + (self.mlp(y, shape) if self.mix_ffn else self.mlp(y))


class Encoder(nn.Module):
    def __init__(self, in_channels, dims, heads, sr_ratios, depths, mix_ffn):
        super().__init__()
        self.stages = nn.ModuleList()
        for dim, h, sr, depth in zip(dims, heads, sr_ratios, depths):
            self.stages.append(nn.ModuleDict({
                "patch_embed": OverlapPatchEmbed3D(in_channels, dim),
                "blocks": nn.ModuleList(TransformerBlock(dim, h, sr, mix_ffn) for _ in range(depth)),
                "norm": nn.LayerNorm(dim),
            }))
            in_channels = dim

    def forward(self, x):
        features = []
        for stage in self.stages:
            x, shape = stage["patch_embed"](x)
            for block in stage["blocks"]:
                x = block(x, shape)
            x = stage["norm"](x)
            x = x.transpose(1, 2).reshape(x.shape[0], -1, *shape)
            features.append(x)
        return features


class MLPDecoder(nn.Module):
    """Project every stage to a common width, upsample, concatenate, fuse, classify."""

    def __init__(self, dims, width, num_classes, nonlinear):
        super().__init__()
        self.proj = nn.ModuleList(nn.Conv3d(d, width, 1) for d in dims)
        self.fuse = nn.Conv3d(width * len(dims), width, 1)
        self.act = nn.Sequential(nn.GroupNorm(8, width), nn.GELU()) if nonlinear else nn.Identity()
        self.classifier = nn.Conv3d(width, num_classes, 1)

    def forward(self, features):
        size = features[0].shape[2:]
        x = [F.interpolate(p(f), size=size, mode="trilinear", align_corners=False)
             for p, f in zip(self.proj, features)]
        return self.classifier(self.act(self.fuse(torch.cat(x, dim=1))))


class SegFormer3D(nn.Module):
    """``legacy=True`` rebuilds the original course model so its checkpoint still loads:
    a plain MLP instead of Mix-FFN, and a decoder with no norm or activation."""

    def __init__(self, in_channels=4, num_classes=4, dims=(32, 64, 160, 256), heads=(1, 2, 5, 8),
                 sr_ratios=(4, 2, 1, 1), depths=(2, 2, 2, 2), decoder_width=128, legacy=False):
        super().__init__()
        self.encoder = Encoder(in_channels, dims, heads, sr_ratios, depths, mix_ffn=not legacy)
        self.decoder = MLPDecoder(dims, decoder_width, num_classes, nonlinear=not legacy)

    def forward(self, x):
        out = self.decoder(self.encoder(x))
        return F.interpolate(out, size=x.shape[2:], mode="trilinear", align_corners=False)
