#!/usr/bin/env python3
"""Reproduces Table 1: Parameter comparison between MLP and U-Net."""

# MLP (ours): 3 independent models (Fx, Fy, Fz), each: 128 -> 128 -> 64 -> 1
mlp_layer1 = (128 * 128) + 128
mlp_layer2 = (128 * 64) + 64
mlp_output = (64 * 1) + 1
mlp_per_axis = mlp_layer1 + mlp_layer2 + mlp_output
mlp_total = 3 * mlp_per_axis

# FEATS U-Net: 4 down blocks [16, 32, 64, 128], bottleneck [256], 4 up blocks [128, 64, 32, 16], out 1x1 [3]
def conv(c_in, c_out): return (3 * 3 * c_in + 1) * c_out
def upconv(c_in, c_out): return (2 * 2 * c_in + 1) * c_out

unet_total = (
    conv(3,16) + conv(16,16) +
    conv(16,32) + conv(32,32) +
    conv(32,64) + conv(64,64) +
    conv(64,128) + conv(128,128) +
    conv(128,256) + conv(256,256) +
    upconv(256,128) + conv(256,128) + conv(128,128) +
    upconv(128,64) + conv(128,64) + conv(64,64) +
    upconv(64,32) + conv(64,32) + conv(32,32) +
    upconv(32,16) + conv(32,16) + conv(16,16) +
    (1 * 1 * 16 + 1) * 3
)

print("="*60)
print(f"Table 1 Reproduction:")
print("="*60)
print(f"MLP (ours, three axes): 3 × (128 → 128 → 64 → 1) = {mlp_total:,} parameters")
print(f"FEATS U-Net baseline:   240×320×3 → 24×32×3       = {unet_total:,} parameters")
print(f"Ratio: U-Net requires ~{unet_total / mlp_total:.1f}× more parameters than our MLP.")
print("="*60)
