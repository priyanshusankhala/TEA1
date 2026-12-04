#!/usr/bin/env python3
"""
Overlay SCAMP-extracted centroids on a grayscale (B&W) tactile frame.
Usage:  python overlay_scamp.py scamp_out.csv frame.png
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

if len(sys.argv) < 3:
    print("Usage: python overlay_scamp.py <centroids.csv> <frame_image>")
    sys.exit(1)

CSV   = Path(sys.argv[1])
FRAME = Path(sys.argv[2])
OUT   = Path('fig/scamp_overlay.pdf')
OUT.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV)
print('columns:', list(df.columns))

# Match coordinate columns
xcol = next(c for c in df.columns if c.lower() in ('x', 'cx', 'centroid_x', 'col'))
ycol = next(c for c in df.columns if c.lower() in ('y', 'cy', 'centroid_y', 'row'))

# Filter to target frame if a frame column exists
if 'frame' in [c.lower() for c in df.columns]:
    fcol = [c for c in df.columns if c.lower() == 'frame'][0]
    target = int(''.join(filter(str.isdigit, FRAME.stem)))
    df = df[df[fcol] == target]
    print(f'filtered to frame {target}')

x = df[xcol].to_numpy(float)
y = df[ycol].to_numpy(float)
print(f'{len(x)} centroids | raw x:[{x.min():.0f},{x.max():.0f}] y:[{y.min():.0f},{y.max():.0f}]')

# Load the image
img = mpimg.imread(FRAME)
img_h, img_w = img.shape[:2]
print(f'image shape: ({img_h}, {img_w})')

# --- Convert background to Black & White (Grayscale) ---
if img.ndim == 3:
    # Standard ITU-R BT.601 luminance conversion
    img_bw = np.dot(img[..., :3], [0.2989, 0.5870, 0.1140])
else:
    img_bw = img

# --- Coordinate Transform ---
if (img_w, img_h) == (256, 256):
    pass
else:
    scale = 256.0 / img_w
    y_offset = (256.0 - img_h * scale) / 2.0
    x = x / scale
    y = (y - y_offset) / scale

fig, ax = plt.subplots(figsize=(8, 6))
# Render background in grayscale
ax.imshow(img_bw, cmap='gray')

# Draw cyan marker circles on top
ax.scatter(x, y, s=80, facecolors='none', edgecolors='cyan',
           linewidths=2.0, label=f'SCAMP centroids (n={len(x)})')

ax.legend(loc='upper right', fontsize=10, framealpha=0.85)
ax.set_xlim(0, img_w)
ax.set_ylim(img_h, 0)
ax.axis('off')
plt.tight_layout()
plt.savefig(OUT, bbox_inches='tight', dpi=300)
print(f'saved -> {OUT}')
