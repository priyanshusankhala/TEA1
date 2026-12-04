#!/usr/bin/env python3
"""Figure 1: Morphological Erosion Before/After"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

before = np.array([
    [0,0,0,0,0,0,0,0,0],
    [0,0,0,1,1,1,0,0,0],
    [0,0,1,1,1,1,1,0,0],
    [0,1,1,1,1,1,1,1,0],
    [0,1,1,1,1,1,1,1,0],
    [0,1,1,1,1,1,1,1,0],
    [0,0,1,1,1,1,1,0,0],
    [0,0,0,1,1,1,0,0,0],
    [0,0,0,0,0,0,0,0,0],
], dtype=int)

def erode(img):
    out = np.zeros_like(img)
    for i in range(1, img.shape[0]-1):
        for j in range(1, img.shape[1]-1):
            if (img[i,j] and img[i-1,j] and img[i+1,j]
                          and img[i,j-1] and img[i,j+1]):
                out[i,j] = 1
    return out

after = erode(before)
cmap = ListedColormap(['#1a1a2e', '#16c79a'])

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
fig.suptitle('Morphological Erosion on the PE Array', fontsize=15, fontweight='bold')
titles = ['Before  (R5: ' + str(before.sum()) + ' pixels)',
          'After 1 Erosion  (R6: ' + str(after.sum()) + ' pixels)']
for ax, grid, title in zip(axes, [before, after], titles):
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1)
    ax.set_title(title, fontsize=12)
    ax.set_xticks(np.arange(-0.5, 9, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 9, 1), minor=True)
    ax.grid(which='minor', color='gray', linewidth=0.5)
    ax.set_xticks([]); ax.set_yticks([])
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if grid[i,j]:
                ax.text(j, i, '1', ha='center', va='center',
                        color='white', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/priyanshu/scamp5_results/figures/fig1_erosion.png', dpi=200, bbox_inches='tight')
print('Saved fig1_erosion.png')
