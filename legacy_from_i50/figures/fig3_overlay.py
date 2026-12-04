#!/usr/bin/env python3
"""Figure 3: Frame 0 Detection vs Ground Truth Overlay"""
import csv
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

DETECTED = "/home/priyanshu/scamp5_results/marker_centroids_v18.csv"
GT_DIR = "/home/priyanshu/datasets/marker_scamp5/shifts"
OUT = "/home/priyanshu/scamp5_results/figures"

detected = defaultdict(list)
with open(DETECTED) as f:
    reader = csv.DictReader(f)
    for row in reader:
        if int(row['frame']) == 0:
            detected[0].append((float(row['col']), float(row['row'])))

det = np.array(detected[0])
gt = np.loadtxt(GT_DIR + "/0000.txt")[:, :2]
D = cdist(det, gt)
di, gi = linear_sum_assignment(D)
offs = np.array([(det[d][0]-gt[g][0], det[d][1]-gt[g][1])
        for d, g in zip(di, gi) if D[d, g] < 15])
OFF_X, OFF_Y = np.median(offs[:, 0]), np.median(offs[:, 1])
det_corr = det.copy()
det_corr[:, 0] -= OFF_X
det_corr[:, 1] -= OFF_Y

D2 = cdist(det_corr, gt)
di2, gi2 = linear_sum_assignment(D2)

fig, ax = plt.subplots(figsize=(10, 8))
ax.scatter(gt[:, 0], gt[:, 1], s=140, facecolors='none',
           edgecolors='#2980b9', linewidths=2, label='Ground Truth', zorder=2)
ax.scatter(det_corr[:, 0], det_corr[:, 1], s=70, c='#e74c3c',
           marker='x', linewidths=2, label='SCAMP-5 Detected', zorder=3)
for d, g in zip(di2, gi2):
    if D2[d, g] < 10:
        ax.plot([det_corr[d, 0], gt[g, 0]], [det_corr[d, 1], gt[g, 1]],
                color='gray', alpha=0.4, linewidth=0.8, zorder=1)
ax.set_xlabel('Column (pixels)', fontsize=12)
ax.set_ylabel('Row (pixels)', fontsize=12)
ax.set_title('Frame 0: Detection vs. Ground Truth\n(offset-corrected: dx=%+.1f, dy=%+.1f px)'
             % (OFF_X, OFF_Y), fontsize=13, fontweight='bold')
ax.legend(fontsize=11, loc='upper right')
ax.grid(alpha=0.3)
ax.invert_yaxis()
ax.set_aspect('equal')
plt.tight_layout()
plt.savefig(OUT + "/fig3_overlay.png", dpi=200, bbox_inches='tight')
print("Saved fig3_overlay.png")
print("Frame 0: %d detected, %d ground truth" % (len(det), len(gt)))
