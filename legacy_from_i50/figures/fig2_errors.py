#!/usr/bin/env python3
"""Figure 2: Error Histogram + CDF (robust to malformed CSV rows)"""
import csv
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

DETECTED = "/home/priyanshu/scamp5_results/marker_centroids_v18.csv"
GT_DIR = "/home/priyanshu/datasets/marker_scamp5/shifts"
OUT = "/home/priyanshu/scamp5_results/figures"

# ---- Load detections, SKIPPING any malformed rows ----
detected = defaultdict(list)
skipped = 0
with open(DETECTED) as f:
    reader = csv.DictReader(f)
    for row in reader:
        # Guard against missing/None/empty values
        if (row.get('frame') is None or row.get('col') is None
                or row.get('row') is None):
            skipped += 1
            continue
        try:
            frame = int(row['frame'])
            col = float(row['col'])
            r = float(row['row'])
        except (ValueError, TypeError):
            skipped += 1
            continue
        detected[frame].append((col, r))

print("Loaded %d frames, skipped %d bad rows" % (len(detected), skipped))

# ---- Compute offset from frame 0 ----
gt0 = np.loadtxt(GT_DIR + "/0000.txt")[:, :2]
det0 = np.array(detected[0])
D = cdist(det0, gt0)
di, gi = linear_sum_assignment(D)
offs = np.array([(det0[d][0]-gt0[g][0], det0[d][1]-gt0[g][1])
        for d, g in zip(di, gi) if D[d, g] < 15])
OFF_X, OFF_Y = np.median(offs[:, 0]), np.median(offs[:, 1])
print("Offset: dx=%.2f dy=%.2f" % (OFF_X, OFF_Y))

# ---- Collect matched errors ----
all_errors = []
for frame in sorted(detected.keys()):
    try:
        gt = np.loadtxt(GT_DIR + "/%04d.txt" % frame)[:, :2]
    except Exception:
        continue
    if len(detected[frame]) == 0:
        continue
    det = np.array(detected[frame])
    det[:, 0] -= OFF_X
    det[:, 1] -= OFF_Y
    D = cdist(det, gt)
    di, gi = linear_sum_assignment(D)
    for d, g in zip(di, gi):
        if D[d, g] < 10:
            all_errors.append(D[d, g])

all_errors = np.array(all_errors)
print("Total matched: %d, Mean: %.2f, Median: %.2f" %
      (len(all_errors), all_errors.mean(), np.median(all_errors)))

# ---- Plot Histogram + CDF ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.hist(all_errors, bins=40, color='#3a7bd5', edgecolor='black', alpha=0.8)
ax1.axvline(all_errors.mean(), color='red', linestyle='--', linewidth=2,
            label='Mean = %.2f px' % all_errors.mean())
ax1.axvline(np.median(all_errors), color='orange', linestyle='--', linewidth=2,
            label='Median = %.2f px' % np.median(all_errors))
ax1.set_xlabel('Localization Error (pixels)', fontsize=12)
ax1.set_ylabel('Number of Markers', fontsize=12)
ax1.set_title('Error Distribution', fontsize=13, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(alpha=0.3)

sorted_e = np.sort(all_errors)
cdf = np.arange(1, len(sorted_e)+1) / len(sorted_e) * 100
pct_5 = (all_errors < 5).mean() * 100
ax2.plot(sorted_e, cdf, color='#16a085', linewidth=2.5)
ax2.axvline(5, color='red', linestyle='--', alpha=0.6)
ax2.axhline(pct_5, color='red', linestyle='--', alpha=0.6)
ax2.plot(5, pct_5, 'ro', markersize=8)
ax2.annotate('%.1f%% within 5 px' % pct_5, xy=(5, pct_5),
             xytext=(6, pct_5-15), fontsize=11, fontweight='bold',
             arrowprops=dict(arrowstyle='->', color='red'))
ax2.set_xlabel('Localization Error (pixels)', fontsize=12)
ax2.set_ylabel('Cumulative Percentage (%)', fontsize=12)
ax2.set_title('Cumulative Distribution Function', fontsize=13, fontweight='bold')
ax2.set_xlim(0, 10); ax2.set_ylim(0, 100); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT + "/fig2_errors.png", dpi=200, bbox_inches='tight')
print("Saved fig2_errors.png")
