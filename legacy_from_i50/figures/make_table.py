#!/usr/bin/env python3
"""Build a side-by-side comparison table from saved per-frame data."""
import numpy as np, os

methods = ['Thinning_RGB','Thinning_BW','Erosion_RGB','Erosion_BW']
print("="*70)
print("%-15s %12s %12s %12s" % ("Method","MatchRate","MeanErr(px)","MedianErr"))
print("="*70)
for m in methods:
    mr_f='/tmp/%s_matchrate.npy'%m
    er_f='/tmp/%s_errors.npy'%m
    if not os.path.exists(mr_f):
        print("%-15s  (no data — run evaluate_any.py first)" % m); continue
    mr=np.load(mr_f); er=np.load(er_f)
    print("%-15s %11.1f%% %12.3f %12.3f" %
          (m, mr.mean()*100, er.mean(), np.median(er)))
print("="*70)
