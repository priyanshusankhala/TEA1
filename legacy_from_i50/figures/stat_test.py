#!/usr/bin/env python3
"""Paired statistical test: thinning vs erosion (same frames)."""
import numpy as np
from scipy import stats

def compare(name_a, name_b):
    a = np.load('/tmp/%s_matchrate.npy' % name_a)
    b = np.load('/tmp/%s_matchrate.npy' % name_b)
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    # Paired t-test (same frames = paired samples)
    t, p = stats.ttest_rel(a, b)
    # Wilcoxon (non-parametric backup)
    try:
        w, pw = stats.wilcoxon(a, b)
    except:
        pw = float('nan')
    print("="*60)
    print(" %s  vs  %s" % (name_a, name_b))
    print("="*60)
    print("%s mean match rate: %.1f%%" % (name_a, a.mean()*100))
    print("%s mean match rate: %.1f%%" % (name_b, b.mean()*100))
    print("Difference:           %+.1f%%" % ((a.mean()-b.mean())*100))
    print("-"*60)
    print("Paired t-test:    t=%.3f, p=%.4f" % (t, p))
    print("Wilcoxon test:    p=%.4f" % pw)
    if p < 0.05:
        better = name_a if a.mean()>b.mean() else name_b
        print(">>> SIGNIFICANT difference (p<0.05). %s is better." % better)
    else:
        print(">>> NO significant difference (p>=0.05). Methods are comparable.")
    print("="*60)

# Compare thinning vs erosion on each dataset
compare("Thinning_RGB", "Erosion_RGB")
print()
compare("Thinning_BW", "Erosion_BW")
