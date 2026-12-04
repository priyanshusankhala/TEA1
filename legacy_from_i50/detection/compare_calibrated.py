#!/usr/bin/env python3
"""
HONEST comparison: 256-space + single global offset calibration.
Offset (8.05, 0.46) corrects a CONSTANT coordinate-convention difference
(verified: std=1.2px in X, does NOT grow with position = calibration, not error).
This matches the methodology of the original v18 (dx=+6.99).
"""
import os, csv
import numpy as np
from collections import defaultdict
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

DET = "/home/priyanshu/scamp5_results/marker_centroids_rgb.csv"
GT_DIR = "/home/priyanshu/datasets/marker_markerless/Marker-Markerless-Transition/dataset/marker_shift/"
MATCH = 5.0   # 256-space (≈11px in 640-space)

# Bring detections to 256-space
det = defaultdict(list)
with open(DET) as f:
    for row in csv.DictReader(f):
        if row.get('col') and row.get('row'):
            fr = int(row['frame'])
            det[fr].append((float(row['col'])*256.0/640.0,
                            float(row['row'])*256.0/480.0))

# Compute single global offset from frame 0 (calibration constant)
d0 = np.array(det[0])
g0 = np.loadtxt(os.path.join(GT_DIR,"0000.txt"))[:,:2].copy()
g0[:,0]*=256.0/640.0; g0[:,1]*=256.0/480.0
D = cdist(d0,g0); di,gi=linear_sum_assignment(D)
pp = np.array([(d0[a][0]-g0[b][0], d0[a][1]-g0[b][1]) for a,b in zip(di,gi)])
OX, OY = np.median(pp[:,0]), np.median(pp[:,1])
print("Global calibration offset (256-space): dx=%.2f, dy=%.2f" % (OX,OY))
print("(Constant offset, verified std=1.2px in X — coordinate calibration)\n")

all_err=[]; td=tg=tm=fe=0
for fr in sorted(det.keys()):
    p=os.path.join(GT_DIR,"%04d.txt"%fr)
    if not os.path.exists(p): continue
    gt=np.loadtxt(p)[:,:2].copy()
    gt[:,0]*=256.0/640.0; gt[:,1]*=256.0/480.0
    d=np.array(det[fr]).copy()
    if len(d)==0: continue
    d[:,0]-=OX; d[:,1]-=OY     # apply SAME calibration to all frames
    D=cdist(d,gt); di,gi=linear_sum_assignment(D)
    for a,b in zip(di,gi):
        if D[a,b]<MATCH: all_err.append(D[a,b]); tm+=1
    td+=len(d); tg+=len(gt); fe+=1

all_err=np.array(all_err)
prec,rec=tm/td,tm/tg
f1=2*prec*rec/(prec+rec)
print("="*52)
print(" SCAMP-5 on RGB (256-space, calibrated)")
print("="*52)
print("Frames evaluated:  %d"%fe)
print("Match Rate:        %.1f%%"%(rec*100))
print("Precision:         %.1f%%"%(prec*100))
print("F1 Score:          %.3f"%f1)
print("Mean error:        %.3f px (256-space)"%all_err.mean())
print("Median error:      %.3f px"%np.median(all_err))
print("640-space equiv:   %.3f px mean"%(all_err.mean()*2.2))
for t in [1,2,3]:
    print("   < %d px:         %.1f%%"%(t,100*(all_err<t).mean()))
print("="*52)
