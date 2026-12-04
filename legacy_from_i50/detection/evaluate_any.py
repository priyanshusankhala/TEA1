#!/usr/bin/env python3
"""Universal evaluator with AUTO coordinate-space detection."""
import os, csv, sys
import numpy as np
from collections import defaultdict
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

DET = sys.argv[1]
LABEL = sys.argv[2] if len(sys.argv)>2 else "method"
GT_DIR = "/home/priyanshu/datasets/marker_markerless/Marker-Markerless-Transition/dataset/marker_shift/"
MATCH = 5.0

# First pass: detect coordinate space
raw = defaultdict(list)
maxc = 0
with open(DET) as f:
    for row in csv.DictReader(f):
        if row.get('col') and row.get('row'):
            fr=int(row['frame'])
            c,r=float(row['col']),float(row['row'])
            raw[fr].append((c,r))
            maxc=max(maxc,c,r)

# Auto-detect coordinate space
if maxc < 260:
    SX, SY = 1.0, 1.0
    space = "256-space (no rescale)"
else:
    SX, SY = 256.0/640.0, 256.0/480.0
    space = "640-space (rescaled to 256)"

det = defaultdict(list)
for fr, pts in raw.items():
    for c,r in pts:
        det[fr].append((c*SX, r*SY))

# Single global offset from frame 0
d0=np.array(det[0])
g0=np.loadtxt(os.path.join(GT_DIR,"0000.txt"))[:,:2].copy()
g0[:,0]*=256.0/640.0; g0[:,1]*=256.0/480.0
D=cdist(d0,g0); di,gi=linear_sum_assignment(D)
pp=np.array([(d0[a][0]-g0[b][0],d0[a][1]-g0[b][1]) for a,b in zip(di,gi)])
OX,OY=np.median(pp[:,0]),np.median(pp[:,1])

all_err=[]; td=tg=tm=0
per_frame_matchrate=[]; counts=[]
for fr in sorted(det.keys()):
    p=os.path.join(GT_DIR,"%04d.txt"%fr)
    if not os.path.exists(p): continue
    gt=np.loadtxt(p)[:,:2].copy()
    gt[:,0]*=256.0/640.0; gt[:,1]*=256.0/480.0
    d=np.array(det[fr]).copy(); counts.append(len(d))
    if len(d)==0:
        per_frame_matchrate.append(0.0); continue
    d[:,0]-=OX; d[:,1]-=OY
    D=cdist(d,gt); di,gi=linear_sum_assignment(D)
    fm=0
    for a,b in zip(di,gi):
        if D[a,b]<MATCH: all_err.append(D[a,b]); tm+=1; fm+=1
    td+=len(d); tg+=len(gt)
    per_frame_matchrate.append(fm/len(gt))

all_err=np.array(all_err)
prec,rec=tm/td,tm/tg
f1=2*prec*rec/(prec+rec)

print("="*52)
print(" %s" % LABEL)
print("="*52)
print("Detected input:     %s" % space)
print("Offset calibration: dx=%.2f, dy=%.2f" % (OX,OY))
print("Avg markers/frame:  %.1f" % np.mean(counts))
print("Match Rate:         %.1f%%" % (rec*100))
print("Precision:          %.1f%%" % (prec*100))
print("F1 Score:           %.3f" % f1)
print("Mean error:         %.3f px (256)" % all_err.mean())
print("Median error:       %.3f px" % np.median(all_err))
for t in [1,2,3]:
    print("   < %d px:          %.1f%%" % (t,100*(all_err<t).mean()))
print("="*52)

np.save('/tmp/%s_matchrate.npy' % LABEL.replace(' ','_'), np.array(per_frame_matchrate))
np.save('/tmp/%s_errors.npy' % LABEL.replace(' ','_'), all_err)
