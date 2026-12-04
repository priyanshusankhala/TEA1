#!/usr/bin/env python3
"""DIP-style RGB tracking viz WITH marker ID numbers displayed."""
import os, csv
import numpy as np
import cv2
from collections import defaultdict

TRK="/home/priyanshu/scamp5_results/tracks_rgb.csv"
VIDEO="/home/priyanshu/datasets/marker_markerless/rgb_gray_256.mp4"
OUT="/home/priyanshu/scamp5_results/tracking_rgb.mp4"
W,H=640,480
MAX_TRAIL=12
MAX_SEG_LEN=40
SHOW_IDS=True          # <-- toggle ID labels on/off

def color_for(tid):
    pal=[(255,80,80),(80,255,80),(80,80,255),(255,255,80),(255,80,255),
         (80,255,255),(255,160,60),(160,60,255),(60,255,160),(255,60,160)]
    return pal[tid%len(pal)]

frames=defaultdict(list)
with open(TRK) as f:
    for r in csv.DictReader(f):
        if r.get('col'):
            frames[int(r['frame'])].append({
                'id':int(r['track_id']),'x':float(r['col']),'y':float(r['row']),
                'status':int(r.get('status',0))})

cap=cv2.VideoCapture(VIDEO); src=[]
while True:
    ok,fr=cap.read()
    if not ok: break
    src.append(cv2.resize(fr,(W,H)))
cap.release()
print("Loaded %d RGB source frames"%len(src))

history=defaultdict(list)
fourcc=cv2.VideoWriter_fourcc(*'mp4v')
out=cv2.VideoWriter(OUT,fourcc,10,(W,H))

n=min(len(src),max(frames.keys())+1) if frames else len(src)
for fr in range(n):
    img=src[fr].copy() if fr<len(src) else np.zeros((H,W,3),np.uint8)
    markers=frames.get(fr,[])
    nt=sum(1 for m in markers if m['status']==0)
    ncoast=sum(1 for m in markers if m['status']==1)
    nlost=sum(1 for m in markers if m['status']==2)

    for m in markers:
        x,y=int(m['x']),int(m['y']); col=color_for(m['id'])
        history[m['id']].append((x,y))
        if len(history[m['id']])>MAX_TRAIL: history[m['id']].pop(0)
        pts=history[m['id']]

        # Trail (skip wild jumps)
        for i in range(1,len(pts)):
            seg=np.hypot(pts[i][0]-pts[i-1][0],pts[i][1]-pts[i-1][1])
            if seg>MAX_SEG_LEN: continue
            th=max(1,min(3,i*3//len(pts)))
            cv2.line(img,pts[i-1],pts[i],col,th,cv2.LINE_AA)

        # Dot
        if m['status']==0:
            cv2.circle(img,(x,y),5,col,-1,cv2.LINE_AA)
            cv2.circle(img,(x,y),5,(255,255,255),1,cv2.LINE_AA)
        elif m['status']==1:
            cv2.circle(img,(x,y),7,(0,165,255),2,cv2.LINE_AA)
        else:
            cv2.drawMarker(img,(x,y),(0,0,255),cv2.MARKER_TILTED_CROSS,10,2)

        # === MARKER ID NUMBER (the new part) ===
        if SHOW_IDS:
            label=str(m['id'])
            # black outline for readability, then colored text
            cv2.putText(img,label,(x+6,y-6),cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,(0,0,0),2,cv2.LINE_AA)          # outline
            cv2.putText(img,label,(x+6,y-6),cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,(255,255,255),1,cv2.LINE_AA)    # white text

    # Status bar
    cv2.rectangle(img,(0,0),(W,32),(0,0,0),-1)
    cv2.putText(img,"RGB | Frame %d | TRACKED:%d PREDICTED:%d LOST:%d /48"%(
        fr,nt,ncoast,nlost),(8,21),cv2.FONT_HERSHEY_SIMPLEX,0.42,(0,255,0),1,cv2.LINE_AA)
    out.write(img)

out.release()
print("Saved with ID labels: %s"%OUT)
