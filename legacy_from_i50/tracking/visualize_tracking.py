#!/usr/bin/env python3
"""
Visualize SCAMP-5 marker tracking:
  - Persistent-color dots (same color = same tracked marker)
  - Fading trajectory tails
  - Displacement arrows (anchor -> current)
  - Live status overlay (tracked/lost/frame)
Output: tracking_video.mp4
"""
import os, csv
import numpy as np
import cv2
from collections import defaultdict

TRK = "/home/priyanshu/scamp5_results/tracks_bw.csv"
# Frames source: your B/W video, extracted to PNGs
VIDEO = "/home/priyanshu/datasets/marker_scamp5/marker_dataset.mp4"
OUT = "/home/priyanshu/scamp5_results/tracking_video.mp4"
OFFSET_X = 8.0  # calibration (640-space ~ 20; here tracks are 640-space so use ~20)

# --- Load tracks (640-space) ---
frames = defaultdict(list)
with open(TRK) as f:
    for r in csv.DictReader(f):
        frames[int(r['frame'])].append({
            'id':int(r['track_id']),
            'x':float(r['col']), 'y':float(r['row']),
            'sx':float(r['shift_x']), 'sy':float(r['shift_y']),
            'status':int(r['status'])})

# --- Extract B/W frames from the source video ---
cap = cv2.VideoCapture(VIDEO)
src_frames=[]
while True:
    ok,fr=cap.read()
    if not ok: break
    src_frames.append(cv2.resize(fr,(640,480)))
cap.release()
print("Loaded %d source frames"%len(src_frames))

# --- Assign a stable color per track ID ---
def color_for(tid):
    np.random.seed(tid*97+13)
    return tuple(int(x) for x in np.random.randint(60,255,3))

# --- Trajectory history ---
history = defaultdict(list)  # id -> list of (x,y)
TAIL=15  # tail length in frames

# --- Video writer ---
fourcc=cv2.VideoWriter_fourcc(*'mp4v')
out=cv2.VideoWriter(OUT,fourcc,10,(640,480))

n_frames=min(len(src_frames),max(frames.keys())+1)
for fr in range(n_frames):
    img = src_frames[fr].copy() if fr<len(src_frames) else np.zeros((480,640,3),np.uint8)
    markers=frames.get(fr,[])
    tracked=sum(1 for m in markers if m['status']==0)
    coasting=sum(1 for m in markers if m['status']==1)

    for m in markers:
        x,y=int(m['x']),int(m['y'])
        col=color_for(m['id'])
        history[m['id']].append((x,y))
        if len(history[m['id']])>TAIL: history[m['id']].pop(0)

        # 1. Trajectory tail (fading)
        pts=history[m['id']]
        for i in range(1,len(pts)):
            alpha=i/len(pts)
            tc=tuple(int(c*alpha) for c in col)
            cv2.line(img,pts[i-1],pts[i],tc,1)

        # 2. Displacement arrow (anchor -> current)
        ax,ay=int(x-m['sx']),int(y-m['sy'])  # anchor = current - shift
        if abs(m['sx'])+abs(m['sy'])>2:
            cv2.arrowedLine(img,(ax,ay),(x,y),(0,255,255),1,tipLength=0.3)

        # 3. Marker dot (solid=tracked, hollow=coasting/lost)
        if m['status']==0:
            cv2.circle(img,(x,y),4,col,-1)         # solid = tracked
        else:
            cv2.circle(img,(x,y),5,(0,0,255),2)    # red hollow = coasting/lost

        # 4. ID label
        cv2.putText(img,str(m['id']),(x+5,y-5),
            cv2.FONT_HERSHEY_SIMPLEX,0.3,col,1)

    # 5. Status overlay
    cv2.rectangle(img,(0,0),(640,28),(0,0,0),-1)
    txt="Frame %d/%d | Tracked: %d | Lost/Coasting: %d | Total GT: 48"%(
        fr,n_frames-1,tracked,coasting)
    cv2.putText(img,txt,(6,19),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),1)

    out.write(img)

out.release()
print("Saved tracking video: %s"%OUT)
print("Play it to see markers tracked across frames!")
