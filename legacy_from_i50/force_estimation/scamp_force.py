import numpy as np, glob, os, re
from collections import defaultdict
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

CSV='/home/priyanshu/scamp5_results/feats_pixels_CLEAN129.csv'
if not os.path.exists(CSV): CSV='/home/priyanshu/scamp5_results/feats_pixels.csv'
d=np.genfromtxt(CSV,delimiter=',',skip_header=1,dtype=float)
d=d[d[:,0]<129]                       # frame,x,y  (clean aligned frames)
print("SCAMP rows:",len(d),"frames:",len(np.unique(d[:,0])))

# --- 1. build 64-node reference from SCAMP points (median per cluster ~ rest) ---
allp=d[:,1:3]
c=defaultdict(list)
for x,y in allp: c[(round(x/10),round(y/10))].append((x,y))
REF=np.array([np.mean(v,0) for v in sorted(c.values(),key=len,reverse=True)[:64]])
print("reference nodes:",len(REF))

# --- 2. per-frame 128-D displacement from SCAMP centroids ---
def vec(pts):
    if len(pts)<20: return None
    v=np.zeros(128)
    for i,r in enumerate(REF):
        dd=np.hypot(pts[:,0]-r[0],pts[:,1]-r[1]); j=dd.argmin()
        if dd[j]<12: v[2*i]=pts[j,0]-r[0]; v[2*i+1]=pts[j,1]-r[1]
    return v if np.count_nonzero(v)>=30 else None   # relaxed gate for small set

# --- 3. labels: frames 0-128 = first 129 sorted contact test files ---
fl=[f for f in glob.glob('/home/priyanshu/Downloads/v24_labels_24_32/test/*.npy')
    if 'nocontact' not in os.path.basename(f).lower() and 'gel_5' not in f.lower()]
key=lambda f:tuple(map(int,re.findall(r'\d+',os.path.basename(f)))) or (10**18,)
fs=sorted(fl,key=key)

X,Y=[],[]
for fr in sorted(np.unique(d[:,0]).astype(int)):
    if fr>=len(fs): break
    v=vec(d[d[:,0]==fr][:,1:3])
    if v is None: continue
    o=np.load(fs[fr],allow_pickle=True).item()
    X.append(v); Y.append([o['f_x'],o['f_y'],o['f_z']])
X=np.array(X); Y=np.array(Y)
print("usable samples:",len(X))

# --- 4. 5-fold CV RandomForest per axis ---
kf=KFold(5,shuffle=True,random_state=42)
print("\naxis  R2(cv)   MAE(N)   RMSE(N)")
for j,a in enumerate(['Fx','Fy','Fz']):
    r2s,maes,rmses=[],[],[]
    for tr,te in kf.split(X):
        m=RandomForestRegressor(250,random_state=42,n_jobs=-1).fit(X[tr],Y[tr,j])
        p=m.predict(X[te])
        r2s.append(r2_score(Y[te,j],p))
        maes.append(mean_absolute_error(Y[te,j],p))
        rmses.append(np.sqrt(mean_squared_error(Y[te,j],p)))
    print("%s  %+.3f   %6.3f   %6.3f"%(a,np.mean(r2s),np.mean(maes),np.mean(rmses)))
