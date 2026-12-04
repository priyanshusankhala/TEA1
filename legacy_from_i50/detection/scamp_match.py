import numpy as np, cv2, glob, os, re
d=np.genfromtxt('/home/priyanshu/scamp5_results/feats_pixels.csv',delimiter=',',skip_header=1,dtype=int)
# source files in SAME numeric-sort order used to build the SCAMP video
fl=[f for f in glob.glob('/home/priyanshu/Downloads/v24_labels_24_32/test/*.npy')
    if 'nocontact' not in os.path.basename(f).lower() and 'gel_5' not in f.lower()]
key=lambda f:tuple(map(int,re.findall(r'\d+',os.path.basename(f)))) or (10**18,)
fs=sorted(fl,key=key)

def cc(mask):
    n,_,st,ct=cv2.connectedComponentsWithStats(mask,8)
    return np.array([ct[i] for i in range(1,n) if st[i,4]>=2])

def opencv_from_npy(idx):
    o=np.load(fs[idx],allow_pickle=True).item()
    g=cv2.cvtColor(o['gs_img'],cv2.COLOR_RGB2GRAY)
    g=cv2.resize(g,(256,192),cv2.INTER_AREA)
    c=np.zeros((256,256),np.uint8); c[32:224,:]=g
    bg=cv2.GaussianBlur(c,(21,21),0); th=cv2.subtract(bg,c)
    _,m=cv2.threshold(th,15,255,cv2.THRESH_BINARY); m[:40]=0; m[216:]=0
    return cc(m)

tot=0; matched=0; errs=[]
for fr in np.unique(d[:,0]):
    if fr>=len(fs): break
    p=d[d[:,0]==fr]
    sm=np.zeros((256,256),np.uint8); sm[p[:,2],p[:,1]]=255
    S=cc(sm); C=opencv_from_npy(int(fr))
    if len(S)<5 or len(C)<5: continue
    best=(0,0,1e9)
    for dx in range(-10,11,2):
        for dy in range(-10,11,2):
            e=sum(np.sqrt(((C-(s+[dx,dy]))**2).sum(1)).min() for s in S)
            if e<best[2]: best=(dx,dy,e)
    dx,dy,_=best; tot+=len(S)
    for s in S:
        dd=np.sqrt(((C-(s+[dx,dy]))**2).sum(1))
        if dd.min()<=4: matched+=1; errs.append(dd.min())
errs=np.array(errs)
print("RAW-component MATCH (the 75%% methodology, aligned via .npy):")
print("  %d/%d = %.0f%%  | localization mean=%.2fpx median=%.2fpx"%(
    matched,tot,100*matched/tot,errs.mean(),np.median(errs)))
