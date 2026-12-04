import numpy as np, cv2
d=np.genfromtxt('/home/priyanshu/scamp5_results/feats_pixels.csv',delimiter=',',skip_header=1,dtype=int)
frames=np.unique(d[:,0])
print("SCAMP frames:",len(frames),"range",frames.min(),"-",frames.max())

def cc(mask):
    n,_,st,ct=cv2.connectedComponentsWithStats(mask,8)
    return np.array([ct[i] for i in range(1,n) if st[i,4]>=2])

comp_counts=[]
for fr in frames:
    p=d[d[:,0]==fr]
    m=np.zeros((256,256),np.uint8); m[p[:,2],p[:,1]]=255
    comp_counts.append(len(cc(m)))
comp_counts=np.array(comp_counts)
print("Components/frame: mean %.1f  median %d  min %d  max %d"%(
    comp_counts.mean(),np.median(comp_counts),comp_counts.min(),comp_counts.max()))
print("Frames with full grid (>=60 comps): %d / %d (%.0f%%)"%(
    (comp_counts>=60).sum(),len(frames),100*(comp_counts>=60).mean()))
