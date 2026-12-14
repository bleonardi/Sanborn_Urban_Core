"""Align neighbouring 1950 Newport sheets using the content duplicated in their overlap strips (same buildings drawn on both).
python scripts/97_overlap_align_1950.py 7 17 23 29 [--apply]"""
import sys,json,os,itertools,shutil,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import warp
G5=json.load(open('work/newport1950_georef.json')); ids=[a for a in sys.argv[1:] if a.isdigit()]
sift=cv2.SIFT_create(nfeatures=15000); sc=0.5
def dims(k): im=cv2.imread(f'scans/newport1950/newport1950_s{int(k):04d}.jpg',0); return im
IM={k:dims(k) for k in ids}; A={k:np.array(G5[k]['A']) for k in ids}
def quad(k): h,w=IM[k].shape; return (A[k]@np.c_[np.array([[0,0],[w,0],[w,h],[0,h]],float),np.ones(4)].T).T
def mask_in(k,other,pad=40):
    """pixels of sheet k whose world position lies inside sheet `other` (padded)"""
    h,w=IM[k].shape; Ai=np.linalg.inv(np.vstack([A[other],[0,0,1]])); 
    ys,xs=np.mgrid[0:h:8,0:w:8]; P=np.c_[xs.ravel(),ys.ravel(),np.ones(xs.size)]; W=(A[k]@P.T).T; Q=(Ai@np.c_[W,np.ones(len(W))].T).T[:,:2]
    ho,wo=IM[other].shape; ok=(Q[:,0]>-pad)&(Q[:,0]<wo+pad)&(Q[:,1]>-pad)&(Q[:,1]<ho+pad)
    m=np.zeros((h//8+1,w//8+1),np.uint8); m[ys.ravel()[ok]//8,xs.ravel()[ok]//8]=255; m=cv2.resize(m,(w,h),interpolation=cv2.INTER_NEAREST); return m
feat={}
def F(k,other):
    m=cv2.resize(mask_in(k,other),None,fx=sc,fy=sc,interpolation=cv2.INTER_NEAREST); m[:int(150*sc)]=0; m[-int(150*sc):]=0
    return sift.detectAndCompute(cv2.resize(IM[k],None,fx=sc,fy=sc),m)
C=[]   # (a,b,pa,pb) world-consistent correspondences: px of a, px of b
for a,b in itertools.combinations(ids,2):
    if np.hypot(*(quad(a).mean(0)-quad(b).mean(0)))>1500: continue
    ka,da=F(a,b); kb,db=F(b,a)
    if da is None or db is None or len(ka)<20 or len(kb)<20: continue
    mt=cv2.BFMatcher().knnMatch(db,da,k=2); g=[x[0] for x in mt if len(x)==2 and x[0].distance<0.75*x[1].distance]
    if len(g)<8: continue
    pb=np.float32([kb[x.queryIdx].pt for x in g])/sc; pa=np.float32([ka[x.trainIdx].pt for x in g])/sc
    wa=(A[a]@np.c_[pa,np.ones(len(pa))].T).T; wb=(A[b]@np.c_[pb,np.ones(len(pb))].T).T; d=wb-wa
    # real duplicates should already sit within ~120 m of each other; RANSAC-style: keep pairs near the median offset
    med=np.median(d,axis=0); keep=np.hypot(*(d-med).T)<6
    print(f'{a}-{b}: {len(g)} matches, {int(keep.sum())} consistent, current offset median ({med[0]:.0f},{med[1]:.0f}) m = {np.hypot(*med):.0f} m',flush=True)
    if keep.sum()>=8 and np.hypot(*med)<200: C.append((a,b,pa[keep],pb[keep]))
json.dump([(a,b,pa.tolist(),pb.tolist()) for a,b,pa,pb in C],open('work/overlap_pairs_1950.json','w'))
# joint rigid solve: per sheet (dtheta deg about centre, dx, dy); prior keeps the chain's mean pose
n=len(ids); ix={k:i for i,k in enumerate(ids)}
def cen(k): h,w=IM[k].shape; return A[k]@np.r_[w/2,h/2,1]
rows=[];rhs=[]
for a,b,pa,pb in C:
    for p,q in zip(pa,pb):
        wa=A[a]@np.r_[p,1]; wb=A[b]@np.r_[q,1]
        r=np.zeros((2,3*n))
        for k,w_,s in ((a,wa,-1),(b,wb,1)):
            c=cen(k); J=np.array([-(w_-c)[1],(w_-c)[0]])*np.pi/180; i=3*ix[k]; r[:,i]+=s*J; r[0,i+1]+=s; r[1,i+2]+=s
        rows.append(r); rhs.append(-(wb-wa)*1.0)
R=np.vstack(rows); y=np.concatenate(rhs)
pri=[];
for j in range(3*n):
    r=np.zeros(3*n); r[j]=0.02 if j%3==0 else 0.003; pri.append(r)
x=np.linalg.lstsq(np.vstack([R,np.array(pri)]),np.r_[y,np.zeros(3*n)],rcond=None)[0]
print('overlap mismatch rms before %.1f m -> after %.1f m'%(np.sqrt(np.mean(y**2)),np.sqrt(np.mean((R@x-y)**2))))
new={}
for k in ids:
    th,dx,dy=x[3*ix[k]:3*ix[k]+3]; print(f'sheet {k}: rot {th:+.2f} deg, shift ({dx:+.0f},{dy:+.0f}) m'); new[k]=(th,dx,dy)
json.dump(new,open('work/overlap_fix_1950.json','w'))
if '--apply' in sys.argv:
    shutil.copy('work/newport1950_georef.json','work/newport1950_georef.bak20.json')
    G=json.load(open('work/newport1950_georef.json'))
    def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    E={}
    for k,(th,dx,dy) in new.items():
        h,w=IM[k].shape; c=np.array([w/2,h/2]); L=rotm(th)@A[k][:,:2]; c0=A[k]@np.r_[c,1]+[dx,dy]; An=np.c_[L,c0-L@c]
        png=f'overlay/newport1950/s{int(k):04d}.png'; b=warp(f'scans/newport1950/newport1950_s{int(k):04d}.jpg',An,png,mpp=0.3)
        cv2.imwrite(f'overlay/newport1950/s{int(k):04d}.webp',cv2.imread(png,cv2.IMREAD_UNCHANGED),[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(png)
        G[k].update(A=An.tolist(),bounds=b)
        for d in ('mid','lo','clean','clean/mid','clean/lo'):
            f=f'overlay/newport1950/{d}/s{int(k):04d}.webp'
            if os.path.exists(f): os.remove(f)
    json.dump(G,open('work/newport1950_georef.json','w')); print('applied')
