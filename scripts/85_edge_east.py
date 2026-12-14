"""Pairwise SIFT matches between neighbouring east 1950 sheets (their edges overlap / continue). Prints inliers per pair; saves work/east_pairs.json."""
import sys,json,itertools,numpy as np,cv2
SH=[75,76,78,79,80,81,82,83,88,89,90,91,92,93,95,96,97]
sift=cv2.SIFT_create(nfeatures=8000)
def feat(n):
    im=cv2.imread(f'scans/newport1950/newport1950_s{n:04d}.jpg',0)
    # paper-edge noise: ignore a 25px frame
    m=np.zeros_like(im); m[200:-260,80:-80]=255   # skip page furniture: stamps, scale bar, sheet number, margins
    return sift.detectAndCompute(im,m)
F={n:feat(n) for n in SH}
out={}
bf=cv2.BFMatcher()
for a,b in itertools.combinations(SH,2):
    (ka,da),(kb,db)=F[a],F[b]
    if da is None or db is None: continue
    mt=bf.knnMatch(db,da,k=2); g=[x[0] for x in mt if len(x)==2 and x[0].distance<0.72*x[1].distance]
    if len(g)<8: continue
    pb=np.float32([kb[x.queryIdx].pt for x in g]); pa=np.float32([ka[x.trainIdx].pt for x in g])
    M,inl=cv2.estimateAffinePartial2D(pb,pa,method=cv2.RANSAC,ransacReprojThreshold=10)
    if M is None: continue
    ni=int(inl.sum())
    Mt=np.hypot(M[0,2],M[1,2]); ident=abs(np.degrees(np.arctan2(M[1,0],M[0,0])))<3 and abs(np.hypot(M[0,0],M[1,0])-1)<.1 and Mt<120
    if ni>=12 and not ident:
        out[f'{a}-{b}']=dict(M=M.tolist(),inl=ni,pa=pa[inl.ravel()>0].tolist(),pb=pb[inl.ravel()>0].tolist())
        print(a,'<-',b,'inliers',ni,'scale %.2f rot %.1f'%(np.hypot(M[0,0],M[1,0]),np.degrees(np.arctan2(M[1,0],M[0,0]))),flush=True)
json.dump(out,open('work/east_pairs.json','w')); print(len(out),'pairs')
