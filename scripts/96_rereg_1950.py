"""Re-register 1950 Newport sheets to their 1910 twins with SIFT + full affine at 0.5x (tighter than the ORB similarity in 81). Reports change in world position; --apply writes new A into work/newport1950_georef.json for the listed sheets (original masks/overlays regenerated for sheets without insets).
python scripts/96_rereg_1950.py 7 17 23 29 [--apply]"""
import sys,json,os,numpy as np,cv2
sys.path.insert(0,'scripts')
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra','newport1910_georef_fit'): G.update({str(k):v for k,v in json.load(open(f'work/{f}.json')).items()})
G5=json.load(open('work/newport1950_georef.json')); sift=cv2.SIFT_create(nfeatures=15000); sc=0.5
ids=[a for a in sys.argv[1:] if a.isdigit()]; res={}
for k in ids:
    n=int(k); a=cv2.imread(f'scans/newport1910/newport1910_s{n:04d}.jpg',0); b=cv2.imread(f'scans/newport1950/newport1950_s{n:04d}.jpg',0)
    A_=cv2.resize(a,None,fx=sc,fy=sc); B_=cv2.resize(b,None,fx=sc,fy=sc)
    ka,da=sift.detectAndCompute(A_,None); kb,db=sift.detectAndCompute(B_,None)
    mt=cv2.BFMatcher().knnMatch(db,da,k=2); g=[x[0] for x in mt if len(x)==2 and x[0].distance<0.7*x[1].distance]
    pb=np.float32([kb[x.queryIdx].pt for x in g])/sc; pa=np.float32([ka[x.trainIdx].pt for x in g])/sc
    M,inl=cv2.estimateAffine2D(pb,pa,method=cv2.RANSAC,ransacReprojThreshold=3,maxIters=5000); inl=inl.ravel()>0
    U,sv,Vt=np.linalg.svd(M[:,:2]); rms=np.sqrt(np.mean(np.sum((pb[inl]@M[:,:2].T+M[:,2]-pa[inl])**2,1)))
    T=np.vstack([M,[0,0,1]]); A10=np.array(G[k]['A']); A50n=(np.vstack([A10,[0,0,1]])@T)[:2]; A50o=np.array(G5[k]['A'])
    h,w=b.shape; pts=np.array([[0,0,1],[w,0,1],[0,h,1],[w,h,1],[w/2,h/2,1]],float); d=[np.hypot(*(A50n@p-A50o@p)) for p in pts]
    print(f'{k}: inliers {int(inl.sum())}/{len(g)}  rms {rms:.1f}px  singular values {sv[0]:.4f},{sv[1]:.4f} (anisotropy {100*(sv[0]/sv[1]-1):.2f}%)  world shift vs current: centre {d[4]:.0f} m, corners max {max(d):.0f} m')
    res[k]=A50n.tolist()
json.dump(res,open('work/rereg_1950.json','w'))
