"""Place the 1950 Newport sheets by registering each onto its 1910 twin (ORB + RANSAC similarity) and reusing the 1910 placement.
Writes work/newport1950_georef.json and overlay/newport1950/sNNNN.webp.  python scripts/81_place_1950.py"""
import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra','newport1910_georef_fit'): G.update({str(k):v for k,v in json.load(open(f'work/{f}.json')).items()})
os.makedirs('overlay/newport1950',exist_ok=True); orb=cv2.ORB_create(6000); sc=.5; out={}; REG={}
MASKED={1,44,71}   # sheets whose 1910 overlay has inset cut-outs: carry the cut-outs over
for n in range(1,75):
    k=str(n); p10=f'scans/newport1910/newport1910_s{n:04d}.jpg'; p50=f'scans/newport1950/newport1950_s{n:04d}.jpg'
    if k not in G or not os.path.exists(p10) or not os.path.exists(p50): print(n,'skip'); continue
    a=cv2.imread(p10,0); b=cv2.imread(p50,0); A10=np.array(G[k]['A'])
    A_=cv2.resize(a,None,fx=sc,fy=sc); B_=cv2.resize(b,None,fx=sc,fy=sc)
    ka,da=orb.detectAndCompute(A_,None); kb,db=orb.detectAndCompute(B_,None); M=None; ninl=0
    if da is not None and db is not None:
        mt=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True).match(db,da)
        if len(mt)>=12:
            M,inl=cv2.estimateAffinePartial2D(np.float32([kb[x.queryIdx].pt for x in mt]),np.float32([ka[x.trainIdx].pt for x in mt]),ransacReprojThreshold=6); ninl=int(inl.sum()) if M is not None else 0
    ok=M is not None and ninl>=80 and (.95<np.hypot(M[0,0],M[1,0])<1.03 or 1.9<np.hypot(M[0,0],M[1,0])<2.1) and abs(np.degrees(np.arctan2(M[1,0],M[0,0])))<2
    if ok: T=np.vstack([np.c_[M[:,:2],M[:,2]/sc],[0,0,1]])
    else:  # fall back: same footprint, scaled by image size
        T=np.array([[a.shape[1]/b.shape[1],0,0],[0,a.shape[0]/b.shape[0],0],[0,0,1]]); print(n,'UNREGISTERED inliers',ninl)
    A50=(np.vstack([A10,[0,0,1]])@T)[:2]; REG[k]=dict(inliers=ninl,ok=bool(ok))
    mask=()
    png=f'overlay/newport1950/s{n:04d}.png'; bnd=warp(p50,A50,png,mpp=0.3)
    im=cv2.imread(png,cv2.IMREAD_UNCHANGED)
    if n in MASKED:   # reuse the 1910 overlay's transparent inset regions, dilated so real edges aren't cut
        o10=cv2.imread(f'overlay/newport1910/s{n:04d}.webp',cv2.IMREAD_UNCHANGED); w0,s0,e0,n0=G[k]['bounds']; W,S,E,N=bnd
        a10=o10[...,3]; hh,ww=a10.shape; 
        ys,xs=np.mgrid[0:im.shape[0],0:im.shape[1]]; lon=W+(xs+.5)/im.shape[1]*(E-W); lat=N-(ys+.5)/im.shape[0]*(N-S)
        u=((lon-w0)/(e0-w0)*ww).astype(int); v=((n0-lat)/(n0-s0)*hh).astype(int); inb=(u>=0)&(u<ww)&(v>=0)&(v<hh)
        al=np.zeros(im.shape[:2],np.uint8); al[inb]=a10[v[inb],u[inb]]; al=cv2.dilate(al,np.ones((25,25),np.uint8))
        keep=al>0; im[...,3]=np.where(inb,np.where(keep,im[...,3],0),im[...,3])
    cv2.imwrite(f'overlay/newport1950/s{n:04d}.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(png)
    out[k]=dict(A=A50.tolist(),bounds=bnd,approx=G[k].get('approx',False),inliers=ninl,note='1950 twin of 1910 sheet; registered '+('(%d pts)'%ninl if ok else 'FALLBACK'))
    print(n,'ok' if ok else 'FALLBACK',ninl,flush=True)
json.dump(out,open('work/newport1950_georef.json','w')); print('placed',len(out))
