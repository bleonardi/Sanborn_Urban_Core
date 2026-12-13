"""Bellevue/Dayton sheets: orientation differs from Newport (Bellevue ~ -90 deg, Dayton ~ -41 deg relative to the Newport sheets).
Per sheet: coarse search over candidate rotations with a large translation window (key-map prior is ~200 m off), then fine rotation refine."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0,'scripts')
from georef_lib import *
import importlib.util
sp=importlib.util.spec_from_file_location('t43','scripts/43_street_extract_test.py'); t=importlib.util.module_from_spec(sp); sp.loader.exec_module(t)
G=t.G
FIT=json.load(open('work/newport1910_georef_fit.json')) if os.path.exists('work/newport1910_georef_fit.json') else {}
L0=t.L0; ids=[int(a) for a in sys.argv[1:]]
def best_for(st,cen,W0,H0,rots,win):
    best=None
    for d in rots:
        th=np.radians(d); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); L=R@L0
        tt=cen-L@np.array([W0/2,H0/2]); A0=np.c_[L,tt]; mc=np.c_[np.array([[0,0],[W0,0],[W0,H0],[0,H0]],float),np.ones(4)]@A0.T
        PAD=win+30; x0=mc[:,0].min()-PAD; y1=mc[:,1].max()+PAD; W=int(mc[:,0].max()-x0+PAD); H=int(y1-mc[:,1].min()+PAD)
        M0=np.array([[1,0,-x0],[0,-1,y1]])@np.vstack([A0,[0,0,1]]); M1=(np.vstack([M0,[0,0,1]])@np.diag([8.0,8.0,1.0]))[:2]
        m=cv2.warpAffine(st,M1,(W,H),flags=cv2.INTER_NEAREST).astype(np.float32)/255; ras=t.street_raster(x0,y1,W,H).astype(np.float32)/255
        ys,xs=np.where(m>0.5)
        if len(ys)<200: continue
        ty0,ty1,tx0,tx1=ys.min()+30,ys.max()-30,xs.min()+30,xs.max()-30
        res=cv2.matchTemplate(ras,m[ty0:ty1,tx0:tx1],cv2.TM_CCORR_NORMED); yy,xx=np.mgrid[0:res.shape[0],0:res.shape[1]]
        rr=np.where((abs(yy-ty0)<=win)&(abs(xx-tx0)<=win),res,-1); mx=float(rr.max()); ml=np.unravel_index(rr.argmax(),rr.shape)
        if best is None or mx>best[0]: best=(mx,d,int(ml[1]-tx0),int(ml[0]-ty0),A0)
    return best
for n in ids:
    path=f'scans/newport1910/newport1910_s{n:04d}.jpg'; s=cv2.imread(path); H0,W0=s.shape[:2]; A=np.array(G[str(n)]['A']); cen=A@np.array([W0/2,H0/2,1.0]); st=t.corridors(s)*255
    b1=best_for(st,cen,W0,H0,(-90,-41,0,49),260); mx,d,dx,dy,A0=b1
    cen2=cen+np.array([dx,-dy]); b2=best_for(st,cen2,W0,H0,range(d-8,d+9,2),25); mx2,d2,dx2,dy2,A2=b2
    An=A2.copy(); An[0,2]+=dx2; An[1,2]-=dy2
    b=warp(path,An,f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
    im=cv2.imread(f'overlay/newport1910/s{n:04d}.png',cv2.IMREAD_UNCHANGED); cv2.imwrite(f'overlay/newport1910/s{n:04d}.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(f'overlay/newport1910/s{n:04d}.png')
    FIT[str(n)]=dict(A=An.tolist(),score=mx2,bounds=b,approx=True,street_fit=True,coarse_rot=d,fine_rot=d2)
    json.dump(FIT,open('work/newport1910_georef_fit.json','w'))
    print(n,'coarse',d,round(mx,3),'shift',dx,dy,'| fine',d2,round(mx2,3),flush=True)
