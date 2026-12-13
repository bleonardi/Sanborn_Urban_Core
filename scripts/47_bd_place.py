import sys, os, json, re, numpy as np, cv2
sys.path.insert(0,'scripts')
from georef_lib import *
import importlib.util
sp=importlib.util.spec_from_file_location('a46','scripts/46_bd_anchor.py'); 
# reuse definitions without re-printing: exec top part
src46=open('scripts/46_bd_anchor.py').read().split("anch={}")[0]; ns={}; exec(src46,ns)
sp2=importlib.util.spec_from_file_location('t45','scripts/45_bd_fit.py')
LAB=ns['LAB']; L0=ns['L0']; PH0=ns['PH0']; sim_fit=ns['sim_fit']
A_=json.load(open('work/bd_anchors.json')); anch={int(k):dict(z=complex(*v['z']),t=complex(*v['t']),dth=v['dth']) for k,v in A_.items()}
W0,H0=3271,3839
for n,v in anch.items(): v['c']=v['z']*complex(W0/2,-H0/2)+v['t']
ks=sorted(anch); zk,tk,_=sim_fit([(LAB[n][0],LAB[n][1],anch[n]['c'].real,anch[n]['c'].imag) for n in ks])
def rot_at(x): return float(np.interp(x,[882,1160],[-85.0,-41.2]))
def Amat(z,t): return np.array([[z.real,z.imag,t.real],[z.imag,-z.real,t.imag]])
t43=importlib.util.module_from_spec(importlib.util.spec_from_file_location('t43','scripts/43_street_extract_test.py')); importlib.util.spec_from_file_location('t43','scripts/43_street_extract_test.py').loader.exec_module(t43)
FIT=json.load(open('work/newport1910_georef_fit.json')) if os.path.exists('work/newport1910_georef_fit.json') else {}
ids=[44,45,46,47,49,50,51,52,53,55,56,57,58,59,60,61,62,63,64,65,66,68,69,70,71,72,73,74]
def save(n,A,approx,note):
    path=f'scans/newport1910/newport1910_s{n:04d}.jpg'; b=warp(path,A,f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
    im=cv2.imread(f'overlay/newport1910/s{n:04d}.png',cv2.IMREAD_UNCHANGED); cv2.imwrite(f'overlay/newport1910/s{n:04d}.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(f'overlay/newport1910/s{n:04d}.png')
    FIT[str(n)]=dict(A=A.tolist(),score=0.0,bounds=b,approx=approx,note=note); json.dump(FIT,open('work/newport1910_georef_fit.json','w'))
for n in ids:
    s=cv2.imread(f'scans/newport1910/newport1910_s{n:04d}.jpg'); H,W=s.shape[:2]
    if n in anch:
        A=Amat(anch[n]['z'],anch[n]['t']); save(n,A,False,'anchor: street-name GCPs'); print(n,'anchor',flush=True); continue
    c=zk*complex(LAB[n][0],-LAB[n][1])+tk; d=rot_at(LAB[n][0]); th=np.radians(d); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); L=R@L0
    tt=np.array([c.real,c.imag])-L@np.array([W/2,H/2]); A0=np.c_[L,tt]
    # refine: small translation search by street corridors (+-40 m), rotation fixed
    st=t43.corridors(s)*255; cen=np.array([c.real,c.imag]); best=None
    for dd in (0,):
        th2=np.radians(d+dd); R2=np.array([[np.cos(th2),-np.sin(th2)],[np.sin(th2),np.cos(th2)]]); L2=R2@L0
        t2=cen-L2@np.array([W/2,H/2]); A2=np.c_[L2,t2]; mc=np.c_[np.array([[0,0],[W,0],[W,H],[0,H]],float),np.ones(4)]@A2.T
        PAD=70; x0=mc[:,0].min()-PAD; y1=mc[:,1].max()+PAD; WW=int(mc[:,0].max()-x0+PAD); HH=int(y1-mc[:,1].min()+PAD)
        M0=np.array([[1,0,-x0],[0,-1,y1]])@np.vstack([A2,[0,0,1]]); M1=(np.vstack([M0,[0,0,1]])@np.diag([8.0,8.0,1.0]))[:2]
        m=cv2.warpAffine(st,M1,(WW,HH),flags=cv2.INTER_NEAREST).astype(np.float32)/255; ras=t43.street_raster(x0,y1,WW,HH).astype(np.float32)/255
        ys,xs=np.where(m>0.5)
        if len(ys)<200: continue
        ty0,ty1,tx0,tx1=ys.min()+30,ys.max()-30,xs.min()+30,xs.max()-30
        res=cv2.matchTemplate(ras,m[ty0:ty1,tx0:tx1],cv2.TM_CCORR_NORMED); yy,xx=np.mgrid[0:res.shape[0],0:res.shape[1]]
        base=float(res[ty0,tx0]); rr=np.where((abs(yy-ty0)<=0)&(abs(xx-tx0)<=0),res,-1); mx=float(rr.max()); ml=np.unravel_index(rr.argmax(),rr.shape)
        if best is None or mx>best[0]: best=(mx,dd,int(ml[1]-tx0),int(ml[0]-ty0),A2,base)
    mx,dd,dx,dy,A2,base=best; An=A2.copy(); An[0,2]+=dx; An[1,2]-=dy
    save(n,An,True,f'key-map prior, rot {d+dd:.0f}, street shift {dx},{dy}'); print(n,'prior rot',round(d+dd),'score base',round(base,3),'->',round(mx,3),'shift',dx,dy,flush=True)
