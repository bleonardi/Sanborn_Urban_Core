"""Conservative street-corridor refinement of every Newport 1910 sheet. Base = current placement (+ user review). Tries small rotations/shifts;
applies a change only if the street-corridor score improves a lot. Sheets the user hand-edited are never changed. Writes work/newport1910_georef_fit.json + work/street_fit_report.json"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0,'scripts')
from georef_lib import *
import importlib.util
sp=importlib.util.spec_from_file_location('t43','scripts/43_street_extract_test.py'); t=importlib.util.module_from_spec(sp); sp.loader.exec_module(t)
G=t.G; S=t.S
try: RV=json.load(open('work/georef_review.json'))
except Exception: RV={}
FIT=json.load(open('work/newport1910_georef_fit.json')) if os.path.exists('work/newport1910_georef_fit.json') else {}
G.update(FIT)
ROTS=tuple(int(x) for x in os.environ.get('ROTS','-6,-3,0,3,6').split(',')); WIN=int(os.environ.get('WIN','45')); GAIN=float(os.environ.get('GAIN','0.05')); MINSC=float(os.environ.get('MINSC','0.33'))
ids=[int(k) for k in sorted(G,key=int)] if len(sys.argv)<2 else [int(a) for a in sys.argv[1:]]
report={}
for n in ids:
    A=np.array(G[str(n)]['A']); path=f'scans/newport1910/newport1910_s{n:04d}.jpg'; s=cv2.imread(path); H0,W0=s.shape[:2]
    r=RV.get(str(n),{}); hand=bool(r.get('dx') or r.get('dy') or r.get('rot'))
    cen=A@np.array([W0/2,H0/2,1.0]); Lb=A[:,:2]; st=t.corridors(s)*255
    best=None; base_sc=None
    for d in ROTS:
        th=np.radians(d); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); L=R@Lb
        tt=cen-L@np.array([W0/2,H0/2]); A0=np.c_[L,tt]; mc=np.c_[np.array([[0,0],[W0,0],[W0,H0],[0,H0]],float),np.ones(4)]@A0.T
        PAD=WIN+30; x0=mc[:,0].min()-PAD; y1=mc[:,1].max()+PAD; W=int(mc[:,0].max()-x0+PAD); H=int(y1-mc[:,1].min()+PAD)
        M0=np.array([[1,0,-x0],[0,-1,y1]])@np.vstack([A0,[0,0,1]]); Sc=np.diag([8.0,8.0,1.0]); M1=(np.vstack([M0,[0,0,1]])@Sc)[:2]
        m=cv2.warpAffine(st,M1,(W,H),flags=cv2.INTER_NEAREST).astype(np.float32)/255
        ras=t.street_raster(x0,y1,W,H).astype(np.float32)/255
        ys,xs=np.where(m>0.5)
        if len(ys)<200: continue
        ty0,ty1,tx0,tx1=ys.min()+30,ys.max()-30,xs.min()+30,xs.max()-30
        res=cv2.matchTemplate(ras,m[ty0:ty1,tx0:tx1],cv2.TM_CCORR_NORMED)
        if d==0: base_sc=float(res[ty0,tx0])
        yy,xx=np.mgrid[0:res.shape[0],0:res.shape[1]]; rr=np.where((abs(yy-ty0)<=WIN)&(abs(xx-tx0)<=WIN),res,-1)
        mx,ml=float(rr.max()),np.unravel_index(rr.argmax(),rr.shape)
        if best is None or mx>best[0]: best=(mx,d,int(ml[1]-tx0),int(ml[0]-ty0),A0)
    if best is None or base_sc is None: print(n,'skip',flush=True); continue
    mx,d,dx,dy,A0=best; apply=(mx-base_sc>=GAIN and mx>=MINSC and not hand)
    report[n]=dict(base=round(base_sc,3),best=round(mx,3),drot=d,dx=dx,dy=dy,applied=bool(apply),hand=hand)
    print(n,report[n],flush=True)
    if apply:
        An=A0.copy(); An[0,2]+=dx; An[1,2]-=dy; b=warp(path,An,f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
        FIT[str(n)]=dict(A=An.tolist(),score=mx,bounds=b,approx=False,street_fit=True)
        im=cv2.imread(f'overlay/newport1910/s{n:04d}.png',cv2.IMREAD_UNCHANGED); cv2.imwrite(f'overlay/newport1910/s{n:04d}.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(f'overlay/newport1910/s{n:04d}.png')
        json.dump(FIT,open('work/newport1910_georef_fit.json','w'))
    json.dump(report,open(os.environ.get('REPORT','work/street_fit_report.json'),'w'),indent=1)
