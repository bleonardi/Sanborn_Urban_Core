"""Prototype: extract street corridors from a Sanborn sheet (low-ink bands) and correlate with TIGER lines over rotation/translation."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0,'scripts')
from georef_lib import *
S=load_streets('work/osm/ky_tiger.json')
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra','newport1910_georef_fit'):
    if os.path.exists(f'work/{f}.json'): G.update(json.load(open(f'work/{f}.json')))
L0=np.mean([np.array(G[str(n)]['A'])[:,:2] for n in (19,20,21,22,25,26,27,28)],axis=0)
def corridors(s):
    g=cv2.cvtColor(s,cv2.COLOR_BGR2GRAY); hsv=cv2.cvtColor(s,cv2.COLOR_BGR2HSV)
    ink=((g<120)|(hsv[...,1]>60)).astype(np.float32)
    ink=cv2.resize(ink,None,fx=1/8,fy=1/8,interpolation=cv2.INTER_AREA)   # ~1 m/px
    d=cv2.GaussianBlur(ink,(0,0),6); st=(d<np.percentile(d,28)).astype(np.uint8)
    st=cv2.morphologyEx(st,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); return st
def street_raster(x0,y1,W,H):
    im=np.zeros((H,W),np.uint8)
    for n,paths in S.items():
        for p in paths:
            pts=np.array([merc(*q) for q in p]); px=np.c_[(pts[:,0]-x0),(y1-pts[:,1])]
            cv2.polylines(im,[np.round(px).astype(np.int32)],False,255,14)
    return im
def run(n,cen,rots,win=80):
    path=f'scans/newport1910/newport1910_s{n:04d}.jpg'; s=cv2.imread(path); H0,W0=s.shape[:2]; st=corridors(s)*255
    res=[]
    for dth in rots:
        th=np.radians(dth); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); L=R@L0
        t=cen-L@np.array([W0/2,H0/2]); A0=np.c_[L,t]; mc=np.c_[np.array([[0,0],[W0,0],[W0,H0],[0,H0]],float),np.ones(4)]@A0.T
        PAD=win+30; x0=mc[:,0].min()-PAD; y1=mc[:,1].max()+PAD; W=int(mc[:,0].max()-x0+PAD); H=int(y1-mc[:,1].min()+PAD)
        M0=np.array([[1,0,-x0],[0,-1,y1]])@np.vstack([A0,[0,0,1]]); M0=M0.copy(); M0[:,:2]/=8*0+1
        # st is 1/8 sheet scale: scale pixel->st px
        Sc=np.array([[8,0,0],[0,8,0],[0,0,1]]); M1=(np.vstack([M0,[0,0,1]])@Sc)[:2]
        m=cv2.warpAffine(st,M1,(W,H),flags=cv2.INTER_NEAREST).astype(np.float32)/255
        ras=street_raster(x0,y1,W,H).astype(np.float32)/255
        ys,xs=np.where(m>0.5); ty0,ty1,tx0,tx1=ys.min()+30,ys.max()-30,xs.min()+30,xs.max()-30
        r=cv2.matchTemplate(ras,m[ty0:ty1,tx0:tx1],cv2.TM_CCORR_NORMED)
        yy,xx=np.mgrid[0:r.shape[0],0:r.shape[1]]; r=np.where((abs(yy-ty0)<=win)&(abs(xx-tx0)<=win),r,-1)
        mx=r.max(); res.append((float(mx),dth)); 
    return res
if __name__=='__main__':
    n=int(sys.argv[1]); cen=np.array(G[str(n)]['A'])@np.array([1633,1920,1.0]) if False else None
    A=np.array(G[str(n)]['A']); s=cv2.imread(f'scans/newport1910/newport1910_s{n:04d}.jpg'); H0,W0=s.shape[:2]; cen=A@np.array([W0/2,H0/2,1.0])
    rots=[int(x) for x in sys.argv[2].split(',')]; r=run(n,cen,range(*rots)); r.sort(reverse=True); print(n,[(round(a,3),b) for a,b in r[:6]])
