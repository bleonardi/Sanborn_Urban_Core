"""Georeference Newport 1910 sheets 29-41 (south of the key map): linear part + grid steps from placed sheets, then street-grid translation refine."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from georef_lib import *
S=load_streets(); G=json.load(open('work/newport1910_georef.json'))
A=lambda n:np.array(G[str(n)]['A'])
L=np.mean([A(n)[:,:2] for n in (19,20,21,22,25,26,27,28)],axis=0)
u=np.mean([A(26)[:,2]-A(25)[:,2],A(27)[:,2]-A(26)[:,2],A(28)[:,2]-A(27)[:,2]],axis=0)
v=L[:,1]*3839*0.95  # one sheet height minus border overlap
print('u',u,'v',v)
POS={29:(-2,1),30:(-1,1),31:(0,1),32:(1,1),33:(2,1),35:(-1,2),36:(0,2),37:(1,2),38:(2,2),41:(-2,2)}
MPP=1.0
def raster(x0,y1,W,H):
    im=np.zeros((H,W),np.uint8)
    for n,paths in S.items():
        if n.endswith('Aly') or n.endswith('Brg'): continue
        for p in paths:
            pts=np.array([merc(*q) for q in p]); px=np.c_[(pts[:,0]-x0),(y1-pts[:,1])]
            cv2.polylines(im,[np.round(px).astype(np.int32)],False,255,12)
    return im
def bmask(im):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); return ((hsv[...,1]>55)&(hsv[...,2]>110)).astype(np.uint8)
out={}; os.makedirs('overlay/newport1910',exist_ok=True)
for n,(c,r) in POS.items():
    path=f'scans/newport1910/newport1910_s{n:04d}.jpg'; s=cv2.imread(path); H0,W0=s.shape[:2]
    t0=A(25)[:,2]+c*u+r*v; A0=np.c_[L,t0]
    mc=np.c_[np.array([[0,0],[W0,0],[W0,H0],[0,H0]],float),np.ones(4)]@A0.T
    PAD=300; x0=mc[:,0].min()-PAD; y1=mc[:,1].max()+PAD; W=int(mc[:,0].max()-x0+PAD); H=int(y1-mc[:,1].min()+PAD)
    M0=np.array([[1,0,-x0],[0,-1,y1]])@np.vstack([A0,[0,0,1]])
    bm=cv2.warpAffine(bmask(s)*255,M0,(W,H),flags=cv2.INTER_AREA).astype(np.float32)/255
    blocks=(255-raster(x0,y1,W,H)).astype(np.float32)/255
    ys,xs=np.where(bm>0.1); ty0,ty1,tx0,tx1=ys.min()+30,ys.max()-30,xs.min()+30,xs.max()-30
    res=cv2.matchTemplate(blocks,bm[ty0:ty1,tx0:tx1],cv2.TM_CCORR_NORMED)
    yy,xx=np.mgrid[0:res.shape[0],0:res.shape[1]]; res=np.where((abs(yy-ty0)<=250)&(abs(xx-tx0)<=250),res,-1)
    _,mx,_,ml=cv2.minMaxLoc(res); dx,dy=ml[0]-tx0,ml[1]-ty0
    An=A0.copy(); An[0,2]+=dx; An[1,2]-=dy
    b=warp(path,An,f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
    out[n]=dict(A=An.tolist(),score=float(mx),dx=int(dx),dy=int(dy),bounds=b)
    print(n,'score',round(mx,3),'shift m',dx,dy,flush=True)
json.dump(out,open('work/newport1910_georef_south.json','w'))
