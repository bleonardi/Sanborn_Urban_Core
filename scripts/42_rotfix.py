"""Georeference remaining Newport 1910 sheets off the whole-city key map (newport1910_0000.jpg):
labels (key px) -> affine fit on already-placed sheets -> predicted centre; then rotation+translation refine vs TIGER street raster."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from georef_lib import *
S=load_streets('work/osm/ky_tiger.json')
G=json.load(open('work/newport1910_georef.json')); G.update(json.load(open('work/newport1910_georef_south.json'))); G.update(json.load(open('work/newport1910_georef_extra.json')))
LAB={1:(300,532),2:(360,495),3:(427,482),4:(495,470),5:(560,447),6:(620,430),7:(220,617),8:(280,607),9:(345,585),10:(396,576),11:(430,572),12:(482,557),13:(545,547),
14:(620,497),15:(640,555),16:(659,625),17:(230,702),18:(297,682),19:(365,665),20:(432,657),21:(500,642),22:(572,622),23:(250,785),24:(317,767),25:(382,747),26:(450,730),
27:(522,715),28:(592,702),29:(270,860),30:(335,855),31:(407,837),32:(467,810),33:(540,790),34:(759,641),35:(350,937),36:(412,912),37:(480,897),38:(549,865),39:(675,690),40:(697,740),
41:(287,947),44:(625,340),45:(707,295),46:(720,377),47:(745,442),49:(765,252),50:(792,320),51:(810,362),52:(822,420),53:(855,475),55:(842,217),56:(860,280),57:(882,332),58:(892,392),
59:(917,177),60:(982,162),61:(1052,142),62:(1107,87),63:(1160,125),64:(1220,150),65:(1282,180),66:(1347,210),68:(962,327),69:(1010,242),70:(1075,230),71:(1132,192),72:(1180,230),
73:(1245,257),74:(1310,290)}
def size(n): im=cv2.imread(f'scans/newport1910/newport1910_s{n:04d}.jpg'); return im.shape[1],im.shape[0]
def centre(n):
    A=np.array(G[str(n)]['A']); W,H=size(n); return A@np.array([W/2,H/2,1])
ref=[n for n in LAB if str(n) in G and not G[str(n)].get('approx')]
import random
Pk=np.array([LAB[n] for n in ref],float)*[1,-1]; Mw=np.array([centre(n) for n in ref]); random.seed(1); bestf=None
for _ in range(3000):
    i,j=random.sample(range(len(ref)),2); a_=complex(*Pk[i]); b_=complex(*Pk[j])
    if abs(b_-a_)<30: continue
    z=(complex(*Mw[j])-complex(*Mw[i]))/(b_-a_); t=complex(*Mw[i])-z*a_
    err=np.abs(np.array([z*complex(*p)+t for p in Pk])-(Mw[:,0]+1j*Mw[:,1])); k=(err<70).sum()
    if bestf is None or k>bestf[0]: bestf=(k,z,t,err)
k,zf,tf,err=bestf; GOOD=[n for n,e in zip(ref,err) if e<70]; print('similarity fit inliers',k,'of',len(ref),'m/px',abs(zf),'outliers',{n:int(e) for n,e in zip(ref,err) if e>=70},flush=True)
# refit on inliers with least squares (complex linear)
Pi=np.array([complex(*(np.array(LAB[n])*[1,-1])) for n in GOOD]); Mi=np.array([complex(*centre(n)) for n in GOOD])
Z=np.c_[Pi,np.ones(len(Pi))]; zf,tf=np.linalg.lstsq(Z,Mi,rcond=None)[0]
class _Af:
    def __matmul__(self,v): w=zf*complex(v[0],-v[1])+tf; return np.array([w.real,w.imag])
Af=_Af()
L0=np.mean([np.array(G[str(n)]['A'])[:,:2] for n in (19,20,21,22,25,26,27,28)],axis=0); ang0=np.degrees(np.arctan2(L0[1,0],L0[0,0]))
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
TARGETS=[]
if len(sys.argv)>1: TARGETS=[int(a) for a in sys.argv[1:]]
out={}
import os as _o; ROT=range(*[int(x) for x in _o.environ.get('ROT','0,1,1').split(',')]); EX=json.load(open('work/newport1910_georef_extra.json')); WIN=int(_o.environ.get('WIN','70'))
for n in TARGETS:
    path=f'scans/newport1910/newport1910_s{n:04d}.jpg'
    if not os.path.exists(path): continue
    s=cv2.imread(path); H0,W0=s.shape[:2]; cen=(Af@np.array([LAB[n][0],LAB[n][1],1.0])) if _o.environ.get('KEY') else centre(n); m0=bmask(s)*255
    best=(-1,)
    for dth in ROT:
        th=np.radians(dth); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); L=R@L0
        t=cen-L@np.array([W0/2,H0/2]); A0=np.c_[L,t]
        mc=np.c_[np.array([[0,0],[W0,0],[W0,H0],[0,H0]],float),np.ones(4)]@A0.T
        PAD=200; x0=mc[:,0].min()-PAD; y1=mc[:,1].max()+PAD; W=int(mc[:,0].max()-x0+PAD); H=int(y1-mc[:,1].min()+PAD)
        M0=np.array([[1,0,-x0],[0,-1,y1]])@np.vstack([A0,[0,0,1]])
        bm=cv2.warpAffine(m0,M0,(W,H),flags=cv2.INTER_AREA).astype(np.float32)/255
        ys,xs=np.where(bm>0.1)
        if len(ys)<100: continue
        ty0,ty1,tx0,tx1=ys.min()+25,ys.max()-25,xs.min()+25,xs.max()-25
        blocks=(255-raster(x0,y1,W,H)).astype(np.float32)/255
        res=cv2.matchTemplate(blocks,bm[ty0:ty1,tx0:tx1],cv2.TM_CCORR_NORMED)
        yy,xx=np.mgrid[0:res.shape[0],0:res.shape[1]]; res=np.where((abs(yy-ty0)<=WIN)&(abs(xx-tx0)<=WIN),res,-1)
        _,mx,_,ml=cv2.minMaxLoc(res)
        if mx>best[0]: best=(mx,dth,ml[0]-tx0,ml[1]-ty0,A0)
    mx,dth,dx,dy,A0=best; An=A0.copy(); An[0,2]+=dx; An[1,2]-=dy
    b=warp(path,An,f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
    out[n]=dict(A=An.tolist(),score=float(mx),dth=dth,dx=int(dx),dy=int(dy),bounds=b,approx=True)
    print(n,'score',round(mx,3),'rot',dth,'shift m',dx,dy,flush=True)
    EX[str(n)]=out[n]; json.dump(EX,open('work/newport1910_georef_extra.json','w')); print('  top angle done',flush=True)
