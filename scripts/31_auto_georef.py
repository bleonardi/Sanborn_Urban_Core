"""Auto-georeference Newport 1910 sheets: template match on key map -> refine against TIGER street grid.
Writes work/newport1910_georef.json {sheet: {A:[2x3 px->mercator], score, bounds}} and warped PNGs in overlay/newport1910/."""
import sys, os, json, math, numpy as np, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from georef_lib import *
S=load_streets(); KEY='scans/newport1910/newport1910_cbd.jpg'
g=json.load(open('work/key_gcps.json')); A_key,_=fit([tuple(x) for x in g])
key=cv2.imread(KEY)
def feat(im):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); return np.dstack([hsv[...,1],hsv[...,2]]).astype(np.float32)
kf=feat(key)
MPP=1.0
def street_raster(x0,y1,W,H,rot=0,scale=1.0,width=12.0):
    im=np.zeros((H,W),np.uint8)
    for n,paths in S.items():
        if n.endswith('Aly') or n.endswith('Brg'): continue
        for p in paths:
            pts=np.array([merc(*q) for q in p]); px=np.c_[(pts[:,0]-x0)/MPP,(y1-pts[:,1])/MPP]
            cv2.polylines(im,[np.round(px).astype(np.int32)],False,255,int(width/MPP))
    return im
def bmask(im):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); return ((hsv[...,1]>55)&(hsv[...,2]>110)).astype(np.uint8)
out={}
# approximate centres (key-map px) of sheet numbers printed on the Newport 1910 congested-district key map
LABELS={1:(113,625),2:(405,630),3:(757,630),4:(1105,600),5:(1338,590),6:(1265,320),9:(225,1020),10:(500,1085),11:(655,1085),
        12:(925,1050),13:(1245,1085),19:(225,1450),20:(580,1430),21:(925,1430),22:(1290,1445),25:(225,1740),26:(560,1740),27:(925,1745),28:(1300,1750)}
os.makedirs('overlay/newport1910',exist_ok=True)
for n in sorted(LABELS):
    path=f'scans/newport1910/newport1910_s{n:04d}.jpg'; s=cv2.imread(path); H0,W0=s.shape[:2]
    t=cv2.resize(s,None,fx=1/8,fy=1/8,interpolation=cv2.INTER_AREA); h,w=t.shape[:2]
    c=t[int(h*.06):int(h*.94),int(w*.06):int(w*.94)]
    r=cv2.matchTemplate(kf,feat(c),cv2.TM_CCOEFF_NORMED)
    yy,xx=np.mgrid[0:r.shape[0],0:r.shape[1]]; lx,ly=LABELS[n]
    r=np.where((abs(xx+c.shape[1]//2-lx)<=170)&(abs(yy+c.shape[0]//2-ly)<=170),r,-1); _,sc0,_,loc=cv2.minMaxLoc(r)
    # sheet px -> key px
    Ks=np.array([[1/8,0,loc[0]-int(w*.06)],[0,1/8,loc[1]-int(h*.06)],[0,0,1]])
    B=np.vstack([A_key,[0,0,1]])@Ks; A0=B[:2]
    # initial warp of building mask at 1 m/px
    m0=bmask(s); 
    corners=np.array([[0,0],[W0,0],[W0,H0],[0,H0]],float); mc=(np.c_[corners,np.ones(4)]@A0.T)
    PAD=80; x0=mc[:,0].min()-PAD; x1=mc[:,0].max()+PAD; y0=mc[:,1].min()-PAD; y1=mc[:,1].max()+PAD
    W=int((x1-x0)/MPP); H=int((y1-y0)/MPP)
    T=np.array([[1/MPP,0,-x0/MPP],[0,-1/MPP,y1/MPP],[0,0,1]]); M0=(T@np.vstack([A0,[0,0,1]]))[:2]
    bm=cv2.warpAffine(m0*255,M0,(W,H),flags=cv2.INTER_AREA).astype(np.float32)/255
    st=street_raster(x0,y1,W,H); blocks=(255-st).astype(np.float32)/255
    # search over rotation/scale of the sheet about its centre, translation by matchTemplate
    cx,cy=np.array([W0/2,H0/2]); best=(-1,None)
    for rot in (0.0,):
        for scl in (1.0,):
            R=cv2.getRotationMatrix2D((float(cx),float(cy)),rot,scl)   # in sheet px
            mm=cv2.warpAffine(m0*255,R,(W0,H0),flags=cv2.INTER_AREA)
            R3=np.vstack([R,[0,0,1]]); A1=(np.vstack([A0,[0,0,1]])@np.linalg.inv(R3))[:2]   # new px->merc
            M1=(T@np.vstack([A1,[0,0,1]]))[:2]
            bmi=cv2.warpAffine(mm,M1,(W,H),flags=cv2.INTER_AREA).astype(np.float32)/255
            # crop central part of bmi as template, search within blocks
            ys,xs=np.where(bmi>0.1)
            if len(ys)<50: continue
            ty0,ty1,tx0,tx1=ys.min()+30,ys.max()-30,xs.min()+30,xs.max()-30
            if ty1<=ty0+20 or tx1<=tx0+20: continue
            tmpl=bmi[ty0:ty1,tx0:tx1]
            res=cv2.matchTemplate(blocks,tmpl,cv2.TM_CCORR_NORMED)
            # constrain to translations within +-60 m of origin
            ry,rx=ty0,tx0; yy,xx=np.mgrid[0:res.shape[0],0:res.shape[1]]
            ok=(abs(yy-ry)<=35)&(abs(xx-rx)<=35); res=np.where(ok,res,-1)
            _,mx,_,ml=cv2.minMaxLoc(res)
            if mx>best[0]: best=(mx,(rot,scl,ml[0]-rx,ml[1]-ry,A1))
    mx,(rot,scl,dx,dy,A1)=best
    A=A1.copy(); A[0,2]+=dx*MPP; A[1,2]-=dy*MPP   # shift in mercator (x east, y north; image y down)
    b=warp(path,A,f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
    out[n]=dict(A=A.tolist(),score=float(mx),tm_score=float(sc0),rot=float(rot),scl=float(scl),dx=int(dx),dy=int(dy),bounds=b)
    print(n,'tm',round(sc0,2),'refine',round(mx,3),'rot',rot,'scl',scl,'shift m',dx,dy,flush=True)
json.dump(out,open('work/newport1910_georef.json','w'))
