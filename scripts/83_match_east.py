"""Match unplaced east 1950 sheets to TIGER roads: buildings (colour) should sit 8-35 m from a road centreline and never on one.
Search rotation + shift around the key-map prior; refine; write work/east_fit.json.  python scripts/83_match_east.py 96 97 ..."""
import sys,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
PR=json.load(open('work/east_prior.json'))['sheets']
RD=[]
for f in ('work/osm/ky_tiger.json','work/osm/ky_tiger_east.json'):
    for r in json.load(open(f)): RD.append(r['paths'])
RES=2.0   # m/px of the matching grid
def roads_raster(x0,y1,W,H,res):
    im=np.zeros((H,W),np.uint8)
    for paths in RD:
        for p in paths:
            P=np.array([merc(*q) for q in p]); px=np.c_[(P[:,0]-x0)/res,(y1-P[:,1])/res]
            if px[:,0].max()<-5 or px[:,0].min()>W+5 or px[:,1].max()<-5 or px[:,1].min()>H+5: continue
            cv2.polylines(im,[np.round(px).astype(np.int32)],False,255,1)
    return im
def wmap(road,res):
    D=cv2.distanceTransform((road==0).astype(np.uint8),cv2.DIST_L2,3)*res
    return np.where(D<4,-2.0,np.where(D<8,0.0,np.where(D<35,1.0,np.where(D<60,0.0,-0.3)))).astype(np.float32)
def bmask(im):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    sat=hsv[...,1]; v=hsv[...,2]; paper=np.median(sat[sat>0]) if (sat>0).any() else 0
    m=((sat>70)&(v>90)).astype(np.float32)             # pink/yellow/blue/olive building fills (paper is low-saturation)
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); return m
def run(n):
    im=cv2.imread(f'scans/newport1950/newport1950_s{n:04d}.jpg'); h,w=im.shape[:2]; mpp=0.1323*3839/h
    b=bmask(im); f=mpp/RES; bs=cv2.resize(b,None,fx=f,fy=f,interpolation=cv2.INTER_AREA)   # sheet mask at RES m/px
    cx,cy=PR[str(n)]['world']; R=260; half=max(bs.shape)*RES/2+R+30
    x0=cx-half; y1=cy+half; Wd=int(2*half/RES); road=roads_raster(x0,y1,Wd,Wd,RES); Wm=wmap(road,RES)
    best=[]; hs,ws=bs.shape
    for th in np.arange(-180,180,4):
        M=cv2.getRotationMatrix2D((ws/2,hs/2),-th,1.0); c=abs(M[0,0]);s_=abs(M[0,1]); nw=int(hs*s_+ws*c); nh=int(hs*c+ws*s_); M[0,2]+=nw/2-ws/2; M[1,2]+=nh/2-hs/2
        t=cv2.warpAffine(bs,M,(nw,nh)); 
        r=cv2.matchTemplate(Wm,t,cv2.TM_CCORR)
        # allow only shifts keeping the template centre within R of the prior
        ccx=(cx-x0)/RES; ccy=(y1-cy)/RES; yy,xx=np.mgrid[0:r.shape[0],0:r.shape[1]]; ok=(np.hypot(xx+nw/2-ccx,yy+nh/2-ccy)*RES<R)
        r=np.where(ok,r,-1e9); i=np.unravel_index(r.argmax(),r.shape); best.append((float(r[i]),th,int(i[1]+nw/2),int(i[0]+nh/2)))
    best.sort(reverse=True); tot=bs.sum()
    return dict(top=[(round(float(s/tot),3),int(th),int(round(x0+x*RES)),int(round(y1-y*RES))) for s,th,x,y in best[:4]],mpp=mpp,bsum=float(tot))
if __name__=='__main__':
    out={}
    for n in map(int,sys.argv[1:]):
        r=run(n); out[n]=r; print(n,'top (score/bldg px, rot, X, Y):',r['top'],flush=True)
    json.dump(out,open('work/east_fit_coarse.json','w'))
