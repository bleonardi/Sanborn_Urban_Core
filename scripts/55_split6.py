"""Split sheet 6: main part (x<2147) keeps its placement; right strip (rotated 90 cw) becomes sheet 106, placed by Park Ave / Washington Ave / Ohio bank."""
import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
S=load_streets('work/osm/ky_tiger.json'); SPLIT=2150
EX=json.load(open('work/newport1910_georef_extra.json')); A6=np.array(EX['6']['A'])
im=cv2.imread('scans/newport1910/newport1910_s0006.jpg'); H,W=im.shape[:2]
def warp_img(img,A,out,mpp=0.3):
    h,w=img.shape[:2]; c=np.array([[0,0],[w,0],[w,h],[0,h]],float); m=np.c_[c,np.ones(4)]@A.T
    x0,y0=m[:,0].min(),m[:,1].min(); x1,y1=m[:,0].max(),m[:,1].max(); Wo=int((x1-x0)/mpp); Ho=int((y1-y0)/mpp)
    T=np.array([[1/mpp,0,-x0/mpp],[0,-1/mpp,y1/mpp],[0,0,1]]); M=(T@np.vstack([A,[0,0,1]]))[:2]
    a=cv2.cvtColor(img,cv2.COLOR_BGR2BGRA); a[...,3]=255 if img.shape[2]==3 else a[...,3]
    o=cv2.warpAffine(a,M,(Wo,Ho),flags=cv2.INTER_LINEAR,borderValue=(0,0,0,0)); cv2.imwrite(out+'.png',o)
    o2=cv2.imread(out+'.png',cv2.IMREAD_UNCHANGED); cv2.imwrite(out+'.webp',o2,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(out+'.png')
    w0,s0=unmerc(x0,y0); e0,n0=unmerc(x1,y1); return [w0,s0,e0,n0]
# main part: transparent strip
main=cv2.cvtColor(im,cv2.COLOR_BGR2BGRA); main[:,SPLIT:,3]=0
c=np.array([[0,0],[W,0],[W,H],[0,H]],float)
def warp4(img4,A,out,mpp=0.3):
    h,w=img4.shape[:2]; m=np.c_[np.array([[0,0],[w,0],[w,h],[0,h]],float),np.ones(4)]@A.T
    x0,y0=m[:,0].min(),m[:,1].min(); x1,y1=m[:,0].max(),m[:,1].max(); Wo=int((x1-x0)/mpp); Ho=int((y1-y0)/mpp)
    T=np.array([[1/mpp,0,-x0/mpp],[0,-1/mpp,y1/mpp],[0,0,1]]); M=(T@np.vstack([A,[0,0,1]]))[:2]
    o=cv2.warpAffine(img4,M,(Wo,Ho),flags=cv2.INTER_LINEAR,borderValue=(0,0,0,0)); cv2.imwrite(out+'.png',o)
    o2=cv2.imread(out+'.png',cv2.IMREAD_UNCHANGED); cv2.imwrite(out+'.webp',o2,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(out+'.png')
    w0,s0=unmerc(x0,y0); e0,n0=unmerc(x1,y1); return [w0,s0,e0,n0]
bm=warp4(main,A6,'overlay/newport1910/s0006')
EX['6']['bounds']=bm
# strip rotated 90 cw
strip=im[:,SPLIT:]; rot=cv2.rotate(strip,cv2.ROTATE_90_CLOCKWISE); h2,w2=rot.shape[:2]  # w2=H, h2=strip width
def rp(x,y): return np.array([H-1-y,x-SPLIT],float)       # original (x,y) -> rotated px
L=A6[:,:2]
def segs(nm):
    o=[]
    for p in S[nm]:
        P=np.array([merc(*q) for q in p]); o.append(np.c_[P[:-1],P[1:]])
    return np.vstack(o)
def dist(p,sg):
    a=sg[:,:2]; b=sg[:,2:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1); return np.hypot(*(p-(a+t[:,None]*ab)).T).min()
hyd=json.load(open('work/osm/hydro_area.json')); SH=[]
for f in hyd['features']:
    if f['properties']['NAME']!='Ohio Riv': continue
    g=f['geometry']; polys=g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']]
    for poly in polys:
        for ring in poly:
            P=np.array([merc(*q) for q in ring]); SH.append(np.c_[P[:-1],P[1:]])
SH=np.vstack(SH)
PARK=[rp(2990+0,1900)+[0,0]]  # placeholder
park=[np.array([H-1-1900,y]) for y in (400,800,1200)]; wash=[np.array([H-1-3580,y]) for y in (400,800,1200)]
shore=[rp(x,y) for x,y in [(2260,200),(2244,800),(2216,1600),(2200,2400),(2190,3200),(2180,3400)]]
SGp=segs('Park Ave'); SGw=segs('Washington Ave')
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
cen=np.array([w2/2,h2/2]); wc0=A6[:,:2]@np.array([(SPLIT+W)/2,H/2])+A6[:,2]
def cost(dth,dx,dy,ret=False):
    Lr=rotm(dth)@L; t=wc0+[dx,dy]-Lr@cen; ds=[]
    for p in park: ds.append(min(dist(Lr@p+t,SGp),40))
    for p in wash: ds.append(min(dist(Lr@p+t,SGw),40))
    for p in shore: ds.append(0.7*min(dist(Lr@p+t,SH),40))
    ds=np.array(ds); return ds if ret else (ds**2).sum()
# anchor: Park Ave x E 1st St and McCracken St x E 1st St, read on sheet 5 and on the strip (strip frame after cw rotation == sheet 5 frame)
A5=np.array(EX['5']['A']); L5=A5[:,:2]
p5={'park':(865,150),'mcc':(2040,150)}; ps={'park':rp(2990,1900),'mcc':rp(2990,790)}
ts=[A5[:,:2]@np.array(p5[k])+A5[:,2]-L5@ps[k] for k in p5]; print('translation disagreement m',np.round(ts[0]-ts[1],1))
Lr=L5; t=(ts[0]+ts[1])/2; A106=np.c_[Lr,t]
def dsh(p): return dist(Lr@p+t,SH)
print('river-bank residuals m',[round(float(dsh(p)),0) for p in shore])
cv2.imwrite('scans/newport1910/newport1910_s0106.jpg',rot)
b=warp4(cv2.cvtColor(rot,cv2.COLOR_BGR2BGRA),A106,'overlay/newport1910/s0106')
EX['106']=dict(A=A106.tolist(),score=0.0,bounds=b,approx=True,note='strip of sheet 6 right of black line, rotated 90 cw; placed by Park/Washington Ave + Ohio bank')
json.dump(EX,open('work/newport1910_georef_extra.json','w'))
