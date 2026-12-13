"""Cut detached insets out of sheets 1 and 44 and place each where it really is (street names / known site).
201 = NW inset of sheet 1 (W 4th / Patterson / W Southgate); 244 = St. Joseph's Orphan Asylum inset of sheet 44 (Cold Spring, on Alexandria Pike)."""
import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
exec(open('scripts/56_edge_match.py').read().split("if __name__")[0])
S=load_streets('work/osm/ky_tiger.json'); F=3839/1152
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra','newport1910_georef_fit'): G.update(json.load(open(f'work/{f}.json')))
def segs(nm):
    o=[]
    for p in S[nm]:
        P=np.array([merc(*q) for q in p]); o.append(np.c_[P[:-1],P[1:]])
    return np.vstack(o)
def dist(p,sg):
    a=sg[:,:2]; b=sg[:,2:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1); return np.hypot(*(p-(a+t[:,None]*ab)).T).min()
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
def isect(n1,n2,near):
    best=None
    for a in segs(n1):
        for b in segs(n2):
            p,r=a[:2],a[2:]-a[:2]; q,s=b[:2],b[2:]-b[:2]; d=r[0]*s[1]-r[1]*s[0]
            if abs(d)<1e-9: continue
            t=((q-p)[0]*s[1]-(q-p)[1]*s[0])/d; u=((q-p)[0]*r[1]-(q-p)[1]*r[0])/d
            if 0<=t<=1 and 0<=u<=1:
                x=p+t*r; dd=np.hypot(*(x-near))
                if best is None or dd<best[0]: best=(dd,x)
    return best[1]
FT=json.load(open('work/newport1910_georef_fit.json')); EX=json.load(open('work/newport1910_georef_extra.json'))
def finish(k,crop,A_crop,mask,note):
    path=f'scans/newport1910/newport1910_s{k:04d}.jpg'; cv2.imwrite(path,crop)
    b=warp(path,A_crop,f'overlay/newport1910/s{k:04d}.png',mpp=0.3,mask=mask)
    im=cv2.imread(f'overlay/newport1910/s{k:04d}.png',cv2.IMREAD_UNCHANGED); cv2.imwrite(f'overlay/newport1910/s{k:04d}.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(f'overlay/newport1910/s{k:04d}.png')
    EX[str(k)]=dict(A=A_crop.tolist(),score=0.0,bounds=b,approx=True,note=note)
# ---- 201: sheet 1 NW inset ----
# The inset is the block just west of Patterson St (Brighton..Patterson, W Southgate..W 4th), i.e. it continues sheet 1 past its left edge.
# Same rotation/scale as the sheet; shift so the inset's Patterson x W 4th corner lands on the main sheet's Patterson x W 4th corner.
im1=cv2.imread('scans/newport1910/newport1910_s0001.jpg'); A1=np.array(G['1']['A']); L1=A1[:,:2]
delta=np.array((200-545,1058-403))*F          # inset-scan px -> main-scan px
off=np.array((30,30)); crop=im1[30:1465,30:1850]
A=np.c_[L1,L1@(off+delta)+A1[:,2]]
finish(201,crop,A,[],'inset of sheet 1: block W of Patterson St (Brighton..Patterson, W Southgate..W 4th), same frame as sheet 1 shifted to its Patterson x W 4th corner')
# ---- 244: orphan asylum inset of sheet 44 ----
im44=cv2.imread('scans/newport1910/newport1910_s0044.jpg'); L44=np.array(G['44']['A'])[:,:2]
site=np.array(merc(-84.44716,39.02728)); cen=np.array((650,800))*F   # asylum buildings centre (px) <-> GeoNames point
pk=[np.array(p)*F for p in [(520,970),(700,1005),(930,1055)]]; sgp=segs('Alexandria Pike')
def cost2(dth,dx,dy,ret=False):
    L=rotm(dth)@L44; w=lambda p:L@(p-cen)+site+[dx,dy]; ds=np.array([min(dist(w(p),sgp),60) for p in pk]); pen=0.0004*(dx*dx+dy*dy)
    return ds if ret else (ds**2).sum()+pen
def up(dth): v=rotm(dth)@L44@np.array([0,-1.0]); return np.degrees(np.arctan2(v[0],v[1]))%360
best=(1e18,0,0,0)
for dth in np.arange(-180,180,3):
    u=up(dth); 
    if not (min(abs(u-16),360-abs(u-16))<30): continue
    for dx in range(-400,401,20):
        for dy in range(-400,401,20):
            c=cost2(dth,dx,dy)
            if c<best[0]: best=(c,dth,dx,dy)
_,a0,x0,y0=best
for dth in np.arange(a0-3,a0+3.1,.5):
    for dx in range(x0-20,x0+21,4):
        for dy in range(y0-20,y0+21,4):
            c=cost2(dth,dx,dy)
            if c<best[0]: best=(c,dth,dx,dy)
c,dth,dx,dy=best; ds=cost2(dth,dx,dy,True); print('244 pike dists',np.round(ds).astype(int).tolist(),'dth',dth,'shift',dx,dy,'image-up bearing',round(up(dth),1))
L=rotm(dth)@L44; off=np.array((1660,1080)); crop=im44[1080:3815,1660:3245]
A=np.c_[L,site+[dx,dy]-L@(cen-off)]; finish(244,crop,A,[[(0,0),(645,0),(0,565)]],f'Cold Spring inset of sheet 44; GeoNames site + Alexandria Pike; pike dists {np.round(ds).astype(int).tolist()}')
json.dump(EX,open('work/newport1910_georef_extra.json','w')); print('wrote 201, 244')
