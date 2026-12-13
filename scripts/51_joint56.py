"""Joint rigid fit of sheets 5+6 (shared shift + small rotation about their midpoint) on named streets; sheet 14 fixed as Park Ave link."""
import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
F=4.673; W,H=3271,3839; cpx=np.array([W/2,H/2]); S=load_streets('work/osm/ky_tiger.json')
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra'): G.update(json.load(open(f'work/{f}.json')))
EX=json.load(open('work/newport1910_georef_extra.json')); RV=json.load(open('work/georef_review.json'))
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
def segs(nm):
    o=[]
    for p in S[nm]:
        P=np.array([merc(*q) for q in p]); o.append(np.c_[P[:-1],P[1:]])
    return np.vstack(o)
def dist(p,sg):
    a=sg[:,:2]; b=sg[:,2:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1); return np.hypot(*(p-(a+t[:,None]*ab)).T).min()
def base(n):
    A=np.array(G[str(n)]['A']); r=RV.get(str(n),{}); L=rotm(-r.get('rot',0))@A[:,:2]; c0=A[:,:2]@cpx+A[:,2]+[r.get('dx',0),r.get('dy',0)]; return L,c0
P={5:{'E 3rd St':[(250,425),(580,425)],'Lexington Ave':[(250,603),(580,603)],'E 4th St':[(250,790),(580,790)],'Park Ave':[(185,430),(178,490)]},
   6:{},
   14:{'Park Ave':[(350,752),(450,748)]}}
B={n:base(n) for n in P}; SG={nm:segs(nm) for d in P.values() for nm in d}
mid=(B[5][1]+B[6][1])/2
def tf(n,dth,dx,dy):
    if n==14: return B[n][0],B[n][1]
    R=rotm(dth); L,c=B[n]; return R@L,mid+R@(c-mid)+[dx,dy]
def cost(dth,dx,dy,ret=False):
    ds=[]
    for n,d in P.items():
        L,c=tf(n,dth,dx,dy); t=c-L@cpx
        for nm,ps in d.items():
            for p in ps: ds.append(min(dist(L@(np.array(p)*F)+t,SG[nm]),40))
    ds=np.array(ds); return ds if ret else (ds**2).sum()
b0=cost(0,0,0); best=(b0,0,0,0)
for dth in np.arange(-3,3.1,1):
    for dx in range(-80,81,4):
        for dy in range(-80,81,4):
            c=cost(dth,dx,dy)
            if c<best[0]: best=(c,dth,dx,dy)
_,a0,x0,y0=best
for dth in np.arange(a0-1,a0+1.1,.25):
    for dx in range(x0-4,x0+5):
        for dy in range(y0-4,y0+5):
            c=cost(dth,dx,dy)
            if c<best[0]: best=(c,dth,dx,dy)
c,dth,dx,dy=best; n_=len(cost(0,0,0,True)); print('rms',round((b0/n_)**.5,1),'->',round((c/n_)**.5,1),'dth',dth,'shift',dx,dy); print('resid',np.round(cost(dth,dx,dy,True)).astype(int).tolist())
if '--apply' in sys.argv:
    for n in (5,6):
        L,c_=tf(n,dth,dx,dy); An=np.c_[L,c_-L@cpx]
        b=warp(f'scans/newport1910/newport1910_s{n:04d}.jpg',An,f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
        im=cv2.imread(f'overlay/newport1910/s{n:04d}.png',cv2.IMREAD_UNCHANGED); cv2.imwrite(f'overlay/newport1910/s{n:04d}.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(f'overlay/newport1910/s{n:04d}.png')
        EX[str(n)]=dict(A=An.tolist(),score=0.0,bounds=b,approx=False,note=f'joint 5+6 street fit from user nudge: dth {dth} shift {dx},{dy}'); RV[str(n)].update(dx=0,dy=0,rot=0)
    json.dump(EX,open('work/newport1910_georef_extra.json','w')); json.dump(RV,open('work/georef_review.json','w')); print('applied')
