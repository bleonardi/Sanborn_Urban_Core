"""Place 1950 sheet 34 so it abuts neighbours 16 (left edge) and 39 (bottom edge) while E 10th St flows continuously (TIGER E 10th St points on 34).
python scripts/94_abut34_1950.py"""
import sys,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
S=load_streets('work/osm/ky_tiger.json'); G5=json.load(open('work/g50_orig.json'))      # placement before the TIGER refit (registered twin of the 1910 sheet)
w,h=3284,3898; c=np.array([w/2,h/2])
def quad(A): return (A@np.c_[np.array([[0,0],[w,0],[w,h],[0,h]],float),np.ones(4)].T).T
Q16=quad(np.array(G5['16']['A'])); Q39=quad(np.array(G5['39']['A']))
x0,y0=np.vstack([Q16,Q39]).min(0)-1500; x1,y1=np.vstack([Q16,Q39]).max(0)+1500; R=4.0
def rast(Q):
    m=np.zeros((int((y1-y0)/R),int((x1-x0)/R)),np.uint8); cv2.fillPoly(m,[np.c_[(Q[:,0]-x0)/R,(y1-Q[:,1])/R].astype(np.int32)],1); return m
M16=rast(Q16); M39=rast(Q39); UN=((M16|M39)>0).astype(np.uint8)
DT=cv2.distanceTransform(1-UN,cv2.DIST_L2,5)*R
def segs(nm):
    o=[]
    for p in S[nm]:
        Q=np.array([merc(*q) for q in p]); o.append(np.c_[Q[:-1],Q[1:]])
    return np.vstack(o)
SG=segs('E 10th St')
def dist(p,sg):
    a=sg[:,:2]; b=sg[:,2:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1); return np.hypot(*(p-(a+t[:,None]*ab)).T).min()
E10=[(400,3083),(167,3383),(283,3283),(150,3450)]      # E 10th St centreline points on sheet 34 (scan px)
A0=np.array(G5['34']['A']); L0=A0[:,:2]; c0=A0@np.r_[c,1]
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
edge=np.array([[0,h],[w,h]],float); ledge=np.array([[0,0],[0,h]],float)
def terms(dth,dx,dy):
    L=rotm(dth)@L0; A=np.c_[L,c0+[dx,dy]-L@c]; Q=quad(A)
    m=np.zeros_like(UN); cv2.fillPoly(m,[np.c_[(Q[:,0]-x0)/R,(Q[:,1]*-1+y1)/R].astype(np.int32)],1)
    ov=float((m&UN).sum())*R*R/450.0                 # mean penetration depth (m)
    # gap: distance from 34's bottom and left edge sample points to the union of neighbours
    gp=[]
    for e in (edge,ledge):
        for t in np.linspace(0.1,0.9,9):
            p=A@np.r_[e[0]*(1-t)+e[1]*t,1]; ix,iy=int((p[0]-x0)/R),int((y1-p[1])/R)
            gp.append(DT[iy,ix] if 0<=iy<DT.shape[0] and 0<=ix<DT.shape[1] else 500)
    gap=float(np.min(gp)); st=np.array([min(dist(A@np.r_[np.array(q,float),1],SG),40) for q in E10])
    return A,ov,gap,st
def cost(dth,dx,dy):
    _,ov,gap,st=terms(dth,dx,dy); return ov**2+gap**2+(st**2).sum()*0.6+(dth*3)**2
best=(1e18,0,0,0)
for dth in np.arange(-5,5.1,1):
    for dx in range(-200,201,10):
        for dy in range(-200,201,10):
            v=cost(dth,dx,dy)
            if v<best[0]: best=(v,dth,dx,dy)
_,a0,x_,y_=best
for dth in np.arange(a0-1,a0+1.1,.25):
    for dx in range(x_-10,x_+11,2):
        for dy in range(y_-10,y_+11,2):
            v=cost(dth,dx,dy)
            if v<best[0]: best=(v,dth,dx,dy)
v,dth,dx,dy=best; A,ov,gap,st=terms(dth,dx,dy)
_,ov0,gap0,st0=terms(0,0,0)
print('before: overlap depth %.0f m gap %.0f m E10th resid %s'%(ov0,gap0,np.round(st0).astype(int).tolist()))
print('after : overlap depth %.0f m gap %.0f m E10th resid %s  dth %.2f shift (%d,%d)'%(ov,gap,np.round(st).astype(int).tolist(),dth,dx,dy))
json.dump(A.tolist(),open('work/a34_new.json','w'))
