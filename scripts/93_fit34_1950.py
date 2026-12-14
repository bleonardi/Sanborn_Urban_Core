"""Rigid street fit of 1950 sheet 34 (and its 1910 twin placement) to TIGER E 10th St / Geiger / Glazier / Crawford. python scripts/93_fit34_1950.py [--apply]"""
import sys,json,shutil,numpy as np
sys.path.insert(0,'scripts')
from georef_lib import *
S=load_streets('work/osm/ky_tiger.json'); G5=json.load(open('work/newport1950_georef.json')); A=np.array(G5['34']['A'])
P={'E 10th St':[(400,3083),(167,3383),(283,3283)],'Geiger Ave':[(633,333),(583,833)],'Glazier Ave':[(2217,833),(2150,1400)]}
def segs(nm):
    o=[]
    for p in S[nm]:
        Q=np.array([merc(*q) for q in p]); o.append(np.c_[Q[:-1],Q[1:]])
    return np.vstack(o)
SG={n:segs(n) for n in P}
def dist(p,sg):
    a=sg[:,:2]; b=sg[:,2:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1); return np.hypot(*(p-(a+t[:,None]*ab)).T).min()
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
h,w=3898,3284; c=np.array([w/2,h/2]); L=A[:,:2]; c0=A@np.r_[c,1]
pts=[(n,np.array(q,float)) for n,qs in P.items() for q in qs]
def cost(dth,dx,dy,ret=False):
    L2=rotm(dth)@L; t=c0+[dx,dy]-L2@c; ds=np.array([min(dist(L2@q+t,SG[n]),60) for n,q in pts]); return ds if ret else (ds**2).sum()
d0=cost(0,0,0,True); best=(cost(0,0,0),0,0,0)
for dth in np.arange(-6,6.1,.5):
    for dx in range(-220,221,10):
        for dy in range(-220,221,10):
            v=cost(dth,dx,dy)
            if v<best[0]: best=(v,dth,dx,dy)
_,a0,x0,y0=best
for dth in np.arange(a0-.5,a0+.6,.1):
    for dx in range(x0-10,x0+11,1):
        for dy in range(y0-10,y0+11,1):
            v=cost(dth,dx,dy)
            if v<best[0]: best=(v,dth,dx,dy)
v,dth,dx,dy=best; ds=cost(dth,dx,dy,True)
print('start',np.round(d0).astype(int).tolist(),'-> fit',np.round(ds).astype(int).tolist(),'dth %.2f shift (%d,%d)'%(dth,dx,dy))
L2=rotm(dth)@L; An=np.c_[L2,c0+[dx,dy]-L2@c]; json.dump(An.tolist(),open('work/a34_new.json','w'))
