"""Bellevue/Dayton: place anchor sheets by named street intersections (hand-read pixels), then place the rest from the key map using
a key->world similarity fit on the anchors and a rotation that varies with position along the river bend."""
import sys, os, json, re, numpy as np, cv2
sys.path.insert(0,'scripts')
from georef_lib import *
from georef_lib import _seg
S=load_streets('work/osm/ky_tiger.json')
src=open('scripts/41_georef_all.py').read(); LAB=eval(re.search(r"LAB=(\{.*?\})\ndef size",src,re.S).group(1).replace("\n",""))
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra'): G.update(json.load(open(f'work/{f}.json')))
L0=np.mean([np.array(G[str(n)]['A'])[:,:2] for n in (19,20,21,22,25,26,27,28)],axis=0); z0=complex(L0[0,0],L0[1,0]); S0=abs(z0); PH0=np.angle(z0)
GC={56:[('Poplar St','O Fallon Ave',2888,248),('Poplar St','Van Voast Ave',2888,1072),('Poplar St','Ward Ave',2888,1900),('Poplar St','Foote Ave',2888,2672)],
    55:[('Fairfield Ave','Ward Ave',3061,1907),('Fairfield Ave','Foote Ave',3140,2724)],
    57:[('Poplar St','Ward Ave',626,1907),('Poplar St','Foote Ave',626,2724),('Center St','Ward Ave',2762,1907),('Center St','Foote Ave',2762,2724)],
    63:[('Main St','3rd Ave',3028,1925),('Main St','5th Ave',3028,3682)],
    64:[('Main St','3rd Ave',271,1916),('Kenton St','3rd Ave',2958,1916),('Boone St','5th Ave',1603,3668)],
    65:[('Kenton St','3rd Ave',252,1855),('Kenton St','5th Ave',252,3608)],
    58:[('Center St','Van Voast Ave',248,1060),('Center St','Ward Ave',248,1888),('Center St','Foote Ave',248,2720)],
    68:[('9th Ave','Maple Ave',135,888),('9th Ave','Walnut St',135,1738),('10th Ave','Walnut St',2295,1738),('10th Ave','Thornton St',2295,2579)]}
GC[46]=[('Ross Ave','Berry Ave',280,897),('Ross Ave','Lafayette Ave',280,220),('Division St','Berry Ave',1893,888),('Center St','Berry Ave',3154,888)]
GC[45]=[('Ross Ave','Berry Ave',2944,888),('Ross Ave','Lafayette Ave',2944,220),('Fairfield Ave','Berry Ave',2010,888)]
BASE6=(55,56,57,63,64,65)
def ix_near(a,b,prior):
    pts=[]
    for p in S[a]:
        for q in S[b]:
            for i in range(len(p)-1):
                for j in range(len(q)-1):
                    x=_seg(p[i],p[i+1],q[j],q[j+1])
                    if x: pts.append(merc(*x))
    if not pts: raise KeyError((a,b))
    pts=np.array(pts); d=np.hypot(*(pts-prior).T); return tuple(pts[d.argmin()]),float(d.min())
def sim_fit(pairs,fixscale=None):
    P=np.array([complex(x,-y) for x,y,_,_ in pairs]); M=np.array([complex(X,Y) for _,_,X,Y in pairs])
    if fixscale is None:
        Z=np.c_[P,np.ones(len(P))]; z,t=np.linalg.lstsq(Z,M,rcond=None)[0]
    else:
        pc,mc=P.mean(),M.mean(); a=np.sum(np.conj(P-pc)*(M-mc)); z=a/abs(a)*fixscale; t=mc-z*pc
    err=np.abs(z*P+t-M); return z,t,err
W0,H0=3271,3839
def fit_sheet(n,gs,prior=None):
    pairs=[]
    for a,b,px,py in gs:
        try:
            if prior is None: X,Y=merc(*intersect(S,a,b))
            else: (X,Y),dd=ix_near(a,b,prior)
            pairs.append((px,py,X,Y))
        except KeyError: print(n,'missing',a,b)
    return sim_fit(pairs,fixscale=0.1323 if n==45 else None)
anch={}
for n in BASE6:
    z,t,err=fit_sheet(n,GC[n]); c=z*complex(W0/2,-H0/2)+t; anch[n]=dict(z=z,t=t,c=c,dth=np.degrees(np.angle(z)-PH0))
pairs=[(LAB[n][0],LAB[n][1],anch[n]['c'].real,anch[n]['c'].imag) for n in BASE6]; zk,tk,err=sim_fit(pairs); print('base6 key fit scale',round(abs(zk),3),'resid',np.round(err,0))
for n in GC:
    if n in BASE6: continue
    pc=zk*complex(LAB[n][0],-LAB[n][1])+tk; z,t,err=fit_sheet(n,GC[n],np.array([pc.real,pc.imag])); c=z*complex(W0/2,-H0/2)+t
    anch[n]=dict(z=z,t=t,c=c,dth=np.degrees(np.angle(z)-PH0)); print(n,'scale',round(abs(z),4),'rot',round(anch[n]['dth'],1),'resid m',np.round(err,0),'centre vs key prior (m)',round(abs(c-pc)))
for n in BASE6: print(n,'scale',round(abs(anch[n]['z']),4),'rot',round(anch[n]['dth'],1))
json.dump({str(k):dict(z=[v['z'].real,v['z'].imag],t=[v['t'].real,v['t'].imag],dth=v['dth']) for k,v in anch.items()},open('work/bd_anchors.json','w'))
