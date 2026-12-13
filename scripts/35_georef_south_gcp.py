"""Newport 1910 sheets 29-33,36: fixed linear part from placed sheets + hand-read street-intersection GCPs -> translation."""
import sys, os, json, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from georef_lib import *
S=load_streets(); G=json.load(open('work/newport1910_georef.json'))
L=np.mean([np.array(G[str(n)]['A'])[:,:2] for n in (19,20,21,22,25,26,27,28)],axis=0)
# sheet -> [(street1, street2, px, py)]  (pixels at pct:50 scan, read off contact sheets)
GC={29:[('Brighton St','W 11th St',3000,170)],
    30:[('Brighton St','W 11th St',230,170),('Patterson St','W 11th St',1592,170),('Isabella St','W 11th St',2974,170)],
    31:[('Isabella St','W 11th St',214,160),('Ann St','W 11th St',2383,160),('Columbia St','W 11th St',3051,160)],
    32:[('Columbia St','W 11th St',235,160),('Putnam St','W 11th St',964,160),('York St','W 11th St',1806,160)],
    33:[('John St','E 12th St',230,2032)]}
BELOW={35:30,36:31,37:32,38:33,41:29}   # approximate: one sheet height below the sheet above (no street data south of 12th)
out={}
for n,gs in GC.items():
    ts=[]
    for a,b,px,py in gs:
        try: X,Y=merc(*intersect(S,a,b))
        except KeyError: print(n,'missing',a,b); continue
        ts.append(np.array([X,Y])-L@np.array([px,py]))
    if not ts: continue
    t=np.mean(ts,axis=0); spread=max(np.linalg.norm(x-t) for x in ts)
    A=np.c_[L,t]; path=f'scans/newport1910/newport1910_s{n:04d}.jpg'
    b=warp(path,A,f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
    out[n]=dict(A=A.tolist(),score=0.0,spread_m=float(spread),bounds=b); print(n,'gcps',len(ts),'spread m',round(spread,1))
V=L[:,1]*3839*0.97
for n,up in BELOW.items():
    A=np.array(out[up]['A']).copy(); A[:,2]+=V; path=f'scans/newport1910/newport1910_s{n:04d}.jpg'
    b=warp(path,A,f'overlay/newport1910/s{n:04d}.png',mpp=0.3); out[n]=dict(A=A.tolist(),score=0.0,spread_m=-1,bounds=b,approx=True); print(n,'approx below',up)
json.dump(out,open('work/newport1910_georef_south.json','w'))
