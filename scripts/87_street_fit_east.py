"""Street fit for nudged east 1950 sheets: small rot+shift search so hand-read street points (scan px) land on TIGER centrelines.
python scripts/87_street_fit_east.py [--apply]   (apply writes new rot/dx/dy into work/georef_review.json, backup .bak14)"""
import sys,json,shutil,numpy as np
sys.path.insert(0,'scripts')
from georef_lib import *
S=load_streets('work/osm/ky_tiger_east.json')
E=json.load(open('work/newport1950_georef_east.json')); RV=json.load(open('work/georef_review.json'))
N={'NFT':['N Fort Thomas Ave'],'SFT':['S Fort Thomas Ave'],'HIGH':['Highland Ave'],'TAY':['Taylor Ave'],'MAYO':['Mayo Ave'],'MONT':['N Montrose Ave'],'STER':['Sterling Ave'],'DUM':['Dumfries Ave'],'WOOD':['Woodside Pl'],
   'HART':['Hartweg Ave'],'WW':['Water Works Rd'],'LUM':['Lumley Ave'],'HOL':['Holmes Ave'],'HEN':['Henry Ave'],'MIL':['Miller Ln','N Miller Ave'],'SHAW':['N Shaw Ln']}
P={89:{'NFT':[(505,600),(505,1300),(505,1500),(1100,1868)],'TAY':[(300,1815)],'MONT':[(1525,1700)]},
   90:{'NFT':[(430,150)],'STER':[(830,815),(1060,1470)],'DUM':[(1490,800)],'WOOD':[(180,1060),(440,1520)]},
   95:{'LUM':[(940,1100),(940,1600)],'MIL':[(1235,1000),(1235,1500)],'HOL':[(363,910)],'SHAW':[(1000,417)],'HEN':[(300,230)]},
   88:{'SFT':[(300,576),(900,576),(1400,590)],'HIGH':[(80,1200),(80,1500)]},
   92:{'HART':[(1014,312)],'NFT':[(1072,1345)],'WW':[(253,214)]}}
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
def segs(names):
    o=[]
    for nm in names:
        for p in S.get(nm,[]):
            Q=np.array([merc(*q) for q in p]); o.append(np.c_[Q[:-1],Q[1:]])
    return np.vstack(o) if o else None
def dist(p,sg):
    a=sg[:,:2]; b=sg[:,2:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1); return np.hypot(*(p-(a+t[:,None]*ab)).T).min()
out={}
for n,pp in P.items():
    k=str(n); b=E[k]['base']; A=np.array(b['A']); c=np.array([b['w']/2,b['h']/2]); r=RV.get(k,{})
    L=rotm(-(r.get('rot') or 0))@A[:,:2]; c0=A[:,:2]@c+A[:,2]+[r.get('dx') or 0,r.get('dy') or 0]
    pts=[(nm,np.array(q,float)) for nm,qs in pp.items() for q in qs]; SG={nm:segs(N[nm]) for nm in pp}
    for nm in list(SG):
        if SG[nm] is None: print(n,'no TIGER for',nm); pts=[x for x in pts if x[0]!=nm]
    def cost(dth,dx,dy,ret=False):
        L2=rotm(dth)@L; tt=c0+[dx,dy]-L2@c; ds=np.array([min(dist(L2@q+tt,SG[nm]),60) for nm,q in pts]); return ds if ret else (ds**2).sum()
    d0=cost(0,0,0,True); best=(cost(0,0,0),0,0,0)
    for dth in np.arange(-4,4.1,1):
        for dx in range(-100,101,10):
            for dy in range(-100,101,10):
                c_=cost(dth,dx,dy)
                if c_<best[0]: best=(c_,dth,dx,dy)
    _,a0,x0,y0=best
    for dth in np.arange(a0-1,a0+1.1,.25):
        for dx in range(x0-10,x0+11,2):
            for dy in range(y0-10,y0+11,2):
                c_=cost(dth,dx,dy)
                if c_<best[0]: best=(c_,dth,dx,dy)
    c_,dth,dx,dy=best; ds=cost(dth,dx,dy,True)
    print(n,'pts',len(ds),'start rms %.0f m -> %.0f m'%(np.sqrt((d0**2).mean()),np.sqrt((ds**2).mean())),'dth %.2f shift (%d,%d)'%(dth,dx,dy),'per-point',np.round(ds).astype(int).tolist(),flush=True)
    out[k]=(dth,dx,dy,float(np.sqrt((ds**2).mean())))
if '--apply' in sys.argv:
    shutil.copy('work/georef_review.json','work/georef_review.bak14.json')
    for k,(dth,dx,dy,rms) in out.items():
        if k not in ("90",): print('skip',k,'(rms',round(rms),')'); continue
        r=RV.get(k,{}); r['rot']=round((r.get('rot') or 0)-dth,2); r['dx']=round((r.get('dx') or 0)+dx); r['dy']=round((r.get('dy') or 0)+dy); RV[k]=r
    json.dump(RV,open('work/georef_review.json','w'),indent=1); print('applied')
