"""Refine Bellevue sheets 45,49,55 by named-street point constraints + Ohio River bank (TIGER hydro). Fixed scale, search rot/shift."""
import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
S=load_streets('work/osm/ky_tiger.json'); F=4.673
def segs_of(name):
    out=[]
    for p in S[name]:
        P=np.array([merc(*q) for q in p]); out.append(np.c_[P[:-1],P[1:]])
    return np.vstack(out)
ns={}; exec(open('scripts/46_bd_anchor.py').read().split('GC=')[0],ns); PH0=ns['PH0']
hyd=json.load(open('work/osm/hydro_area.json')); SH=[]
for f in hyd['features']:
    if f['properties']['NAME']!='Ohio Riv': continue
    g=f['geometry']; polys=g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']]
    for poly in polys:
        for ring in poly:
            P=np.array([merc(*q) for q in ring]); SH.append(np.c_[P[:-1],P[1:]])
SH=np.vstack(SH)
def dist(pts,sg):
    a=sg[None,:,:2]; b=sg[None,:,2:]; p=pts[:,None,:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1)
    return np.sqrt(((p-(a+t[...,None]*ab))**2).sum(-1)).min(1)
D0={44:dict(st={'Dave Cowens Dr':[(320,117),(320,389),(320,700)]},sh=[(54,156),(74,311),(89,389),(105,467),(140,544)],rng=6),
   45:dict(st={'Berry Ave':[(520,192),(600,192)],'Lafayette Ave':[(344,47),(544,45)],'Ross Ave':[(624,250),(630,500)]},sh=[(27,445),(64,545),(104,650),(146,780)]),
   49:dict(st={'Washington Ave':[(300,92)],'Taylor Ave':[(200,408),(400,408),(560,405)],'Lafayette Ave':[(460,733),(560,733)]},sh=[(22,395),(62,480),(100,570),(140,660),(205,760)]),
   55:dict(st={"O Fallon Ave":[(200,60),(400,60)],'Van Voast Ave':[(200,230),(400,230)],'Ward Ave':[(200,405),(450,405)],'Foote Ave':[(200,590),(400,585)],'Washington Ave':[(250,770),(450,768)]},sh=[])}
D={k:v for k,v in D0.items() if k!=44}
FIT=json.load(open('work/newport1910_georef_fit.json')); L0s=0.1323
for n,d in D.items():
    A=np.array(FIT[str(n)]['A']); W,H=3271,3839; cpx=np.array([W/2,H/2]); c0=A[:,:2]@cpx+A[:,2]
    z=complex(0.1323,0)*np.exp(1j*(PH0+np.radians(-85.5))); L=np.array([[z.real,z.imag],[z.imag,-z.real]]); c0=A[:,:2]@cpx+A[:,2]
    pts=[];sgs=[];wt=[]
    for nm,ps in d['st'].items():
        sg=segs_of(nm)
        for p in ps: pts.append(np.array(p)*F); sgs.append(sg); wt.append(1.0)
    for p in d['sh']: pts.append(np.array(p)*F); sgs.append(SH); wt.append(0.7)
    pts=np.array(pts)
    def cost(dth,dx,dy):
        th=np.radians(dth); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); L2=R@L; t=c0+[dx,dy]-L2@cpx
        w=pts@L2.T+t; tot=0
        for i in range(len(pts)):
            dd=dist(w[i:i+1],sgs[i])[0]; tot+=wt[i]*min(dd,30)**2
        return tot
    best=(1e18,0,0,0); base=cost(0,0,0)
    for dth in np.arange(-d.get('rng',1.5),d.get('rng',1.5)+.1,1.0 if d.get('rng',1.5)>2 else .5):
        for dx in range(-40,41,5):
            for dy in range(-40,41,5):
                c=cost(dth,dx,dy)
                if c<best[0]: best=(c,dth,dx,dy)
    _,a0,x0,y0=best
    for dth in np.arange(a0-.5,a0+.6,.25):
        for dx in range(x0-10,x0+11,2):
            for dy in range(y0-10,y0+11,2):
                c=cost(dth,dx,dy)
                if c<best[0]: best=(c,dth,dx,dy)
    c,dth,dx,dy=best; print(n,'base rms',round((base/len(pts))**.5,1),'-> rms',round((c/len(pts))**.5,1),'dth',dth,'shift',dx,dy,flush=True)
    th=np.radians(dth); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]]); L2=R@L; t=c0+[dx,dy]-L2@cpx; An=np.c_[L2,t]
    b=warp(f'scans/newport1910/newport1910_s{n:04d}.jpg',An,f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
    im=cv2.imread(f'overlay/newport1910/s{n:04d}.png',cv2.IMREAD_UNCHANGED); cv2.imwrite(f'overlay/newport1910/s{n:04d}.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(f'overlay/newport1910/s{n:04d}.png')
    FIT[str(n)]=dict(A=An.tolist(),score=0.0,bounds=b,approx=False,note=f'streets+river refine dth {dth} shift {dx},{dy}')
json.dump(FIT,open('work/newport1910_georef_fit.json','w'))
