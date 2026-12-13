import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
exec(open('scripts/56_edge_match.py').read().split("if __name__")[0])
S=load_streets('work/osm/ky_tiger.json'); F=3839/1152; cpx=np.array([3271/2,3839/2])
print([n for n in S if any(k in n for k in ('4th','5th','6th','7th','Washington','Overton','Monroe','Park Ave'))])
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
P={'E 4th St':[(120,40),(520,40),(700,40)],'E 5th St':[(120,293),(520,293),(640,293)],'E 6th St':[(120,640),(520,640),(900,640)],'E 7th St':[(120,1132),(520,1132),(800,1132)],
   'Washington Ave':[(38,330),(38,520),(38,900)],'Overton St':[(380,420),(380,560),(380,900)],'Monroe St':[(672,720),(672,950)],'Park Ave':[(932,760),(932,900)]}
A0=np.array(G['13']['A']); L=A0[:,:2]; c0=L@cpx+A0[:,2]
pts=[(nm,np.array(p)*F) for nm,ps in P.items() for p in ps]; SG={nm:segs(nm) for nm in P}
def cost(dth,dx,dy,ret=False):
    L2=rotm(dth)@L; tt=c0+[dx,dy]-L2@cpx; ds=np.array([min(dist(L2@p+tt,SG[nm]),30) for nm,p in pts]); return ds if ret else (ds**2).sum()
print('current',np.round(cost(0,0,0,True)).astype(int).tolist(),'rms',round((cost(0,0,0)/len(pts))**.5,1))
best=(cost(0,0,0),0,0,0)
for dth in np.arange(-4,4.1,1):
    for dx in range(-60,61,6):
        for dy in range(-60,61,6):
            c_=cost(dth,dx,dy)
            if c_<best[0]: best=(c_,dth,dx,dy)
_,a0,x0,y0=best
for dth in np.arange(a0-1,a0+1.1,.25):
    for dx in range(x0-6,x0+7,2):
        for dy in range(y0-6,y0+7,2):
            c_=cost(dth,dx,dy)
            if c_<best[0]: best=(c_,dth,dx,dy)
c_,dth,dx,dy=best; ds=cost(dth,dx,dy,True); print('fit rms',round((c_/len(ds))**.5,1),'dth',dth,'shift',dx,dy,np.round(ds).astype(int).tolist())
if '--apply' in sys.argv:
    L2=rotm(dth)@L; An=np.c_[L2,c0+[dx,dy]-L2@cpx]
    b=warp('scans/newport1910/newport1910_s0013.jpg',An,'overlay/newport1910/s0013.png',mpp=0.3)
    im=cv2.imread('overlay/newport1910/s0013.png',cv2.IMREAD_UNCHANGED); cv2.imwrite('overlay/newport1910/s0013.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove('overlay/newport1910/s0013.png')
    FT=json.load(open('work/newport1910_georef_fit.json')); FT['13']=dict(A=An.tolist(),score=0.0,bounds=b,approx=False,note=f'street fit E4-7th/Washington/Overton/Monroe/Park; rms {(c_/len(ds))**.5:.1f}')
    json.dump(FT,open('work/newport1910_georef_fit.json','w')); print('applied')
