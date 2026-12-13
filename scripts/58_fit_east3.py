import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
exec(open('scripts/56_edge_match.py').read().split("if __name__")[0])
S=load_streets('work/osm/ky_tiger.json'); F=4.673; cpx=np.array([3271/2,3839/2])
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra','newport1910_georef_fit'): G.update(json.load(open(f'work/{f}.json')))
EX=json.load(open('work/newport1910_georef_extra.json')); kf=json.load(open('work/key_fit.json')); z=complex(*kf['z']); t=complex(*kf['t'])
LAB={34:(759,641),39:(675,690),40:(697,740)}
def segs(nm):
    o=[]
    for p in S[nm]:
        P=np.array([merc(*q) for q in p]); o.append(np.c_[P[:-1],P[1:]])
    return np.vstack(o)
def dist(p,sg):
    a=sg[:,:2]; b=sg[:,2:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1); return np.hypot(*(p-(a+t[:,None]*ab)).T).min()
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
L16=np.array(G['16']['A'])[:,:2]
M39,_,_=match(16,39); L39=L16@M39[:,:2]
Ls={39:L39}
for n in (40,34): M,_,_=match(39,n); Ls[n]=L39@M[:,:2]
P={39:{'Park Ave':[(150,732),(334,733),(550,730)],'Vine St':[(200,558),(450,556)],'Center St':[(362,620),(362,690)],'E 10th St':[(29,330),(29,450)]},
   40:{'Vine St':[(100,548),(220,548)],'Park Ave':[(170,744),(300,738)],'Spring St':[(360,527)]},
   34:{'N Grand Ave':[(120,640),(300,690)],'Bonnie Leslie Ave':[(330,330),(310,400)]}}
for n in (39,40,34):
    c=z*complex(*(LAB[n][0],-LAB[n][1]))+t; c0=np.array([c.real,c.imag]); L=Ls[n]
    pts=[(nm,np.array(p)*F) for nm,ps in P[n].items() if nm in S for p in ps]; SG={nm:segs(nm) for nm in P[n] if nm in S}
    def cost(dth,dx,dy,ret=False):
        L2=rotm(dth)@L; tt=c0+[dx,dy]-L2@cpx; ds=np.array([min(dist(L2@p+tt,SG[nm]),40) for nm,p in pts]); return ds if ret else (ds**2).sum()
    b0=cost(0,0,0); best=(b0,0,0,0)
    for dth in np.arange(-6,6.1,2):
        for dx in range(-300,301,12):
            for dy in range(-300,301,12):
                c_=cost(dth,dx,dy)
                if c_<best[0]: best=(c_,dth,dx,dy)
    _,a0,x0,y0=best
    for dth in np.arange(a0-2,a0+2.1,.5):
        for dx in range(x0-12,x0+13,3):
            for dy in range(y0-12,y0+13,3):
                c_=cost(dth,dx,dy)
                if c_<best[0]: best=(c_,dth,dx,dy)
    c_,dth,dx,dy=best; ds=cost(dth,dx,dy,True); print(n,'rms',round((c_/len(ds))**.5,1),'dth',dth,'shift',dx,dy,np.round(ds).astype(int).tolist(),flush=True)
    L2=rotm(dth)@L; An=np.c_[L2,c0+[dx,dy]-L2@cpx]
    b=warp(f'scans/newport1910/newport1910_s{n:04d}.jpg',An,f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
    im=cv2.imread(f'overlay/newport1910/s{n:04d}.png',cv2.IMREAD_UNCHANGED); cv2.imwrite(f'overlay/newport1910/s{n:04d}.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(f'overlay/newport1910/s{n:04d}.png')
    EX[str(n)]=dict(A=An.tolist(),score=0.0,bounds=b,approx=True,note=f'street fit near key prior, rotation from sheet-edge match to 16/39; rms {(c_/len(ds))**.5:.1f}')
json.dump(EX,open('work/newport1910_georef_extra.json','w'))
