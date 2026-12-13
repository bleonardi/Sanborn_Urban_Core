import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
F=4.673; W,H=3271,3839; cpx=np.array([W/2,H/2]); S=load_streets('work/osm/ky_tiger.json')
EX=json.load(open('work/newport1910_georef_extra.json')); A0=np.array(EX['14']['A']); L0=A0[:,:2]; c0=L0@cpx+A0[:,2]
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
def segs(nm):
    o=[]
    for p in S[nm]:
        P=np.array([merc(*q) for q in p]); o.append(np.c_[P[:-1],P[1:]])
    return np.vstack(o)
def dist(p,sg):
    a=sg[:,:2]; b=sg[:,2:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1); return np.hypot(*(p-(a+t[:,None]*ab)).T).min()
P={'E 6th St':[(628,200),(628,300),(628,500),(628,650)],'Park Ave':[(300,755),(450,748),(560,740)],'Linden Ave':[(220,270),(380,266),(520,262)],'Maple Ave':[(520,458),(590,458)]}
SG={k:segs(k) for k in P}; pts=[(k,np.array(p)*F) for k,v in P.items() for p in v]
def cost(dth,sc,dx,dy,ret=False):
    L=rotm(dth)@L0*sc; t=c0+[dx,dy]-L@cpx; ds=np.array([min(dist(L@p+t,SG[k]),30) for k,p in pts]); return ds if ret else (ds**2).sum()
b0=cost(0,1,0,0); best=(b0,0,1,0,0)
for dth in np.arange(-10,3.1,.5):
  for sc in (.99,1,1.01):
    for dx in range(-24,25,4):
      for dy in range(-24,25,4):
        c=cost(dth,sc,dx,dy)
        if c<best[0]: best=(c,dth,sc,dx,dy)
_,a,s,x,y=best
for dth in np.arange(a-.5,a+.6,.125):
  for sc in np.arange(s-.01,s+.011,.0025):
    for dx in range(x-3,x+4):
      for dy in range(y-3,y+4):
        c=cost(dth,sc,dx,dy)
        if c<best[0]: best=(c,dth,sc,dx,dy)
c,dth,sc,dx,dy=best; n=len(pts); print('rms',round((b0/n)**.5,1),'->',round((c/n)**.5,1),'dth',dth,'scale',round(sc,4),'shift',dx,dy); print(np.round(cost(dth,sc,dx,dy,True)).astype(int).tolist())
if '--apply' in sys.argv:
    L=rotm(dth)@L0*sc; An=np.c_[L,c0+[dx,dy]-L@cpx]
    b=warp('scans/newport1910/newport1910_s0014.jpg',An,'overlay/newport1910/s0014.png',mpp=0.3)
    im=cv2.imread('overlay/newport1910/s0014.png',cv2.IMREAD_UNCHANGED); cv2.imwrite('overlay/newport1910/s0014.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove('overlay/newport1910/s0014.png')
    EX['14']=dict(A=An.tolist(),score=0.0,bounds=b,approx=False,note=f'street refit dth {dth} scale {sc:.4f} shift {dx},{dy}'); json.dump(EX,open('work/newport1910_georef_extra.json','w')); print('applied')
