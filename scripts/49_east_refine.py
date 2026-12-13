"""Newport east of Park Ave (5,6,14,15,16): bake checker nudges, then refine rot/shift on named-street point constraints (clipped 30 m)."""
import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
S=load_streets('work/osm/ky_tiger.json'); F=4.673; W,H=3271,3839; cpx=np.array([W/2,H/2])
def segs_of(nm):
    out=[]
    for p in S[nm]:
        P=np.array([merc(*q) for q in p]); out.append(np.c_[P[:-1],P[1:]])
    return np.vstack(out)
def dist(p,sg):
    a=sg[:,:2]; b=sg[:,2:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1)
    return np.sqrt(((p-(a+t[:,None]*ab))**2).sum(-1)).min()
D={5:dict(st={'E 2nd St':[(250,245),(580,245)],'E 3rd St':[(250,425),(580,425)],'Lexington Ave':[(250,603),(580,603)],'E 4th St':[(250,790),(580,790)],'Park Ave':[(185,430),(178,490)],'Berry Ave':[(655,430),(655,500)]},R=14,sh=60),
   6:dict(st={'E 2nd St':[(150,238),(400,238)],'E 3rd St':[(100,418),(400,418)],'Lexington Ave':[(100,605),(300,605)],'E 4th St':[(100,790),(150,790)],'Berry Ave':[(30,470)]},R=14,sh=60),
   14:dict(st={'Linden Ave':[(220,270),(520,262)],'Maple Ave':[(520,458),(590,458)],'Park Ave':[(350,752),(450,748)],'E 6th St':[(628,300),(628,650)]},R=14,sh=60),
   15:dict(st={'E 6th St':[(45,400),(45,650)],'E 7th St':[(386,400),(386,650)],'E 8th St':[(659,420),(659,650)],'Oak Ave':[(200,152),(500,152)],'Linden Ave':[(200,352),(500,352)],'Maple Ave':[(200,552),(500,552)],'Park Ave':[(200,752),(500,752)]},R=6,sh=100),
   16:dict(st={'E 8th St':[(42,450),(42,650)],'E 9th St':[(385,450),(385,650)],'Linden Ave':[(150,350),(300,350)],'Maple Ave':[(150,552),(300,552)],'Park Ave':[(150,752),(300,752)]},R=6,sh=100)}
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra'): G.update(json.load(open(f'work/{f}.json')))
EX=json.load(open('work/newport1910_georef_extra.json')); RV=json.load(open('work/georef_review.json'))
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
for n,d in D.items():
    A=np.array(G[str(n)]['A']); r=RV.get(str(n),{}); L=rotm(-r.get('rot',0))@A[:,:2]; c0=A[:,:2]@cpx+A[:,2]+[r.get('dx',0),r.get('dy',0)]
    pts=[];sgs=[]
    for nm,ps in d['st'].items():
        if nm not in S: print('missing',nm); continue
        sg=segs_of(nm)
        for p in ps: pts.append(np.array(p)*F); sgs.append(sg)
    pts=np.array(pts)
    def cost(dth,dx,dy,ret=False):
        L2=rotm(dth)@L; t=c0+[dx,dy]-L2@cpx; w=pts@L2.T+t; ds=np.array([min(dist(w[i],sgs[i]),30) for i in range(len(pts))]); return (ds**2).sum() if not ret else ds
    base=cost(0,0,0); best=(base,0,0,0); R_,SH=d['R'],d['sh']
    for dth in np.arange(-R_,R_+.1,1.0):
        for dx in range(-SH,SH+1,8):
            for dy in range(-SH,SH+1,8):
                c=cost(dth,dx,dy)
                if c<best[0]: best=(c,dth,dx,dy)
    _,a0,x0,y0=best
    for dth in np.arange(a0-1,a0+1.1,.25):
        for dx in range(x0-8,x0+9,2):
            for dy in range(y0-8,y0+9,2):
                c=cost(dth,dx,dy)
                if c<best[0]: best=(c,dth,dx,dy)
    c,dth,dx,dy=best; ds=cost(dth,dx,dy,True)
    print(n,'rms',round((base/len(pts))**.5,1),'->',round((c/len(pts))**.5,1),'dth',dth,'shift',dx,dy,'resid',np.round(ds,0).astype(int).tolist(),flush=True)
    L2=rotm(dth)@L; t=c0+[dx,dy]-L2@cpx; An=np.c_[L2,t]
    b=warp(f'scans/newport1910/newport1910_s{n:04d}.jpg',An,f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
    im=cv2.imread(f'overlay/newport1910/s{n:04d}.png',cv2.IMREAD_UNCHANGED); cv2.imwrite(f'overlay/newport1910/s{n:04d}.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(f'overlay/newport1910/s{n:04d}.png')
    EX[str(n)]=dict(A=An.tolist(),score=0.0,bounds=b,approx=False,note=f'street-name refine from user nudge: dth {dth} shift {dx},{dy}')
    RV.setdefault(str(n),{}).update(dx=0,dy=0,rot=0)
json.dump(EX,open('work/newport1910_georef_extra.json','w')); json.dump(RV,open('work/georef_review.json','w'))
