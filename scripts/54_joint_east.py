"""Joint refinement of 14,15,16 starting from the user's checker nudges: (a) shared streets collinear across sheets, (b) match TIGER named streets. Small local moves only."""
import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
F=4.673; cpx=np.array([3271/2,3839/2]); S=load_streets('work/osm/ky_tiger.json')
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra'): G.update(json.load(open(f'work/{f}.json')))
EX=json.load(open('work/newport1910_georef_extra.json')); RV=json.load(open('work/georef_review.json'))
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
def segs(nm):
    o=[]
    for p in S[nm]:
        P=np.array([merc(*q) for q in p]); o.append(np.c_[P[:-1],P[1:]])
    return np.vstack(o)
def closest(p,sg):
    a=sg[:,:2]; b=sg[:,2:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1); q=a+t[:,None]*ab; d=np.hypot(*(p-q).T); i=d.argmin(); v=ab[i]/np.hypot(*ab[i]); n=np.array([-v[1],v[0]]); return abs((p-a[i])@n) if 0<t[i]<1 or True else d[i]
def base(n):
    A=np.array(G[str(n)]['A']); r=RV.get(str(n),{}); L=rotm(-r.get('rot',0))@A[:,:2]; c=A[:,:2]@cpx+A[:,2]+[r.get('dx',0),r.get('dy',0)]; return L,c
PT={5:{'Park Ave':[(185,430),(178,490)],'Lexington Ave':[(250,603),(580,603)],'E 4th St':[(250,790),(580,790)],'E 3rd St':[(250,425),(580,425)]},
 14:{'E 6th St':[(628,200),(628,300),(628,500),(628,650)],'Park Ave':[(300,755),(450,748),(560,740)],'Linden Ave':[(220,270),(380,266),(520,262)],'Maple Ave':[(520,458),(590,458)]},
 15:{'E 6th St':[(45,400),(45,650)],'E 7th St':[(386,400),(386,650)],'E 8th St':[(659,420),(659,650)],'Oak Ave':[(200,152),(500,152)],'Linden Ave':[(200,352),(500,352)],'Maple Ave':[(200,552),(500,552)],'Park Ave':[(200,752),(500,752)]},
 16:{'E 8th St':[(42,450),(42,650)],'E 9th St':[(385,450),(385,650)],'Linden Ave':[(150,350),(300,350)],'Maple Ave':[(150,552),(300,552)],'Park Ave':[(150,752),(300,752)]}}
SG={nm:segs(nm) for d in PT.values() for nm in d}; B={n:base(n) for n in PT}
def tf(n,p):
    L,c=B[n]
    if n in (5,): return L,c
    th,g,dx,dy=p; Lc=np.c_[rotm(th)@L[:,0],rotm(th+g)@L[:,1]] if n==14 else rotm(th)@L; return Lc,c+[dx,dy]
def world(n,p,pr):
    L,c=tf(n,pr[n]); t=c-L@cpx; return {nm:[L@(np.array(q)*F)+t for q in ps] for nm,ps in PT[n].items()}
def cost(pr,ret=False):
    W={n:world(n,PT[n],pr) for n in PT}; tot=0; tig=0; con=0
    for n in W:
        for nm,ws in W[n].items():
            for w in ws: tig+=min(closest(w,SG[nm]),25)**2
    streets={}
    for n in W:
        for nm,ws in W[n].items(): streets.setdefault(nm,[]).extend(ws)
    for nm,ws in streets.items():
        if len({n for n in W if nm in W[n]})<2: continue
        X=np.array(ws); c=X.mean(0); d=np.linalg.svd(X-c)[2][0]; nr=np.array([-d[1],d[0]]); con+=(((X-c)@nr)**2).sum()
    pen=sum(0.5*(p[0]**2)+0.5*(p[1]**2 if n==14 else 0)+0.002*(p[2]**2+p[3]**2) for n,p in pr.items() if n!=5)
    return (tig,con,pen) if ret else tig+2*con+pen
pr={5:(0,0,0,0),14:(0,0,0,0),15:(0,0,0,0),16:(0,0,0,0)}; c0=cost(pr,True); print('start tiger/consist/pen',[round(x) for x in c0])
for rnd in range(4):
    for n in (14,15,16):
        best=(cost(pr),pr[n]); th0,g0,dx0,dy0=pr[n]; step=[.5,.25,.1,.05][rnd]; ss=[6,3,2,1][rnd]
        for th in np.arange(th0-1.5*step,th0+1.6*step,step):
            for g in ([g0] if n!=14 else np.arange(g0-1.5*step,g0+1.6*step,step)):
                for dx in np.arange(dx0-ss*2,dx0+ss*2+.1,ss):
                    for dy in np.arange(dy0-ss*2,dy0+ss*2+.1,ss):
                        q=dict(pr); q[n]=(th,g,dx,dy); c=cost(q)
                        if c<best[0]: best=(c,(th,g,dx,dy))
        pr[n]=best[1]
c1=cost(pr,True); print('end tiger/consist/pen',[round(x) for x in c1]); print({n:tuple(round(float(v),2) for v in p) for n,p in pr.items()})
if '--apply' in sys.argv:
    for n in (14,15,16):
        L,c=tf(n,pr[n]); An=np.c_[L,c-L@cpx]
        b=warp(f'scans/newport1910/newport1910_s{n:04d}.jpg',An,f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
        im=cv2.imread(f'overlay/newport1910/s{n:04d}.png',cv2.IMREAD_UNCHANGED); cv2.imwrite(f'overlay/newport1910/s{n:04d}.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(f'overlay/newport1910/s{n:04d}.png')
        EX[str(n)]=dict(A=An.tolist(),score=0.0,bounds=b,approx=False,note='joint street refine from user nudge'); RV[str(n)].update(dx=0,dy=0,rot=0)
    json.dump(EX,open('work/newport1910_georef_extra.json','w')); json.dump(RV,open('work/georef_review.json','w')); print('applied')
