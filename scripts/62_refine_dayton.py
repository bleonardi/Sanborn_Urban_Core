"""Refine user-nudged Dayton sheets (59-62, 69, 70): isotropic scale 0.1323, then rot+shift fit to named TIGER streets near the nudged placement.
python scripts/62_refine_dayton.py [--apply]"""
import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
exec(open('scripts/56_edge_match.py').read().split("if __name__")[0])
S=load_streets('work/osm/ky_tiger.json'); F=3839/1152; cpx=np.array([3271/2,3839/2]); SC=0.1323
ORD={2:['2nd Ave','Second Ave'],3:['3rd Ave','Third Ave'],4:['4th Ave','Fourth Ave'],5:['5th Ave','Fifth Ave'],6:['6th Ave','Sixth Ave'],7:['7th Ave','Seventh Ave'],8:['8th Ave','Eighth Ave'],9:['9th Ave','Ninth Ave'],1:['1st Ave','First Ave']}
ALIAS={'Vine St':['Vine St'],'McKinney Ave':['McKinney Ave'],'O Fallon Ave':['O Fallon Ave','S O Fallon Ave'],'Walnut St':['Walnut St'],'Berry Ave':['Berry Ave','Berry St'],'Dayton Ave':['Dayton Ave']}
for n,v in ORD.items(): ALIAS['%d Av'%n]=[x for x in v if x in S]
def segs(key):
    o=[]
    for nm in ALIAS[key]:
        if nm not in S: continue
        for p in S[nm]:
            P=np.array([merc(*q) for q in p]); o.append(np.c_[P[:-1],P[1:]])
    return np.vstack(o)
def dist(p,sg):
    a=sg[:,:2]; b=sg[:,2:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1); return np.hypot(*(p-(a+t[:,None]*ab)).T).min()
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
# street points on each sheet, view coords (1152-px-high view of the 3839-px scan)
P={59:{'3 Av':[(700,392),(850,392)],'4 Av':[(150,650),(400,650)],'5 Av':[(200,885),(400,885)],'6 Av':[(150,1040),(400,1040)],'O Fallon Ave':[(30,300),(30,500)],'Walnut St':[(535,200),(535,500)],'Vine St':[(945,500),(945,700)]},
   60:{'2 Av':[(150,75),(400,75)],'3 Av':[(150,318),(400,318)],'4 Av':[(150,547),(400,547)],'5 Av':[(150,790),(400,790)],'Vine St':[(85,350),(85,520),(85,700)],'McKinney Ave':[(940,420),(940,650)]},
   61:{'2 Av':[(470,197)],'3 Av':[(470,347)],'4 Av':[(470,583)],'5 Av':[(470,843)],'6 Av':[(480,1100)],'Dayton Ave':[(450,300),(450,500),(450,700),(450,900)],'McKinney Ave':[(30,400),(30,700)],'Berry Ave':[(950,600),(950,800)]},
   62:{'2 Av':[(200,315),(700,315)],'3 Av':[(450,582),(800,582)],'4 Av':[(500,843),(850,843)],'Berry Ave':[(330,690)]},
   69:{'6 Av':[(410,40)],'8 Av':[(480,372)],'9 Av':[(260,905)],'Vine St':[(45,300),(45,700)],'McKinney Ave':[(930,500),(930,800)]},
   70:{'6 Av':[(460,50)],'7 Av':[(460,272)],'8 Av':[(455,440)],'9 Av':[(450,700)],'Dayton Ave':[(450,150),(455,400),(470,800)],'McKinney Ave':[(25,300),(25,450)],'Berry Ave':[(950,600),(950,800)]}}
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra','newport1910_georef_fit'): G.update(json.load(open(f'work/{f}.json')))
RV=json.load(open('work/georef_review.json')); FT=json.load(open('work/newport1910_georef_fit.json'))
out={}
for n,pts_ in P.items():
    k=str(n); A=np.array(G[k]['A']); r=RV.get(k,{}); L=A[:,:2]
    # user nudge about sheet centre
    L=rotm(-(r.get('rot') or 0))@L; c0=np.array(A[:,:2]@cpx+A[:,2])+[r.get('dx') or 0,r.get('dy') or 0]
    U,s,Vt=np.linalg.svd(L); L=SC*(U@Vt)                       # isotropic scale, keep rotation/handedness
    SG={nm:segs(nm) for nm in pts_ if len(ALIAS[nm])}; pts=[(nm,np.array(p)*F) for nm,ps in pts_.items() if nm in SG for p in ps]
    def cost(dth,dx,dy,ret=False):
        L2=rotm(dth)@L; tt=c0+[dx,dy]-L2@cpx; ds=np.array([min(dist(L2@p+tt,SG[nm]),25) for nm,p in pts]); return ds if ret else (ds**2).sum()
    d0=cost(0,0,0,True); best=(cost(0,0,0),0,0,0)
    for dth in np.arange(-6,6.1,1):
        for dx in range(-45,46,5):
            for dy in range(-45,46,5):
                c=cost(dth,dx,dy)
                if c<best[0]: best=(c,dth,dx,dy)
    _,a0,x0,y0=best
    for dth in np.arange(a0-1,a0+1.1,.25):
        for dx in range(x0-5,x0+6,1):
            for dy in range(y0-5,y0+6,1):
                c=cost(dth,dx,dy)
                if c<best[0]: best=(c,dth,dx,dy)
    c,dth,dx,dy=best; ds=cost(dth,dx,dy,True)
    print(n,'start rms %.1f -> fit rms %.1f'%((np.mean(d0**2))**.5,(c/len(ds))**.5),'dth',dth,'shift',dx,dy,'n',len(ds),'max',int(ds.max()),flush=True)
    rms=(c/len(ds))**.5
    if n==62: dth,dx,dy=0,0,0; print('  62: fit hit the window edge -> keeping the user nudge (isotropic scale only)'); rms=99   # unreliable street fit
    L2=rotm(dth)@L; out[k]=(np.c_[L2,c0+[dx,dy]-L2@cpx],rms)
if '--apply' in sys.argv:
    for k,(An,rms) in out.items():
        n=int(k); b=warp(f'scans/newport1910/newport1910_s{n:04d}.jpg',An,f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
        im=cv2.imread(f'overlay/newport1910/s{n:04d}.png',cv2.IMREAD_UNCHANGED); cv2.imwrite(f'overlay/newport1910/s{n:04d}.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(f'overlay/newport1910/s{n:04d}.png')
        FT[k]=dict(A=An.tolist(),score=0.0,bounds=b,approx=bool(rms>10),note=(f'user nudge baked, isotropic scale, street fit rms {rms:.1f} m' if rms<99 else 'user nudge baked, isotropic scale; street fit unreliable (too few streets)'))
        RV.setdefault(k,{}).update(dx=0,dy=0,rot=0)
    json.dump(FT,open('work/newport1910_georef_fit.json','w')); json.dump(RV,open('work/georef_review.json','w'),indent=1); print('applied')
