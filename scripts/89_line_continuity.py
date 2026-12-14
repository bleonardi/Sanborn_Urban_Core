"""Edge-continuity alignment of east 1950 sheets: long ink lines (streets/lot lines) that leave one sheet must continue collinearly on its neighbour.
Per-sheet corrections (rot about centre, dx, dy) solved by robust least squares with a prior to the current (nudged) poses.
python scripts/89_line_continuity.py [--apply]"""
import sys,json,shutil,itertools,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import merc
E=json.load(open('work/newport1950_georef_east.json')); RV=json.load(open('work/georef_review.json'))
ANCH={'88':4.0,'90':3.0}      # street-fitted sheets: stronger prior (x)
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
lsd=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
SEG={}; POSE={}
for k in sorted(E,key=int):
    ov=cv2.imread(f'overlay/newport1950/s{int(k):04d}.webp',cv2.IMREAD_UNCHANGED); h,w=ov.shape[:2]
    bw,bs,be,bn=E[k]['bounds']; x0,y0=merc(bw,bs); x1,y1=merc(be,bn); mpp=(x1-x0)/w
    al=cv2.erode((ov[...,3]>200).astype(np.uint8),np.ones((3,3),np.uint8),iterations=int(40/ mpp/ 1.0/ 1.0*0+60))
    g=cv2.cvtColor(ov[...,:3],cv2.COLOR_BGR2GRAY); hsv=cv2.cvtColor(ov[...,:3],cv2.COLOR_BGR2HSV)
    bh=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    ink=((bh>28)&(hsv[...,1]<110)&(al>0)).astype(np.uint8)*255          # locally dark, uncoloured
    ink=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    L=lsd.detect(ink)[0]; L=np.zeros((0,1,4)) if L is None else np.asarray(L).reshape(-1,1,4)
    S=[]
    for (xa,ya,xb,yb) in L[:,0,:]:
        ln=np.hypot(xb-xa,yb-ya)*mpp
        if ln<35: continue
        S.append([x0+xa*mpp,y1-ya*mpp,x0+xb*mpp,y1-yb*mpp,ln])
    cen=np.array([(x0+x1)/2,(y0+y1)/2]); r=RV.get(k,{})
    # nudge: rotate world coords about centre (CSS clockwise rot => -rot ccw), then shift
    R=rotm(-(r.get('rot') or 0)); sh=np.array([r.get('dx') or 0,r.get('dy') or 0])
    S=np.array(S).reshape(-1,5)
    for i in (0,2): pass
    P0=(R@(S[:,:2]-cen).T).T+cen+sh; P1=(R@(S[:,2:4]-cen).T).T+cen+sh
    SEG[k]=(P0,P1,S[:,4]); POSE[k]=(cen+sh,al>0,x0,y1,mpp,R,cen,sh)
    print(k,'segments',len(S),flush=True)
ids=sorted(SEG,key=int); ix={k:i for i,k in enumerate(ids)}
def dilated_mask_dist(a,b):   # min distance between footprints via segment-end proximity (coarse): centre distance test
    return np.hypot(*(POSE[a][0]-POSE[b][0]))
cons=[]   # (a,b,pa,pb,normal)
for a,b in itertools.combinations(ids,2):
    if dilated_mask_dist(a,b)>900: continue
    A0,A1,AL=SEG[a]; B0,B1,BL=SEG[b]
    da=(A1-A0)/AL[:,None]; db=(B1-B0)/BL[:,None]
    for i in range(len(AL)):
        ang=np.abs(da[i]@db.T)>np.cos(np.radians(3))               # near-parallel
        j_idx=np.where(ang)[0]
        if not len(j_idx): continue
        n=np.array([-da[i,1],da[i,0]])
        for j in j_idx:
            ma=(A0[i]+A1[i])/2; mb=(B0[j]+B1[j])/2
            lat=n@(mb-ma); along=da[i]@(mb-ma)
            # gap along the line between the two segments' extents
            gap=abs(along)-(AL[i]+BL[j])/2
            if abs(lat)<30 and -5<gap<70:
                cons.append((a,b,ma,mb,n,lat,min(AL[i],BL[j])))
print(len(cons),'raw line pairs')
# keep, per sheet pair, only pairs consistent with the median lateral offset direction? robust solve handles outliers
n=len(ids); rows=[];rhs=[];wts=[]
for a,b,ma,mb,nn,lat,ln in cons:
    r=np.zeros(3*n)
    for k,p,s in ((a,ma,-1),(b,mb,1)):
        c=POSE[k][0]; J=np.array([-(p-c)[1],(p-c)[0]])*np.pi/180   # metres per degree
        i=3*ix[k]; r[i]+=s*(nn@J); r[i+1]+=s*nn[0]; r[i+2]+=s*nn[1]
    rows.append(r); rhs.append(-lat); wts.append(min(ln,150)/100)
Rm=np.array(rows); y=np.array(rhs); w0=np.array(wts)
pri=[];
for k in ids:
    i=3*ix[k]; s=ANCH.get(k,1.0)
    for j,wp in ((0,0.6*s),(1,0.06*s),(2,0.06*s)):     # 1 deg ~ 0.6 'metre-equivalents'; 10 m shift ~ 0.6
        r=np.zeros(3*n); r[i+j]=wp; pri.append(r)
Pm=np.array(pri); x=np.zeros(3*n); w=w0.copy()
for it in range(12):
    Aw=np.vstack([Rm*w[:,None],Pm]); bw_=np.r_[y*w,np.zeros(len(Pm))]
    x=np.linalg.lstsq(Aw,bw_,rcond=None)[0]; res=Rm@x-y
    s=max(1.4826*np.median(np.abs(res)),1.0); w=w0*np.minimum(1,(2.0*s)/np.maximum(np.abs(res),1e-6))
print('residual (m) median %.1f -> after %.1f ; inliers(<8m) %d/%d'%(np.median(np.abs(-y)),np.median(np.abs(Rm@x-y)),int((np.abs(Rm@x-y)<8).sum()),len(y)))
cnt={k:sum(1 for c in cons if k in (c[0],c[1])) for k in ids}
new={}
for k in ids:
    i=3*ix[k]; th,dx,dy=x[i:i+3]; print(f'sheet {k:>3}: rot {th:+.2f} deg, shift ({dx:+.0f},{dy:+.0f}) m   ({cnt[k]} line pairs)'); new[k]=(th,dx,dy)
if '--apply' in sys.argv:
    shutil.copy('work/georef_review.json','work/georef_review.bak16.json')
    for k,(th,dx,dy) in new.items():
        if cnt[k]<6: continue
        r=RV.get(k,{}); r['rot']=round((r.get('rot') or 0)-th,2); r['dx']=round((r.get('dx') or 0)+dx); r['dy']=round((r.get('dy') or 0)+dy); RV[k]=r
    json.dump(RV,open('work/georef_review.json','w'),indent=1); print('applied (sheets with >=6 line pairs)')
