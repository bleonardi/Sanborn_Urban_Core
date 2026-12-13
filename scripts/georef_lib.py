"""Georeferencing helpers: TIGER street intersections, affine fit in Web Mercator, warp, overlay check."""
import json, math, os, numpy as np, cv2
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R=6378137.0
def merc(lon,lat): return R*math.radians(lon), R*math.log(math.tan(math.pi/4+math.radians(lat)/2))
def unmerc(x,y): return math.degrees(x/R), math.degrees(2*math.atan(math.exp(y/R))-math.pi/2)
def load_streets(fn='work/osm/newport_tiger.json'):
    S={}
    for f in json.load(open(os.path.join(ROOT,fn))):
        for p in f['paths']: S.setdefault(f['name'],[]).append(p)
    return S
def _seg(a,b,c,d):
    r=(b[0]-a[0],b[1]-a[1]); s=(d[0]-c[0],d[1]-c[1]); den=r[0]*s[1]-r[1]*s[0]
    if abs(den)<1e-15: return None
    t=((c[0]-a[0])*s[1]-(c[1]-a[1])*s[0])/den; u=((c[0]-a[0])*r[1]-(c[1]-a[1])*r[0])/den
    return (a[0]+t*r[0],a[1]+t*r[1]) if -0.02<=t<=1.02 and -0.02<=u<=1.02 else None
def intersect(S,n1,n2):
    pts=[]
    for p in S[n1]:
        for q in S[n2]:
            for i in range(len(p)-1):
                for j in range(len(q)-1):
                    x=_seg(p[i],p[i+1],q[j],q[j+1])
                    if x: pts.append(x)
    if not pts: raise KeyError((n1,n2))
    return tuple(np.mean(pts,axis=0))
def fit(gcps,kind='affine'):
    """gcps: [(px,py,lon,lat)] -> 2x3 matrix mapping pixel -> mercator (x,y). Uses affine (>=3) or similarity."""
    P=np.array([[g[0],g[1]] for g in gcps],np.float64); M=np.array([merc(g[2],g[3]) for g in gcps])
    if kind=='sim':
        A,_=cv2.estimateAffinePartial2D(P,M,method=cv2.LMEDS); 
    else:
        A=np.linalg.lstsq(np.c_[P,np.ones(len(P))],M,rcond=None)[0].T
    res=(np.c_[P,np.ones(len(P))]@A.T-M); return A, np.hypot(res[:,0],res[:,1])
def px_of(A,lon,lat):
    x,y=merc(lon,lat); B=np.vstack([A,[0,0,1]]); p=np.linalg.solve(B,[x,y,1]); return p[0],p[1]
def overlay_check(img_path,A,S,out,names=None,scale=1.0):
    im=cv2.imread(img_path); h,w=im.shape[:2]
    for n,paths in S.items():
        if names and n not in names: continue
        for p in paths:
            pts=np.array([px_of(A,lo,la) for lo,la in p]); 
            if (pts[:,0].max()<0 or pts[:,0].min()>w or pts[:,1].max()<0 or pts[:,1].min()>h): continue
            cv2.polylines(im,[np.round(pts).astype(np.int32)],False,(255,0,0),2)
            c=np.round(pts[len(pts)//2]).astype(int)
            if 0<=c[0]<w and 0<=c[1]<h: cv2.putText(im,n,tuple(c),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)
    cv2.imwrite(out,cv2.resize(im,None,fx=scale,fy=scale))
def warp(img_path,A,out_png,mpp=0.5,mask=()):
    """Warp pixel image to north-up RGBA PNG in Web Mercator; returns bounds (lon_w,lat_s,lon_e,lat_n)."""
    im=cv2.imread(img_path); h,w=im.shape[:2]
    corners=np.array([[0,0],[w,0],[w,h],[0,h]],np.float64)
    m=(np.c_[corners,np.ones(4)]@A.T); x0,y0=m[:,0].min(),m[:,1].min(); x1,y1=m[:,0].max(),m[:,1].max()
    W=int((x1-x0)/mpp); H=int((y1-y0)/mpp)
    # pixel->output px: ox=(X-x0)/mpp, oy=(y1-Y)/mpp
    T=np.array([[1/mpp,0,-x0/mpp],[0,-1/mpp,y1/mpp],[0,0,1]]); B=np.vstack([A,[0,0,1]]); M=(T@B)[:2]
    a=cv2.cvtColor(im,cv2.COLOR_BGR2BGRA); a[...,3]=255
    for mk in mask:   # transparent inset regions (px of the scan): (x0,y0,x1,y1) rect or list of (x,y) polygon points
        if len(mk)==4 and not hasattr(mk[0],'__len__'): a[mk[1]:mk[3],mk[0]:mk[2],3]=0
        else:
            al=np.ascontiguousarray(a[...,3]); cv2.fillPoly(al,[np.array(mk,np.int32)],0); a[...,3]=al
    o=cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_AREA if mpp>1 else cv2.INTER_LINEAR,borderValue=(0,0,0,0))
    cv2.imwrite(out_png,o); w0,s0=unmerc(x0,y0); e0,n0=unmerc(x1,y1); return [w0,s0,e0,n0]
