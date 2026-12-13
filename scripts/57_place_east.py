import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
exec(open('scripts/56_edge_match.py').read().split("if __name__")[0])
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra','newport1910_georef_fit'): G.update(json.load(open(f'work/{f}.json')))
EX=json.load(open('work/newport1910_georef_extra.json'))
def A3(n): return np.vstack([np.array(G[str(n)]['A']),[0,0,1]])
def via(a,b):
    M,ng,ni=match(a,b); T=np.vstack([M,[0,0,1]]); return A3(a)@T,ni
W,H=3271,3839; corners=np.array([[0,0,1],[W,0,1],[W,H,1],[0,H,1],[W/2,H/2,1]]).T
A39a,n1=via(16,39); A39b,n2=via(28,39)
ca=(A39a@corners)[:2].T; cb=(A39b@corners)[:2].T; print('39 via 16 (inl',n1,') vs via 28 (inl',n2,') corner disagreement m',np.round(np.hypot(*(ca-cb).T),1).tolist())
# weight by inliers
A39=(A39a*n1+A39b*n2)/(n1+n2)
G['39']=dict(A=A39[:2].tolist())
def put(n,A,note,approx=True):
    b=warp(f'scans/newport1910/newport1910_s{n:04d}.jpg',A[:2],f'overlay/newport1910/s{n:04d}.png',mpp=0.3)
    im=cv2.imread(f'overlay/newport1910/s{n:04d}.png',cv2.IMREAD_UNCHANGED); cv2.imwrite(f'overlay/newport1910/s{n:04d}.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(f'overlay/newport1910/s{n:04d}.png')
    EX[str(n)]=dict(A=A[:2].tolist(),score=0.0,bounds=b,approx=approx,note=note)
put(39,A39,'edge-matched to 16 and 28 (SIFT)')
for n in (40,34):
    A,ni=via(39,n); put(n,A,f'edge-matched to 39 (SIFT, {ni} inliers)'); print(n,'inliers',ni)
json.dump(EX,open('work/newport1910_georef_extra.json','w'))
