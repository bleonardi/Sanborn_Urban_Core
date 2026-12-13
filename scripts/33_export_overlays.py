"""Export georeferenced Newport 1910 sheets as WebP (alpha) overlays + bounds JSON for the web map."""
import sys, os, json, glob, cv2, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from georef_lib import *
G=json.load(open('work/newport1910_georef.json')); os.makedirs('overlay/newport1910',exist_ok=True)
for f in glob.glob('overlay/newport1910/*'): os.remove(f)
out=[]
for k,g in sorted(G.items(),key=lambda kv:int(kv[0])):
    A=np.array(g['A']); path=f'scans/newport1910/newport1910_s{int(k):04d}.jpg'
    im=cv2.imread(path); h,w=im.shape[:2]; m=int(.035*min(h,w))
    a=cv2.cvtColor(im,cv2.COLOR_BGR2BGRA); a[...,3]=0; a[m:h-m,m:w-m,3]=255
    tmp='work/_tmp.png'; cv2.imwrite(tmp,a)
    # warp RGBA (library warp reads BGR; do it inline)
    corners=np.array([[0,0],[w,0],[w,h],[0,h]],float); mc=(np.c_[corners,np.ones(4)]@A.T)
    x0,y0,x1,y1=mc[:,0].min(),mc[:,1].min(),mc[:,0].max(),mc[:,1].max(); mpp=0.5
    W=int((x1-x0)/mpp);H=int((y1-y0)/mpp)
    T=np.array([[1/mpp,0,-x0/mpp],[0,-1/mpp,y1/mpp],[0,0,1]]); M=(T@np.vstack([A,[0,0,1]]))[:2]
    o=cv2.warpAffine(a,M,(W,H),flags=cv2.INTER_AREA,borderValue=(0,0,0,0))
    fn=f'overlay/newport1910/s{int(k):04d}.webp'; cv2.imwrite(fn,o,[cv2.IMWRITE_WEBP_QUALITY,78])
    w0,s0=unmerc(x0,y0); e0,n0=unmerc(x1,y1); out.append([fn,[s0,w0,n0,e0]])
json.dump(out,open('work/newport1910_overlays.json','w'))
print(len(out),'sheets', round(sum(os.path.getsize(f) for f,_ in out)/1e6,1),'MB')
