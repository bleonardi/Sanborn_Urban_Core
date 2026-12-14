"""Bake the checker nudges (rot/dx/dy about the sheet centre) into final north-up overlays for the east 1950 sheets and merge them into work/newport1950_georef.json."""
import sys,json,os,cv2,numpy as np
sys.path.insert(0,'scripts')
from georef_lib import warp
E=json.load(open('work/newport1950_georef_east.json')); RV=json.load(open('work/georef_review.json')); G=json.load(open('work/newport1950_georef.json'))
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
for k in sorted(E,key=int):
    b=E[k]['base']; A=np.array(b['A']); c=np.array([b['w']/2,b['h']/2]); r=RV.get(k,{})
    L=rotm(-(r.get('rot') or 0))@A[:,:2]; c0=A[:,:2]@c+A[:,2]+[r.get('dx') or 0,r.get('dy') or 0]; Af=np.c_[L,c0-L@c]
    n=int(k); png=f'overlay/newport1950/s{n:04d}.png'
    bd=warp(f'scans/newport1950/newport1950_s{n:04d}.jpg',Af,png,mpp=0.3,mask=E[k].get('mask',()))
    o=cv2.imread(png,cv2.IMREAD_UNCHANGED); cv2.imwrite(f'overlay/newport1950/s{n:04d}.webp',o,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(png)
    G[k]=dict(A=Af.tolist(),bounds=bd,approx=True,score=0.0,note='east sheet: key-map position + hand nudge (+street/OCR fit on some)')
    print(k,'baked',flush=True)
json.dump(G,open('work/newport1950_georef.json','w')); print(len(G),'sheets in newport1950_georef.json')
