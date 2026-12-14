"""Shift 1950 sheets by (dx east, dy north) metres: python scripts/99_shift_1950.py 23:10,0 17:-20,-33  (rewrites georef + overlays, clears derived images)"""
import sys,json,os,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import warp
G=json.load(open('work/newport1950_georef.json'))
for a in sys.argv[1:]:
    k,v=a.split(':'); dx,dy=map(float,v.split(',')); A=np.array(G[k]['A']); A[:,2]+=[dx,dy]; n=int(k)
    png=f'overlay/newport1950/s{n:04d}.png'; b=warp(f'scans/newport1950/newport1950_s{n:04d}.jpg',A,png,mpp=0.3)
    cv2.imwrite(f'overlay/newport1950/s{n:04d}.webp',cv2.imread(png,cv2.IMREAD_UNCHANGED),[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(png)
    G[k].update(A=A.tolist(),bounds=b)
    for d in ('mid','lo','clean','clean/mid','clean/lo'):
        f=f'overlay/newport1950/{d}/s{n:04d}.webp'
        if os.path.exists(f): os.remove(f)
    print(k,'shifted',dx,dy)
json.dump(G,open('work/newport1950_georef.json','w'))
