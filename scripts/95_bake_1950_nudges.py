"""Bake nudges made in the 1950 checker (work/georef_review_1950.json: rot/dx/dy about the sheet centre) into work/newport1950_georef.json and the overlays.
Then regenerate LODs/clean for the changed sheets (python scripts/63_make_lods.py newport1950; 64_make_clean.py newport1950; 60_export_ky.py; build_map.py)."""
import sys,json,os,shutil,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import warp
G=json.load(open('work/newport1950_georef.json')); RV=json.load(open('work/georef_review_1950.json'))
E=json.load(open('work/newport1950_georef_east.json'))
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
shutil.copy('work/newport1950_georef.json','work/newport1950_georef.bak19.json')
for k,r in RV.items():
    if k not in G or not any(r.get(x) for x in ('rot','dx','dy')): continue
    n=int(k); A=np.array(G[k]['A'])
    src=f'scans/newport1950/newport1950_s{n:04d}.jpg'
    if n in (1,6,44,71,106): src=None
    if src is None: print(k,'skipped (split or inset-masked sheet: bake by hand)'); continue
    h,w=cv2.imread(src).shape[:2]; c=np.array([w/2,h/2]); L=rotm(-(r.get('rot') or 0))@A[:,:2]; c0=A[:,:2]@c+A[:,2]+[r.get('dx') or 0,r.get('dy') or 0]; An=np.c_[L,c0-L@c]
    png=f'overlay/newport1950/s{n:04d}.png'; mask=E[k].get('mask',()) if k in E else ()
    b=warp(src,An,png,mpp=0.3,mask=mask); cv2.imwrite(f'overlay/newport1950/s{n:04d}.webp',cv2.imread(png,cv2.IMREAD_UNCHANGED),[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(png)
    G[k].update(A=An.tolist(),bounds=b); print(k,'baked',r)
    for d in ('mid','lo','clean','clean/mid','clean/lo'):
        f=f'overlay/newport1950/{d}/s{n:04d}.webp'
        if os.path.exists(f): os.remove(f)
json.dump(G,open('work/newport1950_georef.json','w')); print('done')
