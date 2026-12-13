"""Candidate building footprints from georeferenced Newport 1910 sheets (fill-colour segmentation).
Writes work/newport_candidates.json and crops into work/crops/ (ids start at 100000)."""
import sys, os, json, math, numpy as np, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from georef_lib import *
G=json.load(open('work/newport1910_georef.json')); CROP=192; TARGET=0.3   # m/px for crops/segmentation
CLASSES={'brick':[(0,40,140),(12,255,255),(160,40,140),(179,255,255)],'frame':[(18,60,150),(36,255,255)],'stone':[(95,40,120),(125,255,255)]}
cands=[]; cid=100000
for k,g in sorted(G.items(),key=lambda kv:int(kv[0])):
    A=np.array(g['A']); s=cv2.imread(f'scans/newport1910/newport1910_s{int(k):04d}.jpg'); H0,W0=s.shape[:2]
    mpp=math.sqrt(abs(np.linalg.det(A[:,:2])))   # m per source px
    f=min(1.0,mpp/TARGET); im=cv2.resize(s,None,fx=f,fy=f,interpolation=cv2.INTER_AREA); h,w=im.shape[:2]; mpp2=mpp/f
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); mg=int(.045*min(h,w))
    valid=np.zeros((h,w),np.uint8); valid[mg:h-mg,mg:w-mg]=1
    for cls,r in CLASSES.items():
        m=np.zeros((h,w),np.uint8)
        for i in range(0,len(r),2): m|=cv2.inRange(hsv,np.array(r[i]),np.array(r[i+1]))
        m*=valid; m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            area=cv2.contourArea(c)*mpp2*mpp2
            if area<20 or area>5000: continue
            M=cv2.moments(c); cx=int(M['m10']/M['m00']); cy=int(M['m01']/M['m00'])
            ap=cv2.approxPolyDP(c,1.5,True)[:,0,:]; hh=CROP//2; xa,ya=cx-hh,cy-hh
            if xa<0 or ya<0 or xa+CROP>w or ya+CROP>h: continue
            def ll(px,py): x,y=(A@np.array([px/f,py/f,1.0])); return unmerc(x,y)
            lon,lat=ll(cx,cy)
            cid+=1; cv2.imwrite(f'work/crops/{cid}.png',im[ya:ya+CROP,xa:xa+CROP])
            cands.append(dict(id=cid,sheet=f'Newport 1910 s{int(k):02d}',cls=cls,area_m2=round(area,1),lon=round(lon,6),lat=round(lat,6),
                poly=[[round(v,6) for v in ll(px,py)] for px,py in ap],crop_poly=[[int(px-xa),int(py-ya)] for px,py in ap]))
    print(k,len(cands),flush=True)
# de-duplicate across overlapping sheets (same class within 3 m)
keep=[];grid={}
for c in cands:
    x,y=merc(c['lon'],c['lat']); key=(int(x//3),int(y//3)); dup=False
    for dx in(-1,0,1):
        for dy in(-1,0,1):
            for o in grid.get((key[0]+dx,key[1]+dy),[]):
                if o['cls']==c['cls'] and math.hypot(o['x']-x,o['y']-y)<3: dup=True
    if not dup: keep.append(c); grid.setdefault(key,[]).append(dict(x=x,y=y,cls=c['cls']))
for c in cands:
    if c not in keep: 
        try: os.remove(f"work/crops/{c['id']}.png")
        except OSError: pass
json.dump(keep,open('work/newport_candidates.json','w'))
print(len(cands),'->',len(keep),'after dedupe')
