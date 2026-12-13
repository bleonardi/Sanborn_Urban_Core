import sys; sys.path.insert(0,'scripts')
from georef_lib import *
import json,cv2,numpy as np
G=json.load(open('work/newport1910_georef.json')); S=load_streets()
bs=np.array([G[k]['bounds'] for k in G]); w,s,e,n=bs[:,0].min(),bs[:,1].min(),bs[:,2].max(),bs[:,3].max()
x0,y0=merc(w,s); x1,y1=merc(e,n); MP=1.5
W=int((x1-x0)/MP);H=int((y1-y0)/MP); comp=np.full((H,W,3),255,np.uint8)
for k,g in G.items():
    im=cv2.imread(f'overlay/newport1910/s{int(k):04d}.png',cv2.IMREAD_UNCHANGED); b=g['bounds']
    bx0,by0=merc(b[0],b[1]); bx1,by1=merc(b[2],b[3])
    ox=int((bx0-x0)/MP); oy=int((y1-by1)/MP); tw=int((bx1-bx0)/MP); th=int((by1-by0)/MP)
    sm=cv2.resize(im,(tw,th),interpolation=cv2.INTER_AREA); a=sm[...,3:4]/255.0
    roi=comp[oy:oy+th,ox:ox+tw]; hh,ww=roi.shape[:2]; a=a[:hh,:ww]
    comp[oy:oy+th,ox:ox+tw]=(sm[:hh,:ww,:3]*a+roi*(1-a)).astype(np.uint8)
    cv2.putText(comp,str(k),(ox+tw//2,oy+th//2),cv2.FONT_HERSHEY_SIMPLEX,1.5,(255,0,255),3)
for nme,paths in S.items():
    if nme.endswith('Aly'): continue
    for p in paths:
        pts=np.array([merc(*q) for q in p]); px=np.c_[(pts[:,0]-x0)/MP,(y1-pts[:,1])/MP]
        cv2.polylines(comp,[np.round(px).astype(np.int32)],False,(255,0,0),1)
cv2.imwrite('work/newport_composite.png',comp); print(comp.shape)
