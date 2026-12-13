"""Render selected sheets with checker review offsets (dx,dy m; rot deg clockwise) over TIGER streets -> PNG. usage: 50_render_review.py out.png MP id id ..."""
import sys, os, json, numpy as np, cv2
sys.path.insert(0,'scripts')
from georef_lib import *
out,MP=sys.argv[1],float(sys.argv[2]); ids=[int(a) for a in sys.argv[3:]]
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra','newport1910_georef_fit'):
    if os.path.exists(f'work/{f}.json'): G.update(json.load(open(f'work/{f}.json')))
try: RV=json.load(open('work/georef_review.json'))
except Exception: RV={}
S=load_streets('work/osm/ky_tiger.json')
def box(n):
    b=G[str(n)]['bounds']; r=RV.get(str(n),{}); dx,dy=r.get('dx',0),r.get('dy',0)
    x0,y0=merc(b[0],b[1]); x1,y1=merc(b[2],b[3]); return x0+dx,y0+dy,x1+dx,y1+dy
bx=[box(n) for n in ids]; X0=min(b[0] for b in bx)-150; Y1=max(b[3] for b in bx)+150; X1=max(b[2] for b in bx)+150; Y0=min(b[1] for b in bx)-150
W=int((X1-X0)/MP); H=int((Y1-Y0)/MP); comp=np.full((H,W,3),255,np.uint8)
for n,b in zip(ids,bx):
    im=cv2.imread(f'overlay/newport1910/s{n:04d}.webp',cv2.IMREAD_UNCHANGED); tw=int((b[2]-b[0])/MP); th=int((b[3]-b[1])/MP)
    sm=cv2.resize(im,(tw,th),interpolation=cv2.INTER_AREA); rot=RV.get(str(n),{}).get('rot',0)
    if rot:
        M=cv2.getRotationMatrix2D((tw/2,th/2),-rot,1.0); sm=cv2.warpAffine(sm,M,(tw,th),borderValue=(0,0,0,0))
    ox=int((b[0]-X0)/MP); oy=int((Y1-b[3])/MP)
    y0_,x0_=max(oy,0),max(ox,0); y1_,x1_=min(oy+th,H),min(ox+tw,W)
    sub=sm[y0_-oy:y1_-oy,x0_-ox:x1_-ox]; a=sub[...,3:4]/255.0*0.8
    comp[y0_:y1_,x0_:x1_]=(sub[...,:3]*a+comp[y0_:y1_,x0_:x1_]*(1-a)).astype(np.uint8)
    cv2.putText(comp,str(n),(ox+tw//2-20,oy+th//2),cv2.FONT_HERSHEY_SIMPLEX,1.6,(255,0,255),4)
for nme,paths in S.items():
    for p in paths:
        pts=np.array([merc(*q) for q in p]); px=np.c_[(pts[:,0]-X0)/MP,(Y1-pts[:,1])/MP]
        cv2.polylines(comp,[np.round(px).astype(np.int32)],False,(255,0,0),1)
        if 'E 2nd' in nme or nme=='Park Ave':
            c=np.round(px[len(px)//2]).astype(int); cv2.putText(comp,nme,tuple(c),0,0.6,(0,0,200),2)
if os.path.exists('work/osm/hydro_area.json'):
    for f in json.load(open('work/osm/hydro_area.json'))['features']:
        g=f['geometry']; polys=g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']]
        for poly in polys:
            for ring in poly:
                pts=np.array([merc(*q) for q in ring]); px=np.c_[(pts[:,0]-X0)/MP,(Y1-pts[:,1])/MP]
                cv2.polylines(comp,[np.round(px).astype(np.int32)],True,(255,200,0),3)
cv2.imwrite(out,comp); print(comp.shape)
