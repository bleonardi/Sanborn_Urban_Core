"""Pilot: candidate building footprints from 1950 Sanborn sheets by fill-color segmentation.
Writes work/candidates.json and work/crops/<id>.png (context crops for the labeler)."""
import json, math, os, sys, time, io, urllib.parse
import numpy as np, cv2, requests
from PIL import Image
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W,S,E,N=-84.545,39.108,-84.50,39.130      # pilot bbox: West End / OTR
Z=18; CROP=192
os.makedirs(f'{ROOT}/work/tiles',exist_ok=True); os.makedirs(f'{ROOT}/work/crops',exist_ok=True)
layers=[l for l in json.load(open(f'{ROOT}/data/cincinnati_layers.json')) if l['year'] in (1949,1950)]
def ok(x): return not(x[2]-x[0]>0.02 or x[3]-x[1]>0.02) and not(x[2]<W or x[0]>E or x[3]<S or x[1]>N)
layers=[l for l in layers if ok(l['extent'])]
print(len(layers),'sheets',file=sys.stderr)
def t2ll(x,y,z):
    n=2**z; return x/n*360-180, math.degrees(math.atan(math.sinh(math.pi*(1-2*y/n))))
def ll2t(lon,lat,z):
    n=2**z; return int((lon+180)/360*n), int((1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*n)
ses=requests.Session()
def tile(l,x,y):
    fn=f"{ROOT}/work/tiles/{abs(hash(l['tiles']))%10**8}_{Z}_{x}_{y}.png"
    if os.path.exists(fn): return Image.open(fn).convert('RGBA') if os.path.getsize(fn) else None
    u=l['tiles'].replace(chr(92)+'u0026','&').replace('{z}',str(Z)).replace('{x}',str(x)).replace('{y}',str(y))
    r=None
    for a in range(8):
        try: r=ses.get(u,timeout=60); break
        except requests.exceptions.RequestException: time.sleep(2*(a+1))
    if r is None: return None   # transient failure: do not cache
    if r.status_code!=200: open(fn,'wb').close(); return None
    open(fn,'wb').write(r.content); time.sleep(0.05)
    return Image.open(io.BytesIO(r.content)).convert('RGBA')
# HSV ranges (OpenCV H 0-179) for Sanborn fills
CLASSES={'brick':[(0,40,150),(12,200,255),(165,40,150),(179,200,255)],
         'frame':[(18,60,170),(35,255,255)],'stone':[(95,40,140),(125,255,255)]}
cands=[];cid=0
for li,l in enumerate(layers):
    x0,y1=ll2t(l['extent'][0],l['extent'][3],Z); x1,y0=ll2t(l['extent'][2],l['extent'][1],Z)
    # tiles x0..x1, y1(top)..y0(bottom)
    xs=range(x0,x1+1); ys=range(y1,y0+1)
    if len(xs)*len(ys)>150: continue
    T=512; mos=Image.new('RGBA',(len(xs)*T,len(ys)*T))
    for i,x in enumerate(xs):
        for j,y in enumerate(ys):
            t=tile(l,x,y)
            if t: mos.paste(t.resize((T,T)),(i*T,j*T))
    a=np.array(mos)
    if a[...,3].max()==0: continue
    rgb=cv2.cvtColor(a[...,:3],cv2.COLOR_RGB2BGR); hsv=cv2.cvtColor(rgb,cv2.COLOR_BGR2HSV)
    alpha=a[...,3]>200
    mpp=40075016.686*math.cos(math.radians((l['extent'][1]+l['extent'][3])/2))/(2**Z*T)  # m per px
    lon0,lat0=t2ll(x0,y1,Z); lon1,lat1=t2ll(x1+1,y0+1,Z)
    for cls,r in CLASSES.items():
        m=np.zeros(hsv.shape[:2],np.uint8)
        for k in range(0,len(r),2): m|=cv2.inRange(hsv,np.array(r[k]),np.array(r[k+1]))
        m&=alpha.astype(np.uint8)*255
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            area=cv2.contourArea(c)*mpp*mpp
            if area<25 or area>6000: continue
            M=cv2.moments(c); cx=int(M['m10']/M['m00']); cy=int(M['m01']/M['m00'])
            lon=lon0+(cx/mos.width)*(lon1-lon0); lat=lat0+(cy/mos.height)*(lat1-lat0)
            if not(W<=lon<=E and S<=lat<=N): continue
            ap=cv2.approxPolyDP(c,2,True)[:,0,:]
            h=CROP//2; xa,ya=max(cx-h,0),max(cy-h,0)
            crop=rgb[ya:ya+CROP,xa:xa+CROP].copy()
            if crop.shape[0]<CROP or crop.shape[1]<CROP: continue
            cid+=1; cv2.imwrite(f'{ROOT}/work/crops/{cid}.png',crop)
            poly=[[round(lon0+(px/mos.width)*(lon1-lon0),6),round(lat0+(py/mos.height)*(lat1-lat0),6)] for px,py in ap]
            cands.append(dict(id=cid,sheet=l['title'],cls=cls,area_m2=round(area,1),lon=round(lon,6),lat=round(lat,6),
                              poly=poly,crop_poly=[[int(px-xa),int(py-ya)] for px,py in ap]))
    print(li+1,'/',len(layers),len(cands),file=sys.stderr)
json.dump(cands,open(f'{ROOT}/work/candidates.json','w'))
print(len(cands),'candidates')
