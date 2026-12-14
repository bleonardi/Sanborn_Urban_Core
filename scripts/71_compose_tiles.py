"""Compose cleaned Cincinnati tile pyramids per era from work/cinci_tiles: paper->white (per-sheet gain), edges feathered, overlaps multiplied,
older-edition fill-in sheets in grayscale. Output tiles/cinci/<era>/<z>/<x>/<y>.webp (512px). usage: python scripts/71_compose_tiles.py [era ...] [--z 14,15]"""
import json,math,os,sys,hashlib,glob,numpy as np,cv2
D=json.load(open('data/cincinnati_layers.json'))
W,S,E,N=-84.60,39.07,-84.38,39.17
ERA_VOLS={'1891':['002','003','004','005','006','007'],'1904':['009','010','011','012','013'],'1922':['016','017'],'1934':['019'],'1950':['025','026','027','028','029','030','031','032','033','034']}
ERAS=sorted(ERA_VOLS); sheets={e:[] for e in ERAS}
for e,vs in ERA_VOLS.items():
    for l in D:
        if l['vol'][-3:] in vs and str(l['year'])[:4] in (e,'1949' if e=='1950' else e):
            x=l['extent']
            if x[2]-x[0]>0.02 or x[3]-x[1]>0.02 or x[2]<W or x[0]>E or x[3]<S or x[1]>N: continue
            url=l['tiles'].replace(chr(92)+'u0026','&'); sheets[e].append(dict(key=hashlib.md5(url.encode()).hexdigest()[:10],ext=x,era=e))
def covered(s,U):
    x=s['ext']; n=0
    for i in range(5):
        for j in range(5):
            lon=x[0]+(x[2]-x[0])*(j+.5)/5; lat=x[1]+(x[3]-x[1])*(i+.5)/5
            if any(u['ext'][0]<=lon<=u['ext'][2] and u['ext'][1]<=lat<=u['ext'][3] for u in U): n+=1
    return n/25
def pick(e):
    A=[];U=[]
    for i in range(ERAS.index(e),-1,-1):
        add=[s for s in sheets[ERAS[i]] if i==ERAS.index(e) or covered(s,U)<.5]; A+=add; U+=add
    return A
def tpath(key,z,x,y): return f'work/cinci_tiles/{key}/{z}/{x}/{y}.png'
_c={}
def load(key,z,x,y):
    k=(key,z,x,y)
    if k in _c: return _c[k]
    p=tpath(key,z,x,y); im=cv2.imread(p,cv2.IMREAD_UNCHANGED) if os.path.exists(p) else None
    if im is not None and (im.ndim<3 or im.shape[2]!=4): im=None
    if len(_c)>600: _c.clear()
    _c[k]=im; return im
GAIN={}
def gain(key):
    if key in GAIN: return GAIN[key]
    ps=glob.glob(f'work/cinci_tiles/{key}/16/*/*.png')[:12]+glob.glob(f'work/cinci_tiles/{key}/15/*/*.png')[:4]; vals=[]
    for p in ps:
        im=cv2.imread(p,cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim<3 or im.shape[2]!=4: continue
        m=im[...,3]>200
        if m.sum()>3000: vals.append([np.percentile(im[...,c][m],70) for c in range(3)])
    g=np.clip(250./np.maximum(np.mean(vals,0),120),1,2.2) if vals else np.array([1.25,1.25,1.25]); GAIN[key]=g; return g
LUT={}
def lut(key):
    if key not in LUT:
        g=gain(key); v=np.arange(256,dtype=np.float32)
        LUT[key]=[ (255*np.clip((np.minimum(255,v*g[c])/255-.08)/.92,0,1)**1.15).astype(np.uint8) for c in range(3)]
    return LUT[key]
P=48
ER=int(os.environ.get('ER','18'))
def feather_alpha(key,z,x,y,a):
    er=max(1,int(round(ER*2**(z-17)))); bk=max(3,2*int(round(12*2**(z-17)))+1)
    big=np.zeros((512+2*P,512+2*P),np.float32); big[P:-P,P:-P]=a
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            if dx==0 and dy==0: continue
            n=load(key,z,x+dx,y+dy)
            if n is None: continue
            na=n[...,3].astype(np.float32)/255
            ys=slice(P+dy*512,P+dy*512+512); xs=slice(P+dx*512,P+dx*512+512)
            ys0=max(ys.start,0); ys1=min(ys.stop,512+2*P); xs0=max(xs.start,0); xs1=min(xs.stop,512+2*P)
            if ys1<=ys0 or xs1<=xs0: continue
            big[ys0:ys1,xs0:xs1]=na[ys0-ys.start:ys1-ys.start,xs0-xs.start:xs1-xs.start]
    big=cv2.erode(big,np.ones((2*er+1,2*er+1),np.uint8))   # trim the tinted/marked sheet margin
    b=cv2.blur(cv2.blur(big,(bk,bk)),(bk,bk))[P:-P,P:-P]
    return a*np.clip((b-.62)/.34,0,1)
def compose(era,sel,z,x,y):
    """Per edition: darkest-pixel (min) blend of overlapping sheets, so a blank-paper sheet never hides a neighbour's ink and nothing compounds darker.
    Editions are then layered newest-on-top (older fill-in only where newer sheets are absent/transparent)."""
    layers={}
    for s in sel:
        t=load(s['key'],z,x,y)
        if t is None: continue
        a=t[...,3].astype(np.float32)/255
        if a.max()<.01: continue
        a=feather_alpha(s['key'],z,x,y,a)
        L=lut(s['key']); bgr=np.dstack([L[c][t[...,c]] for c in range(3)]).astype(np.float32)/255
        if s['era']!=era: g=bgr.mean(2,keepdims=True); bgr=np.repeat(g,3,2)
        v=bgr+(1-a[...,None])          # transparent counts as white for the min
        if s['era'] in layers: layers[s['era']][0]=np.minimum(layers[s['era']][0],v); layers[s['era']][1]*=1-a
        else: layers[s['era']]=[v,1-a]
    if not layers: return None
    C=np.zeros((512,512,3),np.float32); T=np.ones((512,512),np.float32)
    for e in sorted(layers,key=lambda e:-ERAS.index(e)):
        v,tr=layers[e]; A=1-tr; col=np.clip(v-tr[...,None],0,1)   # undo the white added for transparency
        C+=(T*A)[...,None]*col; T*=tr
    A=1-T
    if A.max()<.02: return None
    c=np.clip(C/np.maximum(A[...,None],1e-3),0,1)
    return np.dstack([(c*255).astype(np.uint8),(A*255).astype(np.uint8)])
if __name__=='__main__':
    args=[a for a in sys.argv[1:] if not a.startswith('--')]; eras=args or ERAS
    zs=[14,15,16,17]
    if '--z' in sys.argv: zs=[int(v) for v in sys.argv[sys.argv.index('--z')+1].split(',')]; eras=[e for e in eras if e in ERAS]
    for e in eras:
        sel=pick(e); n=0
        for z in zs:
            coords=set()
            for s in sel:
                for p in glob.glob(f'work/cinci_tiles/{s["key"]}/{z}/*/*.png'):
                    parts=p.replace(os.sep,'/').split('/'); coords.add((int(parts[-2]),int(parts[-1][:-4])))
            sh=sys.argv[sys.argv.index('--shard')+1] if '--shard' in sys.argv else '0/1'; si,sn=map(int,sh.split('/'))
            for (x,y) in sorted(coords):
                if (x+y)%sn!=si: continue
                out=f'tiles/cinci/{e}/{z}/{x}/{y}.webp'
                if os.path.exists(out): continue
                r=compose(e,sel,z,x,y)
                if r is None: continue
                os.makedirs(os.path.dirname(out),exist_ok=True); cv2.imwrite(out,r,[cv2.IMWRITE_WEBP_QUALITY,65]); n+=1
        print(e,'sheets',len(sel),'tiles written',n,flush=True)
