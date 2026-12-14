"""Fit east sheets to TIGER using OCR'd street-name labels: label centre should sit on/next to the street of that name.
python scripts/91_ocr_fit_east.py [--apply]"""
import sys,re,json,difflib,shutil,numpy as np
sys.path.insert(0,'scripts')
from georef_lib import *
S=load_streets('work/osm/ky_tiger_east.json'); E=json.load(open('work/newport1950_georef_east.json')); RV=json.load(open('work/georef_review.json'))
STOP={'AVE','ST','PL','CT','LN','RD','DR','AV','LANE','PLACE','AVENUE','STREET','COURT','ROAD','DRIVE','ALY','BLVD','PIKE','N','S','E','W','FORT'}
TOK={}   # token -> set of street names
for nm in S:
    for t in re.findall(r"[A-Za-z]+",nm.upper().replace("'","")):
        if t not in STOP and len(t)>=5: TOK.setdefault(t,set()).add(nm)
TOK.setdefault('THOMAS',set()).update({'N Fort Thomas Ave','S Fort Thomas Ave'}&set(S))
ALIAS={'DUMRIES':'DUMFRIES','MILLERS':'MILLER','HIGHLAND':'HIGHLAND'}
def match(w):
    w=w.upper().strip('.,'); w=ALIAS.get(w,w)
    if len(w)<5 or not w.isalpha(): return None
    if w in TOK: return w
    c=difflib.get_close_matches(w,list(TOK),n=1,cutoff=0.82); return c[0] if c else None
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
def segs(names):
    o=[]
    for nm in names:
        for p in S.get(nm,[]):
            Q=np.array([merc(*q) for q in p]); o.append(np.c_[Q[:-1],Q[1:]])
    return np.vstack(o) if o else None
def nearest(p,sg):
    a=sg[:,:2]; b=sg[:,2:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1); q=a+t[:,None]*ab; d=np.hypot(*(p-q).T); i=d.argmin(); return d[i]
CACHE={}
def sg(tok):
    if tok not in CACHE: CACHE[tok]=segs(TOK[tok])
    return CACHE[tok]
out={}
for k in sorted(E,key=int):
    try: W=json.load(open(f'work/ocr/s{k}.json'))
    except Exception: continue
    b=E[k]['base']; A=np.array(b['A']); c=np.array([b['w']/2,b['h']/2]); r=RV.get(k,{})
    L=rotm(-(r.get('rot') or 0))@A[:,:2]; c0=A[:,:2]@c+A[:,2]+[r.get('dx') or 0,r.get('dy') or 0]
    lab={}
    for w in W:
        tk=match(w['t'])
        if tk: lab.setdefault((tk,round(w['x']/60),round(w['y']/60)),(tk,np.array([w['x'],w['y']])))   # de-dup repeats of same label at different angles
    pts=list(lab.values())
    if len(pts)<3: print(k,'labels',len(pts),'-> too few'); continue
    def world(q,dth,dx,dy): L2=rotm(dth)@L; return L2@q+c0+[dx,dy]-L2@c
    def cost(dth,dx,dy,ret=False):
        ds=np.array([min(nearest(world(q,dth,dx,dy),sg(tk)),50) for tk,q in pts]); return ds if ret else (ds**2).sum()
    d0=cost(0,0,0,True); best=(cost(0,0,0),0,0,0)
    for dth in np.arange(-5,5.1,1):
        for dx in range(-100,101,10):
            for dy in range(-100,101,10):
                v=cost(dth,dx,dy)
                if v<best[0]: best=(v,dth,dx,dy)
    _,a0,x0,y0=best
    for dth in np.arange(a0-1,a0+1.1,.25):
        for dx in range(x0-10,x0+11,2):
            for dy in range(y0-10,y0+11,2):
                v=cost(dth,dx,dy)
                if v<best[0]: best=(v,dth,dx,dy)
    v,dth,dx,dy=best; ds=cost(dth,dx,dy,True)
    inl=int((ds<20).sum()); inl0=int((d0<20).sum())
    print(f'{k}: labels {len(pts)} ({sorted({p[0] for p in pts})[:6]}) within 20 m {inl0}->{inl}; median {np.median(d0):.0f}->{np.median(ds):.0f} m; dth {dth:+.2f} shift ({dx},{dy})',flush=True)
    out[k]=(dth,dx,dy,inl0,inl,len(pts),float(np.median(d0)),float(np.median(ds)))
json.dump(out,open('work/ocr_fit.json','w'))
if '--apply' in sys.argv:
    shutil.copy('work/georef_review.json','work/georef_review.bak17.json')
    for k,(dth,dx,dy,i0,i1,n,m0,m1) in out.items():
        if n<5 or i1<=i0+1 or m1>=m0*0.7 or abs(dth)>4 or max(abs(dx),abs(dy))>(120 if i1>=10 else 80): print('skip',k); continue
        r=RV.get(k,{}); r['rot']=round((r.get('rot') or 0)-dth,2); r['dx']=round((r.get('dx') or 0)+dx); r['dy']=round((r.get('dy') or 0)+dy); RV[k]=r; print('applied',k)
    json.dump(RV,open('work/georef_review.json','w'),indent=1)
