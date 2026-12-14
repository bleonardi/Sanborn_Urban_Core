"""Align east 1950 sheets to each other using genuine overlap matches (work/east_pairs.json), starting from the current (nudged) poses.
Linear least squares on per-sheet similarity (a,b,tx,ty): x=a*px+b*py+tx ; y=b*px-a*py+ty, with a prior to the current pose.
python scripts/86_align_east.py [--apply]"""
import sys,json,shutil,numpy as np
E=json.load(open('work/newport1950_georef_east.json')); RV=json.load(open('work/georef_review.json')); P=json.load(open('work/east_pairs.json'))
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
def eff(k):
    b=E[k]['base']; A=np.array(b['A']); r=RV.get(k,{}); c=np.array([b['w']/2,b['h']/2]); L=rotm(-(r.get('rot') or 0))@A[:,:2]
    c0=A[:,:2]@c+A[:,2]+[r.get('dx') or 0,r.get('dy') or 0]; return np.c_[L,c0-L@c]
CUR={k:eff(k) for k in E}
def abt(A): return np.array([A[0,0],A[0,1],A[0,2],A[1,2]])       # a,b,tx,ty (assumes A=[[a,b],[b,-a]])
def W(p,A): return A@np.array([p[0],p[1],1.0])
cand=[]
for key,v in P.items():
    a,b=key.split('-')
    if a not in E or b not in E or v['inl']<int(sys.argv[2]) if '--min' in sys.argv else (a not in E or b not in E or v['inl']<25): continue
    M=np.array(v['M']); sc=np.hypot(M[0,0],M[1,0])
    if not .88<sc<1.14: continue
    pa=np.array(v['pa']); pb=np.array(v['pb']); wa=np.array([W(p,CUR[a]) for p in pa]); wb=np.array([W(p,CUR[b]) for p in pb])
    d=wa-wb; med=np.median(d,axis=0); res=np.hypot(*(d-med).T).mean()
    cand.append((a,b,v['inl'],float(np.hypot(*med)),float(res),pa,pb))
    print(f'{a}-{b} inl {v["inl"]:3d} current offset between matched points {np.hypot(*med):6.0f} m (spread {res:.0f} m)')
ids=sorted({c[0] for c in cand}|{c[1] for c in cand},key=int); ix={k:i for i,k in enumerate(ids)}
use=[c for c in cand if c[3]<250 and c[4]<60]       # only pairs the current poses already roughly agree on
print('using',len(use),'pairs; dropped',len(cand)-len(use),'inconsistent'); ids=sorted({c[0] for c in use}|{c[1] for c in use},key=int); ix={k:i for i,k in enumerate(ids)}
n=len(ids); rows=[];rhs=[]
def eqs(k,p):   # world x,y as linear in the 4 params of sheet k
    r=np.zeros((2,4*n)); i=4*ix[k]; r[0,i:i+4]=[p[0],p[1],1,0]; r[1,i:i+4]=[-p[1]*-1*0+p[0]*0,0,0,1]
    r[0,i:i+4]=[p[0],p[1],1,0]; r[1,i:i+4]=[p[1],-p[0],0,1]; return r
for a,b,ni,_,_,pa,pb in use:
    for p,q in zip(pa,pb):
        rows.append(eqs(a,p)-eqs(b,q)); rhs.append([0,0])
R=np.vstack(rows); y=np.zeros(len(R)); 
# priors: keep scale/rotation (a,b) and position (tx,ty) near the current pose
pri=[];pv=[]
for k in ids:
    i=4*ix[k]; c=abt(CUR[k])
    for j,w in zip(range(4),(900*.5,900*.5,.15,.15)):   # (a,b) weights in m per unit (~sheet-size px), t weights per metre
        r=np.zeros(4*n); r[i+j]=w; pri.append(r); pv.append(w*c[j])
Rall=np.vstack([R,np.array(pri)]); yall=np.r_[y,pv]
sol,*_=np.linalg.lstsq(Rall,yall,rcond=None)
def resid(params):
    s=[]
    for a,b,ni,_,_,pa,pb in use:
        A=np.array([[params[4*ix[a]],params[4*ix[a]+1],params[4*ix[a]+2]],[params[4*ix[a]+1],-params[4*ix[a]],params[4*ix[a]+3]]]); B=np.array([[params[4*ix[b]],params[4*ix[b]+1],params[4*ix[b]+2]],[params[4*ix[b]+1],-params[4*ix[b]],params[4*ix[b]+3]]])
        s+= [np.hypot(*(W(p,A)-W(q,B))) for p,q in zip(pa,pb)]
    return np.array(s)
cur0=np.concatenate([abt(CUR[k]) for k in ids]); r0=resid(cur0); r1=resid(sol)
print('match mismatch rms before %.1f m -> after %.1f m'%(np.sqrt((r0**2).mean()),np.sqrt((r1**2).mean())))
new={}
for k in ids:
    p=sol[4*ix[k]:4*ix[k]+4]; A=np.array([[p[0],p[1],p[2]],[p[1],-p[0],p[3]]]); Ao=CUR[k]; w,h=E[k]['base']['w'],E[k]['base']['h']; c=np.array([w/2,h/2])
    s0=np.hypot(Ao[0,0],Ao[0,1]); s1=np.hypot(A[0,0],A[0,1]); th0=np.degrees(np.arctan2(Ao[0,1],Ao[0,0])); th1=np.degrees(np.arctan2(A[0,1],A[0,0]))
    # express as a nudge relative to the base placement: rotate about the sheet centre by dth, then shift
    c1=A@np.r_[c,1]; c0=Ao@np.r_[c,1]; dth=th1-th0; shift=c1-c0
    print(f'sheet {k}: rot {dth:+.2f} deg, shift ({shift[0]:+.0f},{shift[1]:+.0f}) m, scale x{s1/s0:.3f}')
    new[k]=dict(dth=float(dth),dx=float(shift[0]),dy=float(shift[1]))
json.dump(new,open('work/east_align.json','w'))
if '--apply' in sys.argv:
    shutil.copy('work/georef_review.json','work/georef_review.bak13.json')
    for k,v in new.items():
        r=RV.get(k,{}); r['rot']=round((r.get('rot') or 0)-v['dth'],2); r['dx']=round((r.get('dx') or 0)+v['dx']); r['dy']=round((r.get('dy') or 0)+v['dy']); RV[k]=r
    json.dump(RV,open('work/georef_review.json','w'),indent=1); print('applied to georef_review.json (backup: georef_review.bak13.json)')
