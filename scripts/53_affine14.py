import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
exec(open('scripts/52_fit14.py').read().split("def cost")[0])
EX0=json.load(open('work/newport1910_georef_extra.bak.json')); A=np.array(EX['14']['A'])
def closest(p,sg):
    a=sg[:,:2]; b=sg[:,2:]; ab=b-a; t=np.clip(((p-a)*ab).sum(-1)/np.maximum((ab**2).sum(-1),1e-9),0,1); q=a+t[:,None]*ab; d=np.hypot(*(p-q).T); i=d.argmin(); 
    # target on the infinite line of that segment (slide along street allowed)
    v=ab[i]/np.hypot(*ab[i]); tt=a[i]+v*((p-a[i])@v); return tt,d[i]
X=np.array([p for _,p in pts])
def solve(A,iters=30,lam=1e-3):
    for it in range(iters):
        w=X@A[:,:2].T+A[:,2]; T=[];ok=[]
        for (k,p),wi in zip(pts,w):
            tt,d=closest(wi,SG[k]); T.append(tt); ok.append(d<25)
        T=np.array(T); ok=np.array(ok)
        # least squares affine with ridge toward current A
        M=np.c_[X[ok],np.ones(ok.sum())]; R=np.diag([lam,lam,1e-6])
        # normal-direction only: use point-to-line by sliding targets (already projected on line)
        sol=np.linalg.lstsq(np.vstack([M,np.sqrt(lam)*np.eye(3)*0]),np.vstack([T[ok],np.zeros((3,2))]),rcond=None)[0]
        An=sol.T
        if np.abs(An-A).max()<1e-4: break
        A=An
    return A,ok
def mk(th,g,dx,dy):
    L=np.c_[rotm(th)@A[:,0],rotm(th+g)@A[:,1]]; c=A[:,:2]@cpx+A[:,2]+[dx,dy]; return np.c_[L,c-L@cpx]
def cst(A_,ret=False):
    w=X@A_[:,:2].T+A_[:,2]; ds=np.array([min(closest(wi,SG[k])[1],30) for (k,_),wi in zip(pts,w)]); return ds if ret else (ds**2).sum()
best=(1e18,)
for th in np.arange(-8,8.1,1):
  for g in np.arange(-6,6.1,1.5):
    for dx in range(-20,21,5):
      for dy in range(-20,21,5):
        c=cst(mk(th,g,dx,dy))
        if c<best[0]: best=(c,th,g,dx,dy)
_,t0,g0,x0,y0=best
for th in np.arange(t0-1,t0+1.1,.25):
  for g in np.arange(g0-1,g0+1.1,.25):
    for dx in range(x0-5,x0+6):
      for dy in range(y0-5,y0+6):
        c=cst(mk(th,g,dx,dy))
        if c<best[0]: best=(c,th,g,dx,dy)
_,th,g,dx,dy=best; An=mk(th,g,dx,dy); ds=cst(An,True)
print('rot',th,'shear',g,'shift',dx,dy,'rms',round(float(np.sqrt(np.mean(ds**2))),1),np.round(ds).astype(int).tolist())
if '--apply' in sys.argv:
    b=warp('scans/newport1910/newport1910_s0014.jpg',An,'overlay/newport1910/s0014.png',mpp=0.3)
    im=cv2.imread('overlay/newport1910/s0014.png',cv2.IMREAD_UNCHANGED); cv2.imwrite('overlay/newport1910/s0014.webp',im,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove('overlay/newport1910/s0014.png')
    EX['14']=dict(A=An.tolist(),score=0.0,bounds=b,approx=False,note='affine street fit (sheet drawn non-orthogonal)'); json.dump(EX,open('work/newport1910_georef_extra.json','w')); print('applied')
