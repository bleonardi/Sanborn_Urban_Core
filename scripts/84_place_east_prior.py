"""Place the east (Fort Thomas / Southgate) 1950 sheets at their key-map positions with a guessed rotation, for review in the checker.
Writes work/newport1950_georef_east.json + overlay/newport1950/sNNNN.webp.  Nudges made in the checker are baked by scripts/85_bake_east.py."""
import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
PR=json.load(open('work/east_prior.json'))['sheets']
KR=json.load(open('work/east_keyrects.json'))
SHEETS=[75,76,78,79,80,81,82,83,88,89,90,91,92,93,95,96,97]
KEYROT=9.9
BIG={75,76,91,93,96,97}      # printed 'Scale 100 ft to one inch' (the rest are 50 ft): twice the ground per pixel
MASKS={83:[[(885,598),(1642,598),(1642,1078),(885,1078)],[(885,1074),(1642,1074),(1642,1949),(885,1949)],[(0,1505),(890,1505),(890,1949),(0,1949)],
            [(1130,0),(1642,0),(1642,602),(1130,602)],[(0,765),(890,765),(890,1505),(0,1505)]],   # + Avenel Pl and Grand Av boxes (keep Crown Av only)   # pumping-station, fair-grounds and Covington water works insets
       82:[[(0,0),(646,0),(646,926),(520,926),(520,1230),(0,1345)],[(640,0),(1090,0),(1090,845),(640,845)]],
       96:[[(0,660),(612,660),(612,940),(598,1070),(205,1220),(0,1268)]]}   # 82: second boxed piece; 96: 'detached' Highland Hills box                                                              # detached 'Fort Thomas Av / Grand Av' insets   # key map is turned ~10 deg from north
out={}
for n in SHEETS:
    k=str(n); p=f'scans/newport1950/newport1950_s{n:04d}.jpg'; im=cv2.imread(p); h,w=im.shape[:2]; s=0.1323*3839/h*(2 if n in BIG else 1)
    a=None
    if k in KR and KR[k]['area']<20000: a=KR[k]['rect'][4]
    phi=np.radians({93:-10.0}.get(n,(-a+KEYROT) if a is not None else 20.0))   # 93: key-map rectangle read 90 deg off
    A=np.array([[s*np.cos(phi),s*np.sin(phi),0],[s*np.sin(phi),-s*np.cos(phi),0]])
    cx,cy=PR[k]['world']; A[:,2]=np.array([cx,cy])-A[:,:2]@np.array([w/2,h/2])
    png=f'overlay/newport1950/s{n:04d}.png'; b=warp(p,A,png,mpp=0.3*(2 if n in BIG else 1)**0 ,mask=MASKS.get(n,()))
    o=cv2.imread(png,cv2.IMREAD_UNCHANGED); cv2.imwrite(f'overlay/newport1950/s{n:04d}.webp',o,[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(png)
    out[k]=dict(A=A.tolist(),bounds=b,approx=True,score=0.0,note='east sheet: key-map position, rot guess %s'%('%.0f'%np.degrees(phi)),base=dict(A=A.tolist(),cx=cx,cy=cy,w=w,h=h),mask=[[list(map(int,q)) for q in m] for m in MASKS.get(n,())])
    print(n,'phi %.0f'%np.degrees(phi),'mpp %.4f'%s,flush=True)
json.dump(out,open('work/newport1950_georef_east.json','w'))
