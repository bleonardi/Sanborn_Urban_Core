"""1950 sheet 6: same split as 1910 (scripts/55_split6.py). Main part keeps its placement; strip right of the black line (x>=2150 in the 1910 frame) is rotated 90 cw and placed as inset 106 at the 1910 inset placement."""
import sys,os,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
SPLIT=2150
EX=json.load(open('work/newport1910_georef_extra.json')); A6=np.array(EX['6']['A']); A106=np.array(EX['106']['A'])
G5=json.load(open('work/newport1950_georef.json')); A50=np.array(G5['6']['A'])
im10=cv2.imread('scans/newport1910/newport1910_s0006.jpg'); H,W=im10.shape[:2]
if 'T6' not in G5['6']:
    T=np.linalg.inv(np.vstack([A6,[0,0,1]]))@np.vstack([A50,[0,0,1]]); G5['6']['T6']=T.tolist()
T=np.array(G5['6']['T6']); print('T (1950 px -> 1910 px):',np.round(T[:2],3).tolist())
s50=cv2.imread('scans/newport1950/newport1950_s0006.jpg'); a=cv2.cvtColor(s50,cv2.COLOR_BGR2BGRA); a[...,3]=255
crop=cv2.warpAffine(a,T[:2],(W,H),flags=cv2.INTER_LINEAR,borderValue=(0,0,0,0))
def warp4(img4,A,out,mpp=0.3):
    h,w=img4.shape[:2]; m=np.c_[np.array([[0,0],[w,0],[w,h],[0,h]],float),np.ones(4)]@A.T
    x0,y0=m[:,0].min(),m[:,1].min(); x1,y1=m[:,0].max(),m[:,1].max(); Wo=int((x1-x0)/mpp); Ho=int((y1-y0)/mpp)
    Tm=np.array([[1/mpp,0,-x0/mpp],[0,-1/mpp,y1/mpp],[0,0,1]]); M=(Tm@np.vstack([A,[0,0,1]]))[:2]
    o=cv2.warpAffine(img4,M,(Wo,Ho),flags=cv2.INTER_LINEAR,borderValue=(0,0,0,0)); cv2.imwrite(out+'.png',o)
    cv2.imwrite(out+'.webp',cv2.imread(out+'.png',cv2.IMREAD_UNCHANGED),[cv2.IMWRITE_WEBP_QUALITY,80]); os.remove(out+'.png')
    w0,s0=unmerc(x0,y0); e0,n0=unmerc(x1,y1); return [w0,s0,e0,n0]
main=crop.copy(); main[:,SPLIT:,3]=0
bm=warp4(main,A6,'overlay/newport1950/s0006')
strip=cv2.rotate(crop[:,SPLIT:],cv2.ROTATE_90_CLOCKWISE)
bs=warp4(strip,A106,'overlay/newport1950/s0106')
G5['6'].update(A=A6.tolist(),bounds=bm,note=G5['6']['note']+' | split like 1910 (strip -> 106)')
G5['106']=dict(A=A106.tolist(),bounds=bs,approx=True,inliers=G5['6'].get('inliers',0),note='1950 strip of sheet 6 (inset), placed as in 1910')
json.dump(G5,open('work/newport1950_georef.json','w')); print('done',bm,bs)
