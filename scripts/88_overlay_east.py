import sys,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import *
S=load_streets('work/osm/ky_tiger_east.json'); E=json.load(open('work/newport1950_georef_east.json')); RV=json.load(open('work/georef_review.json'))
def rotm(d): t=np.radians(d); return np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
PAD=500
for n in map(int,sys.argv[1:]):
    k=str(n); b=E[k]['base']; A=np.array(b['A']); c=np.array([b['w']/2,b['h']/2]); r=RV.get(k,{})
    L=rotm(-(r.get('rot') or 0))@A[:,:2]; c0=A[:,:2]@c+A[:,2]+[r.get('dx') or 0,r.get('dy') or 0]; A2=np.c_[L,c0-L@c]
    im=cv2.imread(f'scans/newport1950/newport1950_s{n:04d}.jpg'); im=cv2.copyMakeBorder(im,PAD,PAD,PAD,PAD,cv2.BORDER_CONSTANT,value=(235,235,235)); h,w=im.shape[:2]
    Ai=np.linalg.inv(np.vstack([A2,[0,0,1]]))
    for nm,paths in S.items():
        for p in paths:
            q=np.array([merc(*x) for x in p]); px=(Ai@np.c_[q,np.ones(len(q))].T).T[:,:2]+PAD
            if px[:,0].max()<0 or px[:,0].min()>w or px[:,1].max()<0 or px[:,1].min()>h: continue
            cv2.polylines(im,[np.round(px).astype(np.int32)],False,(255,0,0),3)
            m=np.round(px[len(px)//2]).astype(int)
            if 0<=m[0]<w and 0<=m[1]<h: cv2.putText(im,nm,tuple(m),cv2.FONT_HERSHEY_SIMPLEX,1.1,(0,0,255),3)
    f=1100/h; im=cv2.resize(im,None,fx=f,fy=f)
    for x in range(0,w,200):
        X=int(x*f); cv2.putText(im,str(x-PAD),(X,10),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,0,0),1); cv2.line(im,(X,0),(X,6),(0,0,0),1)
    for y in range(0,h,200):
        Y=int(y*f); cv2.putText(im,str(y-PAD),(0,Y+10),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,0,0),1); cv2.line(im,(0,Y),(6,Y),(0,0,0),1)
    cv2.imwrite(f'work/o{n}.jpg',im)
