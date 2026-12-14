"""Dense alignment of neighbouring 1950 sheets: both warped into a world raster (1 m/px); B's ink inside the overlap strip is template-matched (normalised correlation) on A's ink within +-R m.
python scripts/98_phase_align_1950.py A B  -> shift (dx east, dy north, m) to apply to B so its duplicated content lands on A's"""
import sys,json,numpy as np,cv2
sys.path.insert(0,'scripts')
from georef_lib import merc
G5=json.load(open('work/newport1950_georef.json')); MPP=1.0
def raster(k,x0,y1,W,H):
    A=np.array(G5[k]['A']); im=cv2.imread(f'scans/newport1950/newport1950_s{int(k):04d}.jpg',0); h,w=im.shape
    M=(np.array([[1/MPP,0,-x0/MPP],[0,-1/MPP,y1/MPP],[0,0,1]])@np.vstack([A,[0,0,1]]))[:2]
    bh=cv2.morphologyEx(im,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15))); ink=np.clip((bh.astype(np.float32)-12)/50,0,1)
    msk=np.ones(im.shape,np.float32); msk[:150]=0; msk[-150:]=0; msk[:,:100]=0; msk[:,-100:]=0
    return cv2.GaussianBlur(cv2.warpAffine(ink,M,(W,H),flags=cv2.INTER_AREA),(0,0),1.5),cv2.warpAffine(msk,M,(W,H),flags=cv2.INTER_NEAREST)
def run(a,b,R=160,verbose=True):
    xs=[];ys=[]
    for k in (a,b):
        B=G5[k]['bounds']
        for lo,la in ((B[0],B[1]),(B[2],B[3])): x,y=merc(lo,la); xs.append(x); ys.append(y)
    x0=min(xs)-R; y1=max(ys)+R; W=int((max(xs)+R-x0)/MPP); H=int((y1-(min(ys)-R))/MPP)
    ia,ma=raster(a,x0,y1,W,H); ib,mb=raster(b,x0,y1,W,H)
    ov=((ma>0)&(mb>0)); 
    # overlap bbox grown a bit; template = B ink there; A searched with +-R
    ys_,xs_=np.where(cv2.dilate(ov.astype(np.uint8),np.ones((41,41),np.uint8))>0)
    if len(ys_)==0: return None
    y0b,y1b,x0b,x1b=ys_.min(),ys_.max(),xs_.min(),xs_.max()
    tpl=(ib*mb)[y0b:y1b,x0b:x1b]; sy0,sx0=max(y0b-R,0),max(x0b-R,0); search=(ia*ma)[sy0:y1b+R,sx0:x1b+R]
    if tpl.shape[0]>search.shape[0] or tpl.shape[1]>search.shape[1] or tpl.std()<1e-3: return None
    cc=cv2.matchTemplate(search.astype(np.float32),tpl.astype(np.float32),cv2.TM_CCOEFF_NORMED)
    _,mx,_,loc=cv2.minMaxLoc(cc); dxp=loc[0]+sx0-x0b; dyp=loc[1]+sy0-y0b
    cc2=cc.copy(); cv2.circle(cc2,loc,25,-1,-1); _,mx2,_,_=cv2.minMaxLoc(cc2)
    r=dict(dx=dxp*MPP,dy=-dyp*MPP,peak=float(mx),second=float(mx2),overlap_px=int(ov.sum()))
    if verbose: print(a,b,{k:round(v,2) for k,v in r.items()})
    return r
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2])
