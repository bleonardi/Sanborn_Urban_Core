"""Clean-mode overlays: paper -> white (per-sheet gain), border band removed, edges feathered. Writes overlay/newport1910/clean/{,mid/,lo/}sNNNN.webp"""
import os,glob,cv2,sys,numpy as np
SET=sys.argv[1] if len(sys.argv)>1 else 'newport1910'
ERODE,FEATH=36,50   # px at 0.3 m/px (trims the tinted sheet margin and corner marks)
for d in ('clean','clean/mid','clean/lo'): os.makedirs(f'overlay/{SET}/{d}',exist_ok=True)
for p in sorted(glob.glob(f'overlay/{SET}/s*.webp')):
    name=os.path.basename(p); out=f'overlay/{SET}/clean/{name}'
    if os.path.exists(out) and os.path.getmtime(out)>=os.path.getmtime(p): continue
    im=cv2.imread(p,cv2.IMREAD_UNCHANGED); bgr=im[...,:3].astype(np.float32); a=im[...,3]
    m=a>200
    if m.sum()<1000: continue
    gain=np.array([255./max(np.percentile(bgr[...,c][m],70),120) for c in range(3)],np.float32); gain=np.clip(gain,1,2.2)
    bgr=np.clip(bgr*gain,0,255)
    bgr=255*np.clip((bgr/255-.08)/.92,0,1)**1.15          # nudge near-paper to pure white, keep ink dark
    dt=cv2.distanceTransform((a>128).astype(np.uint8),cv2.DIST_L2,3)
    an=(a.astype(np.float32)*np.clip((dt-ERODE)/FEATH,0,1)).astype(np.uint8)
    o=np.dstack([bgr.astype(np.uint8),an])
    cv2.imwrite(out,o,[cv2.IMWRITE_WEBP_QUALITY,78])
    for d,f in (('mid',.5),('lo',.25)): cv2.imwrite(f'overlay/{SET}/clean/{d}/{name}',cv2.resize(o,None,fx=f,fy=f,interpolation=cv2.INTER_AREA),[cv2.IMWRITE_WEBP_QUALITY,75])
for d in ('clean','clean/mid','clean/lo'): print(d,round(sum(os.path.getsize(q) for q in glob.glob(f'overlay/{SET}/{d}/s*.webp'))/1e6,1),'MB')
