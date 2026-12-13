"""Make half- and quarter-resolution copies of each overlay (overlay/newport1910/{mid,lo}/) so the browser decodes far fewer pixels when zoomed out."""
import os,glob,cv2
for d,f in (('mid',.5),('lo',.25)):
    os.makedirs(f'overlay/newport1910/{d}',exist_ok=True)
    for p in glob.glob('overlay/newport1910/s*.webp'):
        out=f'overlay/newport1910/{d}/'+os.path.basename(p)
        if os.path.exists(out) and os.path.getmtime(out)>=os.path.getmtime(p): continue
        im=cv2.imread(p,cv2.IMREAD_UNCHANGED); cv2.imwrite(out,cv2.resize(im,None,fx=f,fy=f,interpolation=cv2.INTER_AREA),[cv2.IMWRITE_WEBP_QUALITY,75])
import subprocess
for d in ('.','mid','lo'): print(d,round(sum(os.path.getsize(p) for p in glob.glob(f'overlay/newport1910/{d}/s*.webp'))/1e6,1),'MB')
