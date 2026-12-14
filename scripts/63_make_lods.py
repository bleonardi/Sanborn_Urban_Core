"""Make half- and quarter-resolution copies of each overlay (overlay/<set>/{mid,lo}/) so the browser decodes far fewer pixels when zoomed out.
python scripts/63_make_lods.py [newport1910|newport1950]"""
import os,glob,cv2,sys
SET=sys.argv[1] if len(sys.argv)>1 else 'newport1910'
for d,f in (('mid',.5),('lo',.25)):
    os.makedirs(f'overlay/{SET}/{d}',exist_ok=True)
    for p in glob.glob(f'overlay/{SET}/s*.webp'):
        out=f'overlay/{SET}/{d}/'+os.path.basename(p)
        if os.path.exists(out) and os.path.getmtime(out)>=os.path.getmtime(p): continue
        im=cv2.imread(p,cv2.IMREAD_UNCHANGED); cv2.imwrite(out,cv2.resize(im,None,fx=f,fy=f,interpolation=cv2.INTER_AREA),[cv2.IMWRITE_WEBP_QUALITY,75])
for d in ('.','mid','lo'): print(d,round(sum(os.path.getsize(p) for p in glob.glob(f'overlay/{SET}/{d}/s*.webp'))/1e6,1),'MB')
