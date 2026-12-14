"""Fetch remaining Newport 1910-Sep 1950 sheets (LOC IIIF, 25% size) into scans/newport1950/. Resumable."""
import os,time,urllib.request,urllib.error
B='https://tile.loc.gov/image-services/iiif/service:gmd:gmd395m:g3954m:g3954nm:g032191950:03219_1950-%s/full/pct:25/0/default.jpg'
os.makedirs('scans/newport1950',exist_ok=True); got=miss=0
for n in range(1,110):
    k='%04d'%n; out=f'scans/newport1950/newport1950_s{k}.jpg'
    if os.path.exists(out): continue
    try:
        with urllib.request.urlopen(urllib.request.Request(B%k,headers={'User-Agent':'sanborn-overlay-research/1.0'}),timeout=60) as r: b=r.read()
        open(out,'wb').write(b); got+=1; print(k,len(b),flush=True)
    except urllib.error.HTTPError as e: miss+=1; print(k,'HTTP',e.code,flush=True)
    time.sleep(.4)
print('done',got,'new',miss,'missing')
