"""Rebuild work/newport1910_overlays.json (map overlay list) from the merged georef JSONs. Bounds -> [south,west,north,east]."""
import json
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra','newport1910_georef_fit'):
    G.update({str(k):v for k,v in json.load(open(f'work/{f}.json')).items()})
import os
out=[['overlay/newport1910/s%04d.webp?v=%d'%(int(k),os.path.getmtime('overlay/newport1910/s%04d.webp'%int(k))),[v['bounds'][1],v['bounds'][0],v['bounds'][3],v['bounds'][2]],int(k)] for k,v in sorted(G.items(),key=lambda kv:int(kv[0]))]
json.dump(out,open('work/newport1910_overlays.json','w')); print(len(out),'overlays')
