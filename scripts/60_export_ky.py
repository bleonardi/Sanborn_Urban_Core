"""Rebuild the map overlay lists from the georef JSONs. Bounds -> [south,west,north,east].
newport1910 <- merged work/newport1910_georef*.json ; newport1950 <- work/newport1950_georef.json. Writes work/<set>_overlays.json"""
import json,os
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra','newport1910_georef_fit'):
    G.update({str(k):v for k,v in json.load(open(f'work/{f}.json')).items()})
def lst(SET,G):
    return [[f'overlay/{SET}/s%04d.webp?v=%d'%(int(k),os.path.getmtime(f'overlay/{SET}/s%04d.webp'%int(k))),[v['bounds'][1],v['bounds'][0],v['bounds'][3],v['bounds'][2]],int(k)] for k,v in sorted(G.items(),key=lambda kv:int(kv[0])) if os.path.exists(f'overlay/{SET}/s%04d.webp'%int(k))]
out=lst('newport1910',G); json.dump(out,open('work/newport1910_overlays.json','w')); print(len(out),'1910 overlays')
if os.path.exists('work/newport1950_georef.json'):
    G5={str(k):v for k,v in json.load(open('work/newport1950_georef.json')).items()}; o5=lst('newport1950',G5); json.dump(o5,open('work/newport1950_overlays.json','w')); print(len(o5),'1950 overlays')
