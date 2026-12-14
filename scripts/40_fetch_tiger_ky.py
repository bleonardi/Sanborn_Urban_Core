"""Fetch TIGERweb road lines for Newport/Bellevue/Dayton/Covington area -> work/osm/ky_tiger.json (same format as newport_tiger.json)."""
import json, urllib.request, urllib.parse, sys
import os
BB=tuple(float(v) for v in os.environ['BB'].split(',')) if 'BB' in os.environ else (-84.56,39.06,-84.42,39.135)
OUT=os.environ.get('OUT','work/osm/ky_tiger.json')
out=[]
for layer in (6,7,8):
    off=0
    while True:
        q=dict(geometry=f'{BB[0]},{BB[1]},{BB[2]},{BB[3]}',geometryType='esriGeometryEnvelope',inSR=4326,outSR=4326,spatialRel='esriSpatialRelIntersects',
               outFields='NAME',returnGeometry='true',f='json',resultOffset=off,resultRecordCount=1000)
        u=f'https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Transportation/MapServer/{layer}/query?'+urllib.parse.urlencode(q)
        import time
        for k in range(8):
            try: d=json.load(urllib.request.urlopen(u,timeout=60)); break
            except Exception as e: print('retry',k,e,flush=True); time.sleep(3*(k+1))
        else: sys.exit('failed')
        fs=d.get('features',[])
        for f in fs:
            if f['attributes'].get('NAME'): out.append(dict(name=f['attributes']['NAME'],paths=f['geometry']['paths']))
        print(layer,off,len(fs),flush=True)
        if len(fs)<1000 and not d.get('exceededTransferLimit'): break
        off+=len(fs)
json.dump(out,open(OUT,'w')); print(len(out))
