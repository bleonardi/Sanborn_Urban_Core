"""Fetch georeferenced Sanborn sheet tile URLs for Cincinnati from OldInsuranceMaps.net."""
import re, json, sys, urllib.request, time
UA={'User-Agent':'Mozilla/5.0'}
def get(u):
    return urllib.request.urlopen(urllib.request.Request(u,headers=UA),timeout=60).read().decode('utf8')
place=get('https://oldinsurancemaps.net/cincinnati-oh')
vols=[json.loads(m.group(0)) for m in re.finditer(r'\{[^{}]*"identifier": "sanborn[^{}]*\}',place)]
dec=json.JSONDecoder()
out=[]
for v in vols:
    h=get('https://oldinsurancemaps.net/map/'+v['identifier'])
    n=0
    for m in re.finditer(r'\{"[^{}]{0,200}?"slug": "',h): pass
    # layer objects: find '"tilejson": {"tiles"' then walk back to enclosing object via titles
    for m in re.finditer(r'"title": "([^"]+)", "extent": (\[[^\]]+\]), "nickname": "([^"]*)", "tilejson": \{"tiles": \["([^"]+)"\]',h):
        out.append(dict(vol=v['identifier'],year=v['year'],volnum=v['volume_number'],title=m.group(1),
            extent=json.loads(m.group(2)),tiles=m.group(4).replace('\u0026','&')))
        n+=1
    print(v['identifier'],v['year'],n,file=sys.stderr)
    time.sleep(0.5)
json.dump(out,open('data/cincinnati_layers.json','w'))
print(len(out))
