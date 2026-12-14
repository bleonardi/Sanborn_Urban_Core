import json
d=json.load(open('data/cincinnati_layers.json'))
W,S,E,N=-84.60,39.07,-84.38,39.17   # study window
eras={'1891':['002','003','004','005','006','007'],'1904':['009','010','011','012','013'],'1922':['016','017'],'1934':['019'],'1950':['025','026','027','028','029','030','031','032','033','034']}
out={}
for era,vs in eras.items():
    L=[]
    for l in d:
        if l['vol'][-3:] in vs and str(l['year'])[:4] in (era,'1949'if era=='1950' else era):
            x=l['extent']
            if x[2]-x[0]>0.02 or x[3]-x[1]>0.02: continue
            if x[2]<W or x[0]>E or x[3]<S or x[1]>N: continue
            L.append([l['tiles'].replace(chr(92)+'u0026','&'),[round(v,5) for v in x]])
    out[era]=L; print(era,len(L))
import os
ky=json.load(open('work/newport1910_overlays.json')) if os.path.exists('work/newport1910_overlays.json') else []
ky50=json.load(open('work/newport1950_overlays.json')) if os.path.exists('work/newport1950_overlays.json') else []
html=open('template.html',encoding='utf8').read().replace('/*DATA*/',json.dumps(out,separators=(',',':'))).replace('/*KY*/',json.dumps(ky,separators=(',',':'))).replace('/*KY50*/',json.dumps(ky50,separators=(',',':')))
open('index.html','w',encoding='utf8').write(html)
