"""Download the OldInsuranceMaps.net / LOC Cincinnati Sanborn tiles (z14-17, @2x) for the study window into work/cinci_tiles (resumable, polite: 6 threads)."""
import json,math,os,sys,time,hashlib,urllib.request,urllib.error
from concurrent.futures import ThreadPoolExecutor
D=json.load(open('data/cincinnati_layers.json'))
W,S,E,N=-84.60,39.07,-84.38,39.17; ZS=(14,15,16,17)
eras={'1891':['002','003','004','005','006','007'],'1904':['009','010','011','012','013'],'1922':['016','017'],'1934':['019'],'1950':['025','026','027','028','029','030','031','032','033','034']}
def tile(lon,lat,z):
    n=2**z; return int((lon+180)/360*n),int((1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2*n)
jobs=[];seen=set()
for era,vs in eras.items():
    for l in D:
        if l['vol'][-3:] in vs and str(l['year'])[:4] in (era,'1949' if era=='1950' else era):
            x=l['extent']
            if x[2]-x[0]>0.02 or x[3]-x[1]>0.02 or x[2]<W or x[0]>E or x[3]<S or x[1]>N: continue
            url=l['tiles'].replace(chr(92)+'u0026','&'); key=hashlib.md5(url.encode()).hexdigest()[:10]
            for z in ZS:
                if z==17 and era!='1950': continue   # size budget: zoom 17 only for 1950
                x0,y1=tile(x[0],x[1],z); x1,y0=tile(x[2],x[3],z)
                for tx in range(x0,x1+1):
                    for ty in range(y0,y1+1):
                        k=(key,z,tx,ty)
                        if k not in seen: seen.add(k); jobs.append((url,key,z,tx,ty,era))
RANK={'1950':0,'1934':1,'1922':2,'1904':3,'1891':4}
jobs.sort(key=lambda j:(RANK[j[5]],j[2]))   # newest era first, coarse zooms first, so partial results are usable
print(len(jobs),'tile requests',flush=True)
def get(j):
    url,key,z,x,y,_=j; d=f'work/cinci_tiles/{key}/{z}/{x}'; p=f'{d}/{y}.png'
    if os.path.exists(p) or os.path.exists(p+'.none'): return 0
    os.makedirs(d,exist_ok=True)
    u=url.replace('{z}',str(z)).replace('{x}',str(x)).replace('{y}',str(y))
    for a in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'sanborn-overlay-research/1.0'}),timeout=30) as r: open(p,'wb').write(r.read()); return 1
        except urllib.error.HTTPError as e:
            if e.code in (404,422,400): open(p+'.none','w').close(); return 0
            time.sleep(2+a*3)
        except Exception: time.sleep(2+a*3)
    return -1
n=ok=bad=0; t0=time.time()
with ThreadPoolExecutor(10) as ex:
    for r in ex.map(get,jobs):
        n+=1; ok+=r==1; bad+=r==-1
        if n%500==0: print(n,'/',len(jobs),'downloaded',ok,'failed',bad,'%.0fs'%(time.time()-t0),flush=True)
print('done',n,'downloaded',ok,'failed',bad)
json.dump([[j[1],j[0]] for j in {(j[1],j[0]):j for j in jobs}.values()],open('work/cinci_tile_keys.json','w'))
