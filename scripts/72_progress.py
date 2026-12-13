import os,json,time,sys
sys.path.insert(0,'.')
src=open('scripts/70_fetch_cinci_tiles.py',encoding='utf8').read().split("print(len(jobs)")[0]
exec(src)
from collections import Counter
def done(j): 
    p=f'work/cinci_tiles/{j[1]}/{j[2]}/{j[3]}/{j[4]}.png'; return os.path.exists(p) or os.path.exists(p+'.none')
tot=Counter(); dn=Counter()
for j in jobs:
    tot[j[5]]+=1; dn[j[5]]+=done(j)
t0=sum(dn.values()); time.sleep(20); dn2=Counter()
for j in jobs: dn2[j[5]]+=done(j)
rate=(sum(dn2.values())-t0)/20
for e in ('1950','1934','1922','1904','1891'): print(e,dn2[e],'/',tot[e],'%.0f%%'%(100*dn2[e]/tot[e]))
T=sum(tot.values()); D=sum(dn2.values()); print('all',D,'/',T,'%.0f%%'%(100*D/T),'| rate %.1f tiles/s'%rate,'| ETA all %.0f min, 1950 %.0f min'%((T-D)/max(rate,.1)/60,(tot['1950']-dn2['1950'])/max(rate,.1)/60))
