"""Fit the 1950 key map (scans/newport1950/newport1950_0000.jpg) to the placed 1910 sheets, then predict world centres for the unplaced east sheets.
Writes work/east_prior.json {sheet: {key:[x,y], world:[mx,my], lon,lat, rot_deg}}"""
import sys,json,numpy as np
sys.path.insert(0,'scripts')
from georef_lib import *
G={}
for f in ('newport1910_georef','newport1910_georef_south','newport1910_georef_extra','newport1910_georef_fit'): G.update({str(k):v for k,v in json.load(open(f'work/{f}.json')).items()})
KNOWN={66:(733,209),74:(725,255),72:(632,258),73:(679,257),63:(605,184),64:(652,188),65:(689,193),62:(572,168),44:(308,376),59:(451,243),55:(415,268),49:(375,299),6:(245,418),
 33:(303,656),38:(314,706),37:(283,732),36:(235,748),35:(203,769),41:(153,789),42:(179,827),43:(164,933),34:(356,546),39:(389,586),40:(408,618)}
NEW={91:(789,594),93:(861,667),92:(789,686),89:(760,738),90:(811,737),78:(704,753),79:(758,789),80:(768,835),95:(824,817),96:(699,872),88:(766,888),97:(586,892),81:(759,942),82:(634,950),83:(705,971),76:(472,886),75:(387,916)}
def cen(k): A=np.array(G[str(k)]['A']); return A@np.array([3271/2,3839/2,1.0])
P=[(np.array(v,float),cen(k)) for k,v in KNOWN.items() if str(k) in G]
def sim(src,dst):   # similarity (with reflection allowed: key map has y down, world y up) via least squares: [x',y']=[[a,-b],[b,a]]·[x,-y]... do general 2x3 affine constrained: dst = s R diag(1,-1) src + t
    S=np.c_[src[:,0],-src[:,1]]; 
    sm,dm=S.mean(0),dst.mean(0); X=S-sm; Y=dst-dm
    a=(X*Y).sum()/ (X**2).sum(); b=(X[:,0]*Y[:,1]-X[:,1]*Y[:,0]).sum()/(X**2).sum()
    M=np.array([[a,-b],[b,a]]); t=dm-M@sm; return M,t
src=np.array([p[0] for p in P]); dst=np.array([p[1] for p in P]); keep=np.ones(len(P),bool)
for it in range(4):
    M,t=sim(src[keep],dst[keep]); pred=(M@np.c_[src[:,0],-src[:,1]].T).T+t; r=np.hypot(*(pred-dst).T)
    print('iter',it,'rms %.0f m'%np.sqrt((r[keep]**2).mean()),'scale %.2f m/px'%np.hypot(M[0,0],M[1,0]),'rot %.1f'%np.degrees(np.arctan2(M[1,0],M[0,0])))
    keep=r<max(80,np.median(r)*2)
print('resid m',dict(zip([k for k in KNOWN if str(k) in G],np.round(r).astype(int))))
out={}
for k,v in NEW.items():
    w=M@np.array([v[0],-v[1]])+t; lon,lat=unmerc(*w); out[k]=dict(key=v,world=w.tolist(),lon=lon,lat=lat)
    print(k,'lon %.4f lat %.4f'%(lon,lat))
json.dump(dict(M=M.tolist(),t=t.tolist(),sheets=out),open('work/east_prior.json','w'))
