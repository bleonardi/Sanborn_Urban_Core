"""Local labeling app. Serves the project folder (so index.html still works) plus /label/ UI.
Run: .venv\Scripts\python labeler\server.py   (port 8000)"""
import json, os, csv, random, threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
CAND=json.load(open('work/candidates.json')) if os.path.exists('work/candidates.json') else []
CAND+=json.load(open('work/newport_candidates.json')) if os.path.exists('work/newport_candidates.json') else []
LAB='work/labels.csv'; lock=threading.Lock()
labels={}
if os.path.exists(LAB):
    for r in csv.reader(open(LAB)): labels[int(r[0])]=r[1]
def save():
    with open(LAB,'w',newline='') as f: csv.writer(f).writerows(labels.items())
class H(SimpleHTTPRequestHandler):
    def log_message(self,*a): pass
    def js(self,o):
        b=json.dumps(o).encode(); self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        p=urlparse(self.path).path
        if p=='/label/' or p=='/label': self.path='/labeler/index.html'
        elif p=='/check/' or p=='/check': self.path='/labeler/check.html'
        elif p=='/api/sheets':
            import os
            if 'set=1950' in self.path:   # 1950 set (all sheets incl. baked east ones); nudges saved separately in work/georef_review_1950.json
                G5=json.load(open('work/newport1950_georef.json')); out=[]
                for k,v in sorted(G5.items(),key=lambda kv:int(kv[0])):
                    b='overlay/newport1950/s%04d'%int(k); ext='webp' if os.path.exists(b+'.webp') else 'png'
                    out.append(dict(id=int(k),url='/%s.%s?v=%d'%(b,ext,int(os.path.getmtime(b+'.'+ext))),bounds=v['bounds'],approx=bool(v.get('approx')),score=v.get('score')))
                rv=json.load(open('work/georef_review_1950.json')) if os.path.exists('work/georef_review_1950.json') else {}
                return self.js({'sheets':out,'review':rv})
            G={}
            for f in ('work/newport1910_georef.json','work/newport1910_georef_south.json','work/newport1910_georef_extra.json','work/newport1910_georef_fit.json'):
                if os.path.exists(f): G.update({str(k):v for k,v in json.load(open(f)).items()})
            E={}
            if os.path.exists('work/newport1950_georef_east.json'): E={str(k):v for k,v in json.load(open('work/newport1950_georef_east.json')).items()}
            G.update(E)
            out=[]
            for k,v in sorted(G.items(),key=lambda kv:int(kv[0])):
                b=('overlay/newport1950/s%04d' if k in E else 'overlay/newport1910/s%04d')%int(k); ext='webp' if os.path.exists(b+'.webp') else 'png'
                out.append(dict(id=int(k),url='/%s.%s?v=%d'%(b,ext,int(os.path.getmtime(b+'.'+ext))),bounds=v['bounds'],approx=bool(v.get('approx')),score=v.get('score')))
            rv=json.load(open('work/georef_review.json')) if os.path.exists('work/georef_review.json') else {}
            return self.js({'sheets':out,'review':rv})
        elif p=='/api/next':
            with lock:
                todo=[c for c in CAND if c['id'] not in labels]
                c=random.choice(todo) if todo else None
                return self.js({'c':c,'done':len(labels),'total':len(CAND),'counts':{k:list(labels.values()).count(k) for k in set(labels.values())}})
        return super().do_GET()
    def do_POST(self):
        if urlparse(self.path).path=='/api/review':
            d=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            with lock: json.dump(d,open('work/georef_review_1950.json' if 'set=1950' in self.path else 'work/georef_review.json','w'),indent=1)
            return self.js({'ok':1})
        if urlparse(self.path).path=='/api/label':
            d=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            with lock:
                if d['label']=='undo':
                    if d.get('id') in labels: del labels[d['id']]
                else: labels[int(d['id'])]=str(d['label'])
                save()
            return self.js({'ok':1})
ThreadingHTTPServer(('0.0.0.0',8000),H).serve_forever()
