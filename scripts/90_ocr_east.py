"""OCR street labels on east 1950 sheets with the built-in Windows OCR, at 24 rotations (labels follow street angles).
Writes work/ocr/<sheet>.json: words with centre in scan px (unrotated frame)."""
import sys,os,json,subprocess,numpy as np,cv2
ANG=list(range(0,360,15)); SH=[int(a) for a in sys.argv[1:]]
for n in SH:
    im=cv2.imread(f'scans/newport1950/newport1950_s{n:04d}.jpg'); h,w=im.shape[:2]; c=np.array([w/2,h/2])
    files=[]; M={}
    for a in ANG:
        R=cv2.getRotationMatrix2D((w/2,h/2),a,1.0); cs,sn=abs(R[0,0]),abs(R[0,1]); W=int(h*sn+w*cs); H=int(h*cs+w*sn)
        R[0,2]+=W/2-w/2; R[1,2]+=H/2-h/2; M[a]=R
        f=os.path.abspath(f'work/ocr/_r{a}.png'); cv2.imwrite(f,cv2.warpAffine(im,R,(W,H),borderValue=(235,235,235))); files.append(f)
    open('work/ocr/_list.txt','w').write('\n'.join(files))
    subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File','work/winocr_batch.ps1','-List',os.path.abspath('work/ocr/_list.txt'),'-OutFile',os.path.abspath('work/ocr/_out.json')],check=True,capture_output=True)
    res=json.load(open('work/ocr/_out.json',encoding='utf-8-sig')); words=[]
    for a in ANG:
        f=os.path.abspath(f'work/ocr/_r{a}.png'); v=res.get(f) or []
        if isinstance(v,dict): v=[v]
        Ri=cv2.invertAffineTransform(M[a])
        for o in v:
            p=Ri@np.array([o['x']+o['w']/2,o['y']+o['h']/2,1.0]); words.append(dict(t=o['t'],ang=a,x=float(p[0]),y=float(p[1]),h=o['h']))
    json.dump(words,open(f'work/ocr/s{n}.json','w')); print(n,len(words),'words',flush=True)
