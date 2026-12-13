"""Fine-tune a small CNN on hand labels (floors 1-6). Reports held-out accuracy, then predicts all candidates.
Usage: .venv\Scripts\python scripts\20_train_floors.py"""
import json, csv, os, random, numpy as np, torch, torch.nn as nn, torchvision
from PIL import Image
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
random.seed(0); torch.manual_seed(0)
cand={c['id']:c for c in json.load(open(f'{ROOT}/work/candidates.json'))}
lab={int(r[0]):r[1] for r in csv.reader(open(f'{ROOT}/work/labels.csv'))}
data=[(i,int(l)-1) for i,l in lab.items() if l in list('123456')]
print(len(data),'labeled; class counts',np.bincount([y for _,y in data],minlength=6))
def load(i,flip=False,shift=0):
    im=Image.open(f'{ROOT}/work/crops/{i}.png').convert('RGB')
    if shift: im=im.crop((shift,shift,192-shift,192-shift)).resize((192,192))
    a=np.asarray(im.resize((160,160)),dtype=np.float32)/255
    return torch.from_numpy(a.transpose(2,0,1))
random.shuffle(data); nv=max(1,len(data)//5); val,tr=data[:nv],data[nv:]
m=torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
m.fc=nn.Linear(512,6); opt=torch.optim.AdamW(m.parameters(),1e-3 if False else 3e-4)
for ep in range(12):
    m.train(); random.shuffle(tr); tl=0
    for k in range(0,len(tr),16):
        b=tr[k:k+16]; x=torch.stack([load(i,shift=random.choice([0,4,8])) for i,_ in b]); y=torch.tensor([t for _,t in b])
        opt.zero_grad(); l=nn.functional.cross_entropy(m(x),y); l.backward(); opt.step(); tl+=l.item()
    m.eval()
    with torch.no_grad(): p=m(torch.stack([load(i) for i,_ in val])).argmax(1)
    acc=(p==torch.tensor([t for _,t in val])).float().mean().item()
    print(f'epoch {ep+1} loss {tl:.2f} val acc {acc:.2f} (n={len(val)})')
torch.save(m.state_dict(),f'{ROOT}/work/floors.pt')
out=[]
with torch.no_grad():
    ids=list(cand)
    for k in range(0,len(ids),64):
        b=ids[k:k+64]; pr=torch.softmax(m(torch.stack([load(i) for i in b])),1)
        for i,p in zip(b,pr): out.append((i,int(p.argmax())+1,round(float(p.max()),3)))
with open(f'{ROOT}/work/floors_pred.csv','w',newline='') as f: csv.writer(f).writerows([('id','floors','conf')]+out)
print('predicted',len(out))
