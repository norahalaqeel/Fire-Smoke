"""Run next to Frozen_Test_1000.zip. Adapted from U_ntitled1ipynb.ipynb.
First 750 entries are indoor images, last 250 are D-Fire negatives.
Rows for each cutoff give TP, FP, FN, alarm flag and matched small fires.
"""
import cv2 as c, numpy as np,zipfile,csv,json
from pathlib import Path
c.setNumThreads(1)
z=zipfile.ZipFile('Frozen_Test_1000.zip')
assert [p.split('/')[0] for p in z.read('all_test_files.txt').decode().splitlines()]==['indoor']*750+['dfire']*250
rows=[]
def overlap(a,b):
 x,y,u,v=a;X,Y,U,V=b
 inter=max(0,min(u,U)-max(x,X))*max(0,min(v,V)-max(y,Y))
 return inter/((u-x)*(v-y)+(U-X)*(V-Y)-inter)
def evaluate(p,g):
 pairs=sorted([(overlap(a,b),i,j) for i,a in enumerate(p) for j,b in enumerate(g)],reverse=True)
 used=set();hit=set()
 for s,i,j in pairs:
  if s>=.5 and i not in used and j not in hit:used.add(i);hit.add(j)
 return [len(hit),len(p)-len(hit),len(g)-len(hit),int(bool(p)),sum(j in hit for j,b in enumerate(g) if (b[2]-b[0])*(b[3]-b[1])<.01*w*h)]
for f in z.read('all_test_files.txt').decode().splitlines():
 src,name=f.split('/',1)
 im=c.imdecode(np.frombuffer(z.read(name),np.uint8),1)
 h,w=im.shape[:2]
 g=[]
 for line in z.read(name.replace('/images/','/labels/')[:-4]+'.txt').decode().splitlines():
  k,x,y,a,b=map(float,line.split())
  if k==1:g.append([(x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h])
 mask=c.inRange(c.cvtColor(im,c.COLOR_BGR2HSV),(5,100,100),(35,255,255))
 cont=c.findContours(mask,c.RETR_EXTERNAL,c.CHAIN_APPROX_SIMPLE)[0]
 def boxes(t):
  return [[x,y,x+a,y+b] for d in cont if c.contourArea(d)>t for x,y,a,b in [c.boundingRect(d)]]
 p=boxes(500);q=boxes(100)
 rows.append([name,g,p,q,evaluate(p,g),evaluate(q,g),sum((b[2]-b[0])*(b[3]-b[1])<.01*w*h for b in g),w,h])
json.dump(rows,open('audit.json','w'))

import numpy as np,json,io,zipfile
from PIL import Image,ImageDraw,ImageFont
r=json.load(open('audit.json'));z=zipfile.ZipFile('Frozen_Test_1000.zip')
rng=np.random.default_rng(42)
for j in (4,5):
 a=np.array([x[j]+[x[6]] for x in r])
 print(a[:750].sum(0),a[750:].sum(0),a.sum(0))
 def stat(x,y):
  t,f,m,_,s,n=x.sum(0)
  return np.array([t/(t+f),t/(t+m),s/n,y[:,3].mean()])*100
 print(stat(a[:750],a[750:]),np.percentile([stat(a[rng.integers(750,size=750)],a[rng.integers(750,1000,size=250)]) for _ in range(2000)],[2.5,97.5],axis=0))
print('neg alarm changes',sum(x[4][3]!=x[5][3] for x in r[750:]))
groups=[[x for x in r[:750] if x[4][2] and not x[2]],[x for x in r[:750] if x[4][2] and x[2]],[x for x in r[750:] if x[2]]]
print(list(map(len,groups)))
sample=sum([g[:k] for g,k in zip(groups,[10,10,5])],[])
print('fix',[(j,sum(x[j][2] for x in sample),sum(x[j][0] for x in sample)) for j in (4,5)])
import cv2,csv
with open('HSV_errors_25.csv','w',newline='') as fh:
 w=csv.writer(fh);w.writerow(['case','filename','group','missed_fire','false_boxes','missed_after_fix'])
 for j,x in enumerate(sample):
  w.writerow([j+1,x[0],['no candidate','miss despite candidates','negative alarm'][j//10],x[4][2],x[4][1],x[5][2]])
with open('HSV_test_counts.csv','w',newline='') as fh:
 w=csv.writer(fh);w.writerow(['image','area_cutoff','tp','fp','fn','alarm','small_tp','small_gt'])
 for x in r:
  for k,t in [(4,500),(5,100)]:w.writerow([x[0],t,*x[k],x[6]])
