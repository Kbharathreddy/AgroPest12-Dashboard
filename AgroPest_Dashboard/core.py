"""Data loading and inference utilities for the AgroPest-12 presentation."""
from pathlib import Path
from collections import defaultdict
import json, hashlib, io
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; J=DATA/'jetson'; S=J/'AgroPest12_Shared'
MODELS=['YOLOv10n','YOLO11n','RT-DETR-R18']
COLORS=['#42cdb4','#60a5fa','#f6b96b']; OWNERS=['Bharath','Ritu','Udhaya']
def readj(p): return json.loads(Path(p).read_text())
METRICS=readj(DATA/'metrics.json'); FROZEN=readj(S/'frozen_test_annotations.json'); CLASSES={int(c['id']):c['name'] for c in FROZEN['categories']}
GT=defaultdict(list); ID_NAME={i['id']:Path(i['file_name']).name for i in FROZEN['images']}
for a in FROZEN['annotations']: GT[ID_NAME[a['image_id']]].append(a)
TEST=pd.read_csv(S/'test_manifest.csv'); BENCH=pd.read_csv(S/'benchmark_40_manifest.csv'); HASHES={Path(r.relative_path).name:r.sha256 for r in TEST.itertuples()}
BENCH_PATHS={Path(r.relative_path).name:S/'benchmark_images'/f'{r.image_id}_{Path(r.relative_path).name}' for r in BENCH.itertuples()}
PRED={}
for n in MODELS:
 d=defaultdict(list)
 for p in readj(DATA/'benchmark'/f'{n}.json'):d[p['filename']].append(p)
 PRED[n]=d

def class_table(n):
 p={'YOLOv10n':'evaluation/per_class_metrics.csv','YOLO11n':'standardized_per_class.csv','RT-DETR-R18':'standardized_evaluation/per_class_metrics.csv'}[n]
 return pd.read_csv(DATA/'models'/n/p)

def history(n):
 p='training/results.csv' if n=='YOLOv10n' else 'results.csv'
 df=pd.read_csv(DATA/'models'/n/p);df.columns=df.columns.str.strip();return df

def iou(a,b):
 x,y,w,h=a;X,Y,W,H=b
 inter=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y));u=w*h+W*H-inter
 return inter/u if u>0 else 0.

def match(ground,preds):
 used=set();tp=0
 for p in sorted(preds,key=lambda a:-a['score']):
  v,j=max(((iou(p['bbox'],a['bbox']),j) for j,a in enumerate(ground) if j not in used and a['category_id']==p['category_id']),default=(0,-1))
  if j>=0 and v>=.5: used.add(j);tp+=1
 fp=len(preds)-tp;fn=len(ground)-tp
 return {'TP':tp,'FP':fp,'FN':fn,'Precision':tp/(tp+fp) if tp+fp else 0,'Recall':tp/(tp+fn) if tp+fn else 0,'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0}

def draw(image,ann,color):
 im=image.convert('RGB').copy();d=ImageDraw.Draw(im);w,h=im.size
 try: font=ImageFont.truetype('DejaVuSans.ttf',max(14,round(min(w,h)/34)))
 except OSError:font=ImageFont.load_default()
 for a in ann:
  x,y,bw,bh=a['bbox'];x1=max(0,min(w-1,x));y1=max(0,min(h-1,y));x2=max(0,min(w-1,x+bw));y2=max(0,min(h-1,y+bh));
  if x2<=x1 or y2<=y1:continue
  label=CLASSES[int(a['category_id'])]+(f" {a['score']:.2f}" if 'score' in a else '')
  d.rectangle((x1,y1,x2,y2),outline=color,width=max(2,round(min(w,h)/180)))
  box=d.textbbox((0,0),label,font=font);tw=box[2]-box[0]+8;th=box[3]-box[1]+10;tx=min(x1,max(0,w-tw));ty=max(0,y1-th)
  d.rectangle((tx,ty,min(w-1,tx+tw),min(h-1,ty+th)),fill=color);d.text((tx+4,ty+2),label,font=font,fill='#102018')
 return im

def image_bytes(im):
 b=io.BytesIO();im.save(b,format='PNG');return b.getvalue()

def composite(panels):
 canvas=Image.new('RGB',(1280,1340),'#111f31');d=ImageDraw.Draw(canvas)
 try:font=ImageFont.truetype('DejaVuSans.ttf',24)
 except OSError:font=ImageFont.load_default()
 for i,(title,im) in enumerate(panels):
  x=(i%2)*640;y=(i//2)*670;d.text((x+12,y+5),title,fill='white',font=font);a=im.copy();a.thumbnail((632,630));canvas.paste(a,(x+(640-a.width)//2,y+34+(630-a.height)//2))
 return image_bytes(canvas)

def onnx_path(n):return DATA/'models'/n/('models/best.onnx' if n=='YOLOv10n' else 'weights/best.onnx')

def infer(n,image,session,conf=.25):
 """CPU ONNX reference. Separate from recorded test and Jetson benchmarks."""
 import cv2
 rgb=np.asarray(image.convert('RGB'));h,w=rgb.shape[:2]
 if n=='RT-DETR-R18':
  padded=cv2.resize(rgb,(640,640));scale=1.;left=top=0
 else:
  scale=min(640/w,640/h);nw,nh=round(w*scale),round(h*scale);left=round((640-nw)/2-.1);top=round((640-nh)/2-.1)
  padded=cv2.copyMakeBorder(cv2.resize(rgb,(nw,nh)),top,640-nh-top,left,640-nw-left,cv2.BORDER_CONSTANT,value=(114,114,114))
 x=np.ascontiguousarray(padded.transpose(2,0,1)[None],dtype=np.float32)/255.
 out=session.run(None,{session.get_inputs()[0].name:x})
 if n=='YOLOv10n':
  raw=out[0].reshape(-1,6);boxes=raw[:,:4].copy();scores=raw[:,4];cls=raw[:,5].astype(int)
 elif n=='YOLO11n':
  raw=out[0][0].T;xywh=raw[:,:4];sc=raw[:,4:];cls=sc.argmax(1);scores=sc.max(1);boxes=np.column_stack((xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2));keep=[]
  for c in np.unique(cls):
   ix=np.flatnonzero((cls==c)&(scores>=conf));b=boxes[ix];xy=np.column_stack((b[:,:2],b[:,2:]-b[:,:2]));ids=cv2.dnn.NMSBoxes(xy.tolist(),scores[ix].tolist(),float(conf),.70)
   if len(ids):keep.extend(ix[np.asarray(ids).reshape(-1)].tolist())
  keep=np.array(keep,dtype=int);boxes,scores,cls=boxes[keep],scores[keep],cls[keep]
 else:
  logits=next(a for a in out if a.shape[-1]==12)[0]; b=next(a for a in out if a.shape[-1]==4)[0];s=1/(1+np.exp(-np.clip(logits,-80,80)));ix=np.argsort(-s.ravel())[:100];scores=s.ravel()[ix];cls=ix%12;b=b[ix//12];boxes=np.column_stack((b[:,:2]-b[:,2:]/2,b[:,:2]+b[:,2:]/2));boxes*=np.array([w,h,w,h]);
 if n!='RT-DETR-R18':boxes=(boxes-np.array([left,top,left,top]))/scale
 boxes=np.clip(boxes,0,np.array([w,h,w,h]));res=[]
 for i in np.argsort(-scores)[:100]:
  x1,y1,x2,y2=boxes[i];c=int(cls[i]);score=float(scores[i]);
  if score>=conf and c in CLASSES and x2>x1 and y2>y1:res.append({'category_id':c,'score':score,'bbox':[float(x1),float(y1),float(x2-x1),float(y2-y1)]})
 return res
