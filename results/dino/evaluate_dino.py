"""Evaluate saved DINO predictions; no inference or training required.
Usage: python evaluate_dino.py INPUT.zip --out OUTPUT_FOLDER
Policy: retain exact fire/smoke labels; reject ambiguous phrases, report their
counts and raw alarm rate separately. No NMS or threshold retuning.
Box matching: descending IoU, same class, one-to-one, IoU >= 0.50.
"""
import argparse, csv, hashlib, json, math, zipfile
from pathlib import Path
from collections import Counter

def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0.0

def evaluate(src,out):
    out.mkdir(parents=True,exist_ok=True)
    totals={k:Counter() for k in ('smoke','fire')}; rows=[];phrases=Counter();categories=Counter();ambiguous=[]
    with zipfile.ZipFile(src) as z:
        data=json.loads(z.read('dino_validation_predictions.json'))
        assert len(data['predictions'])==3099
        for name,p in sorted(data['predictions'].items()):
            assert len(p['boxes'])==len(p['labels'])==len(p['scores'])
            gt=[]
            for line in z.read('labels/'+Path(name).stem+'.txt').decode().splitlines():
                if not line.strip():continue
                cl,x,y,w,h=map(float,line.split());assert cl in (0,1) and w>=0 and h>=0
                W,H=p['width'],p['height']
                gt.append((('smoke','fire')[int(cl)],[(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H]))
            category=','.join(sorted({k for k,b in gt})) or 'neither';categories[category]+=1
            row={'image':name,'category':category,'raw_alarm':int(bool(p['boxes'])),'accepted_alarm':int(any(k in totals for k in p['labels'])),'ambiguous_boxes':sum(k not in totals for k in p['labels'])}
            for box,score,label in zip(p['boxes'],p['scores'],p['labels']):
                assert len(box)==4 and all(math.isfinite(v) for v in box) and math.isfinite(score)
                assert box[2]>=box[0] and box[3]>=box[1]
                phrases[label]+=1
                if label not in totals:ambiguous.append({'image':name,'label':label,'score':score,'box':box})
            for cl in totals:
                g=[b for k,b in gt if k==cl];pred=[b for b,k in zip(p['boxes'],p['labels']) if k==cl]
                matches=sorted([(iou(a,b),i,j) for i,a in enumerate(pred) for j,b in enumerate(g)],reverse=True)
                usedp=set();usedg=set()
                for ov,i,j in matches:
                    if ov<0.5:break
                    if i not in usedp and j not in usedg:usedp.add(i);usedg.add(j)
                counts={'tp':len(usedp),'fp':len(pred)-len(usedp),'fn':len(g)-len(usedg)}
                totals[cl].update(counts)
                row.update({cl+'_'+key:value for key,value in counts.items()})
            rows.append(row)
    negatives=[r for r in rows if r['category']=='neither']
    for cl,v in totals.items():
        v['precision']=v['tp']/(v['tp']+v['fp']) if v['tp']+v['fp'] else 0
        v['recall']=v['tp']/(v['tp']+v['fn']) if v['tp']+v['fn'] else 0
        v['f1']=2*v['tp']/(2*v['tp']+v['fp']+v['fn']) if 2*v['tp']+v['fp']+v['fn'] else 0
    result={'images':len(rows),'settings':data['settings'],'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'matching':'same class; descending IoU; one-to-one; IoU >= 0.50','label_policy':'Reject phrases other than exact fire or smoke; no NMS, no score retuning. Diagnostic postprocessing policy chosen after inspecting saved outputs.','class_metrics':totals,'categories':categories,'predicted_phrases':phrases,'ambiguous_boxes':len(ambiguous),'ambiguous_images':sum(r['ambiguous_boxes']>0 for r in rows),'negative_images':len(negatives),'raw_false_alarm_images':sum(r['raw_alarm'] for r in negatives),'accepted_false_alarm_images':sum(r['accepted_alarm'] for r in negatives)}
    for prefix in ('raw','accepted'):result[prefix+'_false_alarm_rate']=result[prefix+'_false_alarm_images']/len(negatives)
    result['limitations']=['Validation only; supplied split may include related video frames.','mAP not reported: export was filtered at score 0.25 and contains ambiguous text labels; full class scoring needs a revised export.','No raw images in archive; cannot independently review visual errors.','Runtime screenshot shows 28.7 minutes; not a controlled model-only latency benchmark.']
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    (out/'ambiguous_predictions.json').write_text(json.dumps(ambiguous,indent=2))
    with (out/'per_image_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(result,indent=2))
    return result
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('input',type=Path);parser.add_argument('--out',type=Path,default=Path('results'));args=parser.parse_args();evaluate(args.input,args.out)
