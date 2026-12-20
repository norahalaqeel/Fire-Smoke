"""Rebuild reported percentages from the saved detector counts."""
import csv, json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
h = json.loads((root/'results/hsv/metrics.json').read_text())
d = json.loads((root/'results/dino/metrics.json').read_text())
assert h['images']==d['images']==3099 and h['negative_images']==d['negative_images']==1375
print("Validation | TP FP FN | precision recall | clean alerts FAR")
def row(model, t, f, m, alarms):
    t,f,m,alarms = map(int,(t,f,m,alarms))
    assert t+m == (2176 if 'fire' in model else 1756)
    print(f"{model:14} {t:4} {f:4} {m:4}   {t/(t+f):.2%} {t/(t+m):.2%}   {alarms:4} {alarms/1375:.2%}")
row("HSV fire",h['TP'],h['FP'],h['FN'],h['false_alarm_images'])
for c in ('fire','smoke'):
    z=d['class_metrics'][c]
    row('DINO '+c,z['tp'],z['fp'],z['fn'],d['accepted_false_alarm_images'])
for z in csv.DictReader((root/'results/yolo/validation_counts.csv').open()):
    assert int(z['clean_images'])==1375
    row('YOLO '+z['class'],z['tp'],z['fp'],z['fn'],z['clean_alarms'])
print("DINO unfiltered FAR",format(d['raw_false_alarm_images']/1375,'.2%'))
print("Frozen YOLO | P R mAP50 mAP50-95 FAR small recall ms")
for z in csv.DictReader((root/'YOLO_Final_Results.csv').open(encoding='utf-8-sig')):
    print(z['Experiment'],*[format(float(z[k]),'.2%') for k in ('Precision','Recall','mAP50','mAP50-95')],
          format(int(z['False Alarms'])/int(z['Negative Images']),'.2%'),
          format(int(z['Detected Small Flames'])/int(z['Small Flames']),'.2%'),format(float(z['Inference_ms']),'.2f'))
