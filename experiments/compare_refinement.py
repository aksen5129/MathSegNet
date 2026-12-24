"""STEP 11-B-4. Post-NMS complementary box fusion. Run from MathSegNet.
No training, no source edits. Ground truth only enters evaluation.
"""
import csv, json
from collections import Counter
from pathlib import Path
from datetime import datetime
if __package__:
    from .evaluate_question_extraction import read, measure, summarize, box, overlap
else:
    from evaluate_question_extraction import read, measure, summarize, box, overlap

ROOT=Path(__file__).resolve().parents[1]
RUNS={'dual':'step9_training/dual_head_v1','w05':'step10_training/hierarchy_w05_01','w20':'step10_training/hierarchy_w20_01'}
RULES = dict(
    conf=0.25, anchor=0.70, min_x_overlap=0.80, min_y_overlap=0.35,
    match_iou=0.50, own_ioa=0.90, foreign_ioa=0.50, link_ioa=0.50,
    anchor_ioa=0.50,
)

def inside(d,b):
    return overlap(box(d), b, ioa=True) >= RULES['anchor_ioa']

def fuse(page):
    active=[d for d in page['detections'] if d['confidence']>=RULES['conf']]
    qs=[d for d in active if d['class_name']=='question_region']
    nums=[d for d in active if d['class_name']=='question_number' and d['confidence']>=RULES['anchor']]
    opts=[d for d in active if d['class_name']=='question_choice' and d['confidence']>=RULES['anchor']]
    candidates=[]
    for i,u in enumerate(qs):
        a,b,c,d=box(u)
        for j,l in enumerate(qs):
            x,y,X,Y=box(l)
            if not b<y<d<Y: continue
            if min(c-a,X-x,d-b,Y-y)<=0: continue
            xo=(min(c,X)-max(a,x))/min(c-a,X-x)
            yo=(d-y)/min(d-b,Y-y)
            if xo<RULES['min_x_overlap'] or yo<RULES['min_y_overlap']: continue
            union=[min(a,x),b,max(c,X),Y]
            n=[v for v in nums if inside(v,union)]
            o=[v for v in opts if inside(v,union)]
            if len(n)!=1 or len(o)!=1: continue
            if not (inside(n[0],box(u)) and not inside(n[0],box(l)) and
                    inside(o[0],box(l)) and not inside(o[0],box(u))): continue
            candidates.append((xo*yo,i,j,union))
    used=set(); merges=[]; fused=[]
    for score,i,j,union in sorted(candidates,reverse=True):
        if i in used or j in used: continue
        used.update((i,j))
        fused.append(dict(qs[i],bbox_xyxy=union,confidence=max(qs[i]['confidence'],qs[j]['confidence'])))
        merges.append(dict(page_id=page['page_id'],upper=box(qs[i]),lower=box(qs[j]),union=union))
    kept=[v for v in page['detections'] if v['class_name']!='question_region' or v['confidence']<RULES['conf']]
    return dict(page,detections=kept+[q for i,q in enumerate(qs) if i not in used]+fused),merges

def padded(page,m):
    h,w=page['original_size_hw']
    delta=m/min(736/w,1024/h)
    out=[]
    for obj in page['detections']:
        if obj['class_name']=='question_region':
            a,b,c,d=box(obj)
            obj=dict(obj,bbox_xyxy=[max(0,a-delta),max(0,b-delta),min(w,c+delta),min(h,d+delta)])
        out.append(obj)
    return dict(page,detections=out)

def main():
    data=ROOT/'data/hierarchical'
    with (data/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        gt={r['page_id']:read(data/r['annotation']) for r in csv.DictReader(f) if r['split']=='valid'}
    if not gt: raise ValueError('Missing valid annotations')
    report={'rules':RULES,'models':{}}
    for name,path in RUNS.items():
        src=read(ROOT/'results'/path/'predictions.json')
        pages=src['pages']
        if src['coordinate_space']!='original_page_xyxy_pixels' or src['confidence_threshold'] > RULES['conf'] or len(pages)!=len(gt) or {p['page_id'] for p in pages}!=set(gt):
            raise ValueError('Incompatible prediction file: '+path)
        merged=[]; logs=[]
        for page in pages:
            new,log=fuse(page)
            merged.append(new); logs.extend(log)
        res={'merges':logs,'scores':{},'changes':{}}
        for pad in [0,8]:
            base={}
            for kind,group in [('original',pages),('fusion',merged)]:
                key=f'{kind}_pad{pad}'
                totals=Counter(); changes=[]
                for page in group:
                    pid=page['page_id']
                    cnt, info = measure(
                        gt[pid], padded(page, pad),
                        RULES['conf'], RULES['match_iou'], RULES['own_ioa'],
                        link_ioa=RULES['link_ioa'], foreign_ioa=RULES['foreign_ioa'],
                    )
                    totals.update(cnt)
                    for row in info:
                        k=(pid,row['instance_id'])
                        if kind=='original': base[k]=row
                        elif row!=base[k]: changes.append({'before':base[k],'after':row})
                stats=summarize(totals)
                res['scores'][key]=stats
                if kind=='fusion': res['changes'][key]=changes
                print(name,key,'complete',stats['complete_crops'],'/',stats['gt_questions'],'pred',stats['predicted_questions'],'foreign',stats['crops_with_foreign_content'])
        report['models'][name]=res
    dest=ROOT/'results'/'step11_refinement'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True)
    output=dest/'refinement_report.json'
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(output)
if __name__=='__main__': main()
