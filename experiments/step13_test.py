"""MathSegNet STEP 13. Frozen evaluation using STEP 9 and STEP 11 routines."""
import hashlib
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'instruction', 'table'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def area(b):
    return max(0, b[2]-b[0]) * max(0, b[3]-b[1])


def overlap(a, b, *, ioa=False):
    x, y, X, Y = a
    l, t, r, z = b
    inter = area((max(l,x), max(t,y), min(r,X), min(z,Y)))
    return inter / max(1e-10, area(a) if ioa else area(a)+area(b)-inter)


def box(obj):
    return obj['bbox_xyxy']


def match(pred, gt, threshold, by_class=False):
    # Confidence-ordered, one-to-one matching within one page.
    used = set()
    result = {}
    for i, det in enumerate(pred):
        options = [(overlap(box(det), box(g)), j) for j, g in enumerate(gt)
                   if j not in used and (not by_class or det['class_name'] == g['class'])]
        score, j = max(options, default=(0, -1))
        if j >= 0 and score >= threshold:
            result[i] = j
            used.add(j)
    return result


def measure(ann, page, conf, iou, cover):
    if list(page['original_size_hw']) != [ann['height'], ann['width']]:
        raise ValueError(f"Different coordinate systems: {page['page_id']}")
    gtq = ann['questions']
    ids = {q['instance_id']: j for j, q in enumerate(gtq)}
    if len(ids) != len(gtq):
        raise ValueError('Duplicate question IDs')
    gte = [e for e in ann['elements'] if e['class'] not in SKIP and e['parent_id'] is not None]
    parent = [ids[e['parent_id']] for e in gte]
    ds = sorted((d for d in page['detections'] if d['confidence'] >= conf),
                key=lambda d: -d['confidence'])
    qs = [d for d in ds if d['class_name'] == 'question_region']
    es = [d for d in ds if d['class_name'] not in SKIP | {'question_region'}]
    qm = match(qs, gtq, iou)
    em = match(es, gte, iou, by_class=True)
    rev = {g: p for p, g in qm.items()}
    c = Counter(gt_questions=len(gtq), pred_questions=len(qs), matched_questions=len(qm),
                gt_elements=len(gte), pred_elements=len(es), matched_elements=len(em),
                correct_links=0, complete_crops=0, missing_content=0, foreign_content=0,
                violations=0, max_ioa_sum=0.0)
    # Inference heuristic uses predicted boxes only. Ties go to higher confidence.
    for i, e in enumerate(es):
        values = [overlap(box(e), box(q), ioa=True) for q in qs]
        score = max(values, default=0.0)
        c['max_ioa_sum'] += score
        c['violations'] += int(score < cover)
        if i in em and score >= RULES['link_ioa'] and qm.get(values.index(score)) == parent[em[i]]:
            c['correct_links'] += 1
    details = []
    for j, q in enumerate(gtq):
        own = [k for k, v in enumerate(parent) if v == j]
        if not own:
            raise ValueError(f"No eligible child GT in {ann['page_id']}, question {j}")
        missed, foreign = [], []
        if j not in rev:
            status = 'unmatched_question'
        else:
            crop = box(qs[rev[j]])
            for k, e in enumerate(gte):
                fraction = overlap(box(e), crop, ioa=True)
                if parent[k] == j and fraction < cover:
                    missed.append(e['object_id'])
                if parent[k] != j and fraction >= RULES['foreign_ioa']:
                    foreign.append(e['object_id'])
            c['missing_content'] += int(bool(missed))
            c['foreign_content'] += int(bool(foreign))
            c['complete_crops'] += int(not missed and not foreign)
            status = 'complete' if not missed and not foreign else 'incomplete_or_mixed'
        details.append(dict(page_id=ann['page_id'], instance_id=q['instance_id'],
                            status=status, insufficient_coverage=missed, foreign_elements=foreign))
    return c, details


def ratio(a, b):
    return round(a/b, 6) if b else None


def summarize(c):
    return dict(gt_questions=c['gt_questions'], predicted_questions=c['pred_questions'],
                matched_questions=c['matched_questions'], complete_crops=c['complete_crops'],
                complete_crop_rate=ratio(c['complete_crops'], c['gt_questions']),
                complete_crop_precision=ratio(c['complete_crops'], c['pred_questions']),
                crops_missing_content=c['missing_content'], crops_with_foreign_content=c['foreign_content'],
                gt_elements=c['gt_elements'], predicted_elements=c['pred_elements'],
                matched_elements=c['matched_elements'], correct_links=c['correct_links'],
                link_recall=ratio(c['correct_links'], c['gt_elements']),
                link_precision_over_all_predictions=ratio(c['correct_links'], c['pred_elements']),
                mean_max_ioa=ratio(c['max_ioa_sum'], c['pred_elements']),
                violations=c['violations'], violation_rate=ratio(c['violations'], c['pred_elements']))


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

DATA=ROOT/'data/hierarchical_2025_11'
RUNS={
 'B':('step9_training/single_head_control_v1','single',59,0),
 'C':('step9_training/dual_head_v1','dual',43,0),
 'D':('step10_training/hierarchy_w05_01','dual',74,.5)}
def save(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def manifest(data):
    with (data/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def audit(data):
    from PIL import Image
    gt={}
    for r in manifest(data):
        pid=r['page_id']
        ann=read(data/r['annotation'])
        if pid in gt or r['exam_id']!='2025_11' or r['split']!='test' or any(ann[k]!=r[k] for k in ['page_id','split','image','exam_id']):
            raise ValueError(r)
        with Image.open(data/r['image']) as im:
            if im.size!=(ann['width'],ann['height']): raise ValueError(pid)
            im.verify()
        gt[pid]=ann
    if set(gt)!={f'2025_11_p{i:03d}' for i in range(1,21)}:raise ValueError('Wrong test pages')
    counts=Counter(e['class'] for a in gt.values() for e in a['elements'])
    nq=sum(len(a['questions']) for a in gt.values())
    if (nq,sum(counts.values()),counts['instruction'],counts['table'],counts['question_number'])!=(46,473,4,1,46):
        raise ValueError(counts)
    print('TEST 20 pages, 46 questions, 469 detection elements, 468 extraction elements')
    return gt

def score(gt,pages,code):
    if len(pages)!=len(gt) or {p['page_id'] for p in pages}!=set(gt):raise ValueError('Wrong predictions')
    rows=[];details={};logs=[]
    if code=='E':
        pairs=[fuse(p) for p in pages]
        pages=[p for p,_ in pairs]
        logs=[m for _,lst in pairs for m in lst]
    for pad in [0,8]:
        counts=Counter();items=[]
        for p in pages:
            c, d = measure(
                gt[p['page_id']], padded(p, pad),
                RULES['conf'], RULES['match_iou'], RULES['own_ioa'],
            )
            counts.update(c);items.extend(d)
        row=dict(model=code,pad=pad,merges=len(logs),**summarize(counts))
        if row['gt_elements']!=468 or row['gt_questions']!=46:raise ValueError(row)
        rows.append(row);details[f'{code}_pad{pad}']=items
        print(code,pad,'complete',row['complete_crops'],'/46','precision',row['complete_crop_precision'],'link recall',row['link_recall'])
    return rows,details,logs

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    gt=audit(DATA)
    old=manifest(ROOT/'data/hierarchical')
    if any(r['exam_id']=='2025_11' and r['split'] in ('train','valid') for r in old):raise ValueError('Exam leakage')
    base=ROOT/'yolo11m.pt'
    paths={k:ROOT/'results'/v[0]/'weights/best.pt' for k,v in RUNS.items()}
    missing=[str(p) for p in [base,*paths.values()] if not p.is_file()]
    if missing: raise FileNotFoundError('Missing files:\n'+'\n'.join(missing))
    import train_dual_head as t
    if RULES['conf'] < t.CONF:
        raise ValueError("Extraction confidence must be at least the detector threshold.")
    torch=t.torch
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    ds=t.HierarchicalPageDataset(DATA,'test',(1024,736))
    for i in range(len(ds)):ds[i]
    loader=t.DataLoader(ds,batch_size=1,shuffle=False,num_workers=0,collate_fn=t.collate_pages)
    meta={}
    for code,path in paths.items():
        run,arch,epoch,weight=RUNS[code]
        ck=torch.load(path,map_location='cpu',weights_only=True)
        cfg=ck['config']
        if (ck['architecture'],ck['epoch'],cfg.get('hierarchy_weight',0),cfg['height'],cfg['width'])!=(arch,epoch,weight,1024,736):
            raise ValueError(f'Unexpected checkpoint {code}: {cfg}, epoch {ck["epoch"]}')
        model=t.make_model(arch,str(base))
        model.load_state_dict(ck['model_state'],strict=True)
        meta[code]=dict(run=run,epoch=epoch,architecture=arch,weight=weight,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(code,run,epoch,'OK')
        del model,ck
    print('STEP13 CHECK PASS')
    if args.check:return
    out=ROOT/'results/step13_test'/datetime.now().strftime('2025_11_%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    report=dict(exam='2025_11',split='test',checkpoints=meta,torch=str(torch.__version__),ultralytics=str(t.ultralytics.__version__),
                detection_protocol=dict(conf=t.CONF,nms_iou=t.NMS_IOU,max_det=t.MAX_DET,excluded=['instruction']),
                extraction_protocol=dict(**RULES,excluded=sorted(SKIP),padding=[0,8],E='D + fusion'),
                detection={},extraction=[],merges=[])
    details={}
    for code,path in paths.items():
        arch=RUNS[code][1]
        model=t.make_model(arch,str(base))
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model_state'],strict=True)
        model=model.to(device).eval()
        with torch.no_grad():
            metrics,pages=t.evaluate(model,t.make_criterion(model,arch),loader,arch,device,retain_predictions=True)
        del model
        if metrics['validation_instances']!=515 or metrics['validation_pages']!=20:raise ValueError('Test count mismatch')
        report['detection'][code]={k.replace('validation_','test_'):v for k,v in metrics.items()}
        save(out/f'{code}_predictions.json',dict(coordinate_space='original_page_xyxy_pixels',confidence_threshold=t.CONF,class_mapping=t.NAMES,pages=pages))
        for tag in ([code,'E'] if code=='D' else [code]):
            rows,items,logs=score(gt,pages,tag)
            report['extraction'].extend(rows);details.update(items);report['merges'].extend(logs)
    save(out/'question_details.json',details)
    with (out/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(report['extraction'][0]))
        writer.writeheader();writer.writerows(report['extraction'])
    save(out/'test_report.json',report)
    print('STEP13 DONE',out)

if __name__=='__main__':main()
