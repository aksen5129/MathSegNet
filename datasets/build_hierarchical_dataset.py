"""MathSegNet STEP 6. Run from project root; place in datasets/.
Uses verified full-page YOLO detection labels, never edits source labels.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/annotations/content'
RENDERS = ROOT / 'data/processed/images'
PDFS = ROOT / 'data/raw/pdfs'
PAIRS = ROOT / 'data/splits/hierarchy_pairs.csv'
OLD_PAIRS = ROOT / 'data/splits/density_pairs.csv'
OVERRIDES = ROOT / 'data/splits/hierarchy_overrides.csv'
DEST = ROOT / 'data/hierarchical'
OUT = ROOT / 'outputs/hierarchy'
REPORT = ROOT / 'results/hierarchy'
CLASSES = ['equation','geometry','graph','instruction','question_choice',
           'question_number','question_region','table','text']
ELEMENTS = [c for c in CLASSES if c != 'question_region']
EXTS = {'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'}
THRESHOLD = .90
PAIR_FIELDS = ['split','image','page_id','verified','notes']
OVERRIDE_FIELDS = ['split','page_id','object_id','parent_id','notes']
ISSUE_FIELDS = ['split','page_id','object_id','class','issue','details']
COLORS = [(255,130,20),(0,140,255),(80,170,20),(20,20,230),(180,60,150),
          (100,100,100),(0,180,200),(50,170,170)]  # BGR, by ELEMENTS


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def read_img(path):
    if not path.is_file(): raise FileNotFoundError(path)
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise ValueError(f'Unreadable image: {path}')
    return img


def save_img(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode('.png', img)
    if not ok: raise ValueError(f'Cannot encode: {path}')
    buf.tofile(str(path))


def class_names():
    raw = yaml.safe_load((DATA/'data.yaml').read_text(encoding='utf-8-sig'))['names']
    names = dict(enumerate(raw)) if isinstance(raw, list) else {int(k):v for k,v in raw.items()}
    if names != dict(enumerate(CLASSES)):
        raise ValueError(f'Unexpected class mapping: {names}')
    return names


def init():
    class_names()
    if PAIRS.exists():
        print(f'Existing manifest kept: {PAIRS}'); return
    old = {r['image']:r for r in read_csv(OLD_PAIRS)} if OLD_PAIRS.exists() else {}
    rows = []
    for split in ('train','valid','test'):
        folder = DATA/split/'images'
        if not folder.is_dir(): continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in EXTS: continue
            prev = old.get(p.name,{}) if split == 'train' else {}
            m = re.match(r'^(\d{4})[-_](\d{2})(?:-pdf)?_page_(\d+)(?:_|\.|$)', p.name, re.IGNORECASE)
            guessed = f'{m[1]}_{m[2]}_p{int(m[3]):03d}' if m else ''
            rows.append(dict(split=split,image=p.name,page_id=prev.get('page_id') or guessed,
                verified=prev.get('verified','') if prev.get('page_id') else '',
                notes=prev.get('notes','') if prev else ''))
    if not rows: raise ValueError('No content dataset images found')
    write_csv(PAIRS, PAIR_FIELDS, rows)
    if not OVERRIDES.exists(): write_csv(OVERRIDES, OVERRIDE_FIELDS, [])
    print('Manifest:', PAIRS)
    print('Images:', dict(Counter(r['split'] for r in rows)))
    print('Verified inherited:', sum(verified(r) for r in rows))


def verified(r): return r['verified'].strip().lower() == 'yes'


def page_parts(page):
    m = re.fullmatch(r'(\d{4}_\d{2})_p(\d{3,})',page)
    if not m or int(m[2]) < 1: raise ValueError(f'Invalid page_id: {page}')
    return m[1], int(m[2])


def rows():
    rr = read_csv(PAIRS)
    for r in rr:
        if r['split'] not in ('train','valid','test'): raise ValueError(r)
        if r['page_id']: page_parts(r['page_id'])
        if verified(r) and not r['page_id']: raise ValueError(f'Verified but no page_id: {r}')
    return rr


def extract():
    groups = defaultdict(set)
    for r in rows():
        if not r['page_id']: continue
        exam, page = page_parts(r['page_id'])
        if not (RENDERS/f"{r['page_id']}.png").is_file(): groups[exam].add(page)
    for exam, pages in sorted(groups.items()):
        if not (PDFS/f'{exam}.pdf').is_file():
            print(f'MISSING PDF: {exam}.pdf; pages {sorted(pages)}'); continue
        subprocess.run([sys.executable,str(ROOT/'utils/extract_pdf.py'),'--pdf',f'{exam}.pdf',
                        '--pages',*map(str, sorted(pages))],check=True,cwd=ROOT)
    print('Missing render extraction finished. Existing renders preserved.')


def labels(r, w, h):
    path = DATA/r['split']/'labels'/(Path(r['image']).stem+'.txt')
    out = []
    for idx,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines()):
        if not line.strip(): continue
        fields = line.split()
        if len(fields)!=5: raise ValueError(f'Not a detection box: {path}:{idx+1}')
        cid = int(fields[0]); cx,cy,bw,bh = map(float, fields[1:])
        if cid not in range(9) or not all(math.isfinite(v) for v in (cx,cy,bw,bh)) or bw<=0 or bh<=0:
            raise ValueError(f'Invalid label: {path}:{idx+1}')
        x0,y0,x1,y1 = max(0,math.floor((cx-bw/2)*w)),max(0,math.floor((cy-bh/2)*h)),min(w,math.ceil((cx+bw/2)*w)),min(h,math.ceil((cy+bh/2)*h))
        if x1<=x0 or y1<=y0: raise ValueError(f'Empty label: {path}:{idx+1}')
        out.append({'object_id':idx,'class':CLASSES[cid],'original_class_id':cid,'bbox_xyxy':[x0,y0,x1,y1]})
    return out


def frac(a,b):
    x,y,X,Y=a; u,v,U,V=b
    return max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))/((X-x)*(Y-y))


def draw(img, objects, parents=False):
    canvas=img.copy()
    for o in sorted(objects,key=lambda a:a['class']!='question_region'):
        x,y,X,Y=o['bbox_xyxy']; name=o['class']
        color=(190,20,220) if name=='question_region' else COLORS[ELEMENTS.index(name)]
        cv2.rectangle(canvas,(x,y),(X-1,Y-1),color,2)
        text=f"{o['object_id']}:{name}"
        if parents and name!='question_region': text+=f" -> {o.get('parent_id') if o.get('parent_id') is not None else '-'}"
        cv2.putText(canvas,text,(x,max(15,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
    return canvas


def preview():
    n=0
    for r in rows():
        if not r['page_id'] or verified(r): continue
        p=RENDERS/f"{r['page_id']}.png"
        if not p.exists(): print('Missing render:',p.name); continue
        src=read_img(DATA/r['split']/'images'/r['image']); dst=read_img(p)
        sh,sw=src.shape[:2]; h,w=dst.shape[:2]
        a=draw(src,labels(r,sw,sh)); b=draw(dst,labels(r,w,h))
        def scale(x): return cv2.resize(x,(round(x.shape[1]*1500/x.shape[0]),1500),interpolation=cv2.INTER_AREA)
        a,b=scale(a),scale(b)
        both=np.concatenate([a,np.full((1500,20,3),240,np.uint8),b],axis=1)
        save_img(OUT/'alignment'/r['split']/(Path(r['image']).stem+'.png'),both); n+=1
    print(f'Alignment previews: {n} (unverified mapped pages only)')


def get_overrides():
    if not OVERRIDES.exists(): return {}
    d={}
    for r in read_csv(OVERRIDES):
        k=(r['split'],r['page_id'],int(r['object_id']))
        if k in d: raise ValueError(f'Duplicate override: {k}')
        if not r['notes'].strip(): raise ValueError(f'Override needs notes: {k}')
        d[k]=r['parent_id'].strip()
    return d


def hierarchy(r, objects, overrides, issues, excluded, used):
    qs=[o.copy() for o in objects if o['class']=='question_region']
    qids={q['object_id'] for q in qs}
    def issue(o,reason,details=''):
        issues.append(dict(split=r['split'],page_id=r['page_id'],object_id=o.get('object_id',''),
                           **{'class':o.get('class','')},issue=reason,details=details))
    if not qs: issue({},'no_question_regions')
    for q in qs:
        q['instance_id']=q['object_id']; q['children_ids']=[]
    for i,q in enumerate(qs):
        for other in qs[i+1:]:
            if frac(q['bbox_xyxy'],other['bbox_xyxy'])>.10 or frac(other['bbox_xyxy'],q['bbox_xyxy'])>.10:
                issue(q,'question_overlap',f"other={other['object_id']}")
    elems=[]
    for src in objects:
        if src['class']=='question_region': continue
        o=src.copy(); name=o['class']; idx=o['object_id']
        scores=sorted([(frac(o['bbox_xyxy'],q['bbox_xyxy']),q['object_id']) for q in qs],reverse=True)
        candidates=[(f,k) for f,k in scores if f>=THRESHOLD]
        key=(r['split'],r['page_id'],idx)
        if name=='instruction' and candidates:
            f,k=candidates[0]
            excluded.append(dict(split=r['split'],page_id=r['page_id'],object_id=idx,parent_id=k,
                                 overlap_fraction=f,reason='instruction_inside_question'))
            continue
        parent=None; state='assigned'
        if key in overrides:
            used.add(key); val=overrides[key]
            if val=='external': state='external'
            else:
                parent=int(val)
                if parent not in qids: raise ValueError(f'Unknown override parent: {key}: {val}')
                if name=='instruction': raise ValueError(f'Instruction cannot have parent: {key}')
        elif name=='instruction':
            state='external'
            if scores and scores[0][0]>.10:
                state='review'; issue(o,'instruction_partial_overlap',str(scores[:3]))
        elif len(candidates)==1: parent=candidates[0][1]
        else:
            state='review'
            issue(o,'ambiguous_parent' if len(candidates)>1 else 'no_parent',str(scores[:3]))
        o.update(parent_id=parent,parent_status=state,element_class_id=ELEMENTS.index(name))
        elems.append(o)
    for q in qs:
        children=[e for e in elems if e['parent_id']==q['instance_id']]
        q['children_ids']=[e['object_id'] for e in children]
        numbers=sum(e['class']=='question_number' for e in children)
        if numbers!=1: issue(q,'question_number_count',str(numbers))
    return qs,elems


def rasterize_targets(record):
    """BBox-derived weak REGION masks, at original page resolution.
    Returns (8 independent element channels, N question instance channels).
    Do not treat as pixel-accurate contours. For training use lazy resizing
    / letterbox of image and boxes together, then rasterize at target size.
    """
    h,w=record['height'],record['width']
    e=np.zeros((len(ELEMENTS),h,w),np.uint8)
    q=np.zeros((len(record['questions']),h,w),np.uint8)
    for o in record['elements']:
        x,y,X,Y=o['bbox_xyxy']; e[o['element_class_id'],y:Y,x:X]=1
    for i,o in enumerate(record['questions']):
        x,y,X,Y=o['bbox_xyxy']; q[i,y:Y,x:X]=1
    return e,q


def audit(rr):
    exams=defaultdict(set); pages=set()
    for r in rr:
        if not r['page_id']: continue
        exam,_=page_parts(r['page_id']); exams[exam].add(r['split'])
        if not verified(r): continue
        if r['page_id'] in pages: raise ValueError(f'Duplicate verified page: {r["page_id"]}')
        pages.add(r['page_id'])
    leaks={e:sorted(s) for e,s in exams.items() if len(s)>1}
    if leaks: raise ValueError(f'Exam overlap between splits: {leaks}. Do not train; review split plan.')
    return exams


def build():
    class_names(); rr=rows(); exams=audit(rr)
    selected=[r for r in rr if verified(r)]
    # Allow empty and partially reviewed inputs to produce a diagnostic report.
    records = []
    pending=[r for r in rr if not verified(r)]
    overrides=get_overrides(); used=set(); issues=[]; excluded=[]; summary=Counter(); manifest=[]
    # Rebuild only generated artifacts. Source data and previous stages are untouched.
    REPORT.mkdir(parents=True,exist_ok=True)
    for r in selected:
        path=RENDERS/f"{r['page_id']}.png"; img=read_img(path); h,w=img.shape[:2]
        objects=labels(r,w,h); qs,elems=hierarchy(r,objects,overrides,issues,excluded,used)
        split,page=r['split'],r['page_id']; exam,_=page_parts(page)
        record={'page_id':page,'exam_id':exam,'split':split,'source_image':r['image'],
                'width':w,'height':h,'image':f'images/{split}/{page}.png',
                'mask_type':'bbox_region_weak','element_classes':ELEMENTS,'questions':qs,'elements':elems}
        j = DEST / 'annotations' / split / f'{page}.json'
        records.append((path, j, record))
        save_img(OUT/'parents'/split/f'{page}.png',draw(img,qs+elems,parents=True))
        manifest.append(dict(split=split,exam_id=exam,page_id=page,image=record['image'],annotation=j.relative_to(DEST).as_posix(),questions=len(qs),elements=len(elems)))
        for o in qs+elems: summary[(split,o['class'])]+=1
    for k in sorted(set(overrides)-used):
        issues.append(dict(split=k[0],page_id=k[1],object_id=k[2],**{'class':''},issue='unused_override',details='Check ID or page verification'))
    write_csv(REPORT/'class_counts.csv',['split','class','count'],[dict(split=s,**{'class':c},count=summary[s,c]) for s in ('train','valid','test') for c in CLASSES])
    write_csv(REPORT/'review_issues.csv',ISSUE_FIELDS,issues)
    write_csv(REPORT/'excluded_labels.csv',['split','page_id','object_id','parent_id','overlap_fraction','reason'],excluded)
    write_csv(REPORT/'pending_pages.csv',PAIR_FIELDS,pending)
    status={'pages':dict(Counter(r['split'] for r in selected)),'exams':{k:sorted(v) for k,v in exams.items()},
            'questions':sum(m['questions'] for m in manifest),'elements':sum(m['elements'] for m in manifest),
            'excluded_instructions':len(excluded),'review_issues':len(issues),'pending_pages':len(pending),
            'ready_for_training':not issues and not pending and {'train','valid'}<=set(r['split'] for r in selected)}
    summary_file = REPORT / 'build_summary.json'
    if not status['ready_for_training']:
        summary_file.write_text(json.dumps(status, indent=2), encoding='utf-8')
        raise RuntimeError(
            f"STEP 6 dataset not ready: {len(pending)} pending pages, "
            f"{len(issues)} review issues, splits={list(status['pages'])}. "
            f"Both train and valid are required. See {REPORT / 'review_issues.csv'} "
            f"and {REPORT / 'pending_pages.csv'}. Existing training data left unchanged."
        )

    # Publish only reviewed records. Keep the manifest as the last dataset write.
    for source, annotation, record in records:
        image = DEST / record['image']
        image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, image)
        annotation.parent.mkdir(parents=True, exist_ok=True)
        annotation.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    (DEST/'classes.json').write_text(json.dumps({'original':CLASSES,'element':ELEMENTS,'question':['question_region']},indent=2),encoding='utf-8')
    write_csv(DEST/'manifest.csv',['split','exam_id','page_id','image','annotation','questions','elements'],manifest)
    summary_file.write_text(json.dumps(status, indent=2), encoding='utf-8')
    print(json.dumps(status,indent=2)); print('Use manifest.csv as the authoritative page list; ignore stale files from earlier builds.')


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['init','extract','preview','build']); args=ap.parse_args()
    {'init':init,'extract':extract,'preview':preview,'build':build}[args.mode]()
