"""STEP 11-B-2. Compare saved crops and test fixed margins without retraining."""
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont
import csv, json, copy
from evaluate_question_extraction import read, measure, match, box, overlap, SKIP

ROOT=Path(__file__).resolve().parents[1]
RUNS={'dual':'step9_training/dual_head_v1','w05':'step10_training/hierarchy_w05_01','w20':'step10_training/hierarchy_w20_01'}

def expand(b,delta,w,h):
    x,y,X,Y=b
    return [max(0,x-delta),max(0,y-delta),min(w,X+delta),min(h,Y+delta)]

def run(root):
    data=root/'data/hierarchical'
    with (data/'manifest.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='valid']
    predictions={}
    for name,folder in RUNS.items():
        d=read(root/'results'/folder/'predictions.json')
        assert d['coordinate_space']=='original_page_xyxy_pixels'
        predictions[name]={p['page_id']:p for p in d['pages']}
        assert set(predictions[name])=={r['page_id'] for r in rows}
    out=root/'results'/'step11_inspection'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    report={n:{str(m):dict(gt=0,pred=0,matched=0,complete=0,missing=0,foreign=0) for m in [0,2,4,8]} for n in RUNS}
    records=[]
    for row in rows:
        pid=row['page_id']
        a=read(data/row['annotation'])
        w,h=a['width'],a['height']
        qs=a['questions']
        views={q['instance_id']:[] for q in qs}
        for name,pages in predictions.items():
            for margin,stats in report[name].items():
                page=copy.deepcopy(pages[pid])
                # Padding in input-equivalent pixels, clipped to original page.
                delta=int(margin)/min(736/w,1024/h)
                for d in page['detections']:
                    if d['class_name']=='question_region':
                        d['bbox_xyxy']=expand(box(d),delta,w,h)
                c,info=measure(a,page,0.25,0.5,0.90)
                for key,k in zip(stats,['gt_questions','pred_questions','matched_questions','complete_crops','missing_content','foreign_content']):
                    stats[key]+=c[k]
                if margin!='0': continue
                pred=sorted([d for d in page['detections'] if d['class_name']=='question_region' and d['confidence']>=.25],key=lambda d:-d['confidence'])
                rev={g:p for p,g in match(pred,qs,.5).items()}
                for j,(q,detail) in enumerate(zip(qs,info)):
                    idx=q['instance_id']
                    b=box(pred[rev[j]]) if j in rev else None
                    own=[e for e in a['elements'] if e['parent_id']==idx and e['class'] not in SKIP]
                    errors=[]
                    if b is not None:
                        for e in own:
                            frac=overlap(box(e),b,ioa=True)
                            if frac<.90:
                                x,y,X,Y=box(e)
                                errors.append(dict(id=e['object_id'],category=e['class'],ioa=round(frac,5),
                                    gt_ioa=round(overlap(box(e),box(q),ioa=True),5),
                                    outside_original_px=[round(max(0,v),2) for v in (b[0]-x,b[1]-y,X-b[2],Y-b[3])]))
                    records.append(dict(model=name,**detail,errors=errors))
                    views[idx].append((name,b,detail,errors))
        with Image.open(data/row['image']) as im:
            assert im.size==(w,h)
            for q in qs:
                idx=q['instance_id']
                vs=views[idx]
                if all(v[2]['status']=='complete' for v in vs): continue
                bs=[box(q)]+[v[1] for v in vs if v[1] is not None]+[box(e) for e in a['elements'] if e['parent_id']==idx and e['class'] not in SKIP]
                x,y,X,Y=map(int,expand([min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)],45,w,h))
                base=im.crop((x,y,X,Y)).convert('RGB')
                bw,bh=base.size
                pw=max(430,bw)
                canvas=Image.new('RGB',(len(vs)*pw,bh+75),'white')
                draw=ImageDraw.Draw(canvas)
                font=ImageFont.load_default()
                try: font=ImageFont.truetype('arial.ttf',18)
                except OSError: pass
                for i,(name,b,detail,errs) in enumerate(vs):
                    left=i*pw
                    canvas.paste(base,(left,75))
                    draw.text((left+6,3),name+' / '+detail['status'],fill='black',font=font)
                    draw.text((left+6,26),'Blue: GT    Green: prediction    Red: IoA < 0.90',fill='black',font=font)
                    draw.text((left+6,49),'  '.join(str(t['id'])+' '+str(round(t['ioa'],2)) for t in errs[:4]),fill='#b21d23',font=font)
                    def rect(bb,color,width):
                        u,v,U,V=bb
                        draw.rectangle((left+u-x,75+v-y,left+U-x,75+V-y),outline=color,width=width)
                    rect(box(q),'#155eef',5)
                    if b is not None: rect(b,'#009955',3)
                    for e in a['elements']:
                        if e['object_id'] in detail['insufficient_coverage']: rect(box(e),'#e52125',2)
                canvas.save(out/f'{pid}_id{idx}.png')
    for name,table in report.items():
        for m,s in table.items():
            s['complete_rate']=round(s['complete']/max(1,s['gt']),6)
            s['complete_precision']=round(s['complete']/max(1,s['pred']),6)
            print(name,m,s)
    for file,obj in [('padding_summary.json',report),('error_details.json',records)]:
        (out/file).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved:',out)
if __name__=='__main__':
    run(ROOT)
