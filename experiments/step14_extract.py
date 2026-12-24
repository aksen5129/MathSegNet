"""MathSegNet STEP 14. Run from project root. No labels or training required."""
import argparse, hashlib, json, math
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageDraw
try:
    import pymupdf as fitz
except ImportError:
    import fitz
from step13_test import padded, overlap, box, read

ROOT=Path(__file__).resolve().parents[1]
SHA='5a9d6795e9d466c2eef59dd8b257e10ed46e96d3d8c5ea8499aac2657ce5fb46'

def replay(pdf):
    if pdf.stem!='2025_11': raise ValueError('Replay requires 2025_11.pdf')
    candidates=sorted((ROOT/'results/step13_test').glob('*/test_report.json'),reverse=True)
    for f in candidates:
        report=read(f)
        path=f.with_name('C_predictions.json')
        if report['exam']=='2025_11' and report['checkpoints']['C']['sha256']==SHA and path.is_file():
            data=read(path)
            if data['coordinate_space']!='original_page_xyxy_pixels' or data['confidence_threshold']>.25:raise ValueError(path)
            pages=data['pages']
            if len(pages)!=20 or {p['page_id'] for p in pages}!={f'2025_11_p{i:03}' for i in range(1,21)}:raise ValueError(path)
            return {p['page_id']:p for p in pages},str(path)
    raise FileNotFoundError('STEP 13 C_predictions.json unavailable. Retry without --replay.')

def detector(device):
    import train_dual_head as t
    torch=t.torch
    path=ROOT/'results/step9_training/dual_head_v1/weights/best.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError('Expected STEP 13 model C')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=t.make_model('dual',str(ROOT/'yolo11m.pt'))
    model.load_state_dict(ck['model_state'],strict=True)
    model.to(device).eval()
    @torch.no_grad()
    def predict(im):
        w,h=im.size
        scale=min(736/w,1024/h)
        nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
        x,y=(736-nw)//2,(1024-nh)//2
        canvas=Image.new('RGB',(736,1024),'white')
        canvas.paste(im.resize((nw,nh),Image.Resampling.BILINEAR),(x,y))
        images=torch.from_numpy(t.np.array(canvas).copy()).permute(2,0,1).float().unsqueeze(0).to(device)/255
        q,e,_=model(images)
        merged=t.global_predictions((q,e),'dual')
        det=t.non_max_suppression(merged,conf_thres=.001,iou_thres=.7,classes=t.ACTIVE,
            agnostic=False,multi_label=True,max_det=300,nc=len(t.NAMES),max_time_img=5)[0].detach().cpu().float()
        target=dict(scale_xy=(nw/w,nh/h),pad_xy=(x,y),original_size=(h,w))
        boxes=t.original_boxes(det[:,:4],target)
        return [dict(class_name=t.NAMES[int(c)],confidence=float(s),bbox_xyxy=b) for b,s,c in zip(boxes.tolist(),det[:,4],det[:,5])]
    return predict,str(path)

def export_page(im,page,out):
    w,h=im.size
    if page['original_size_hw']!=[h,w]:raise ValueError('PDF size mismatch: '+page['page_id'])
    active=sorted([d for d in padded(page,8)['detections'] if d['confidence']>=.25 and d['class_name']!='instruction'],key=lambda d:-d['confidence'])
    qs=[dict(d,elements=[],review=[]) for d in active if d['class_name']=='question_region']
    unassigned=[]
    for e in active:
        if e['class_name']=='question_region':continue
        vals=[overlap(box(e),box(q),ioa=True) for q in qs]
        v=max(vals,default=0.)
        if v>=.5:qs[vals.index(v)]['elements'].append(dict(e,ioa=v))
        else:unassigned.append(e)
    # Two-column order. IDs denote candidates, not OCR results.
    qs.sort(key=lambda q:((box(q)[0]+box(q)[2])>=w,box(q)[1],box(q)[0]))
    preview=im.copy();draw=ImageDraw.Draw(preview)
    for i,q in enumerate(qs,1):
        a,b,c,d=box(q)
        rect=[max(0,math.floor(a)),max(0,math.floor(b)),min(w,math.ceil(c)),min(h,math.ceil(d))]
        if rect[2]<=rect[0] or rect[3]<=rect[1]:raise ValueError('Empty crop')
        key=f"{page['page_id']}_c{i:02}"
        rel='crops/'+key+'.png'
        q.update(candidate_id=key,crop=rel,crop_xyxy=rect)
        if sum(e['class_name']=='question_number' for e in q['elements'])!=1:q['review'].append('number_count')
        if any(other is not q and max(overlap(box(q),box(other),ioa=True),overlap(box(other),box(q),ioa=True))>=.5 for other in qs):
            q['review'].append('overlap')
        im.crop(rect).save(out/rel)
        color='red' if q['review'] else 'green'
        draw.rectangle(rect,outline=color,width=4)
        draw.text((rect[0],max(0,rect[1]-15)),f"c{i:02} {q['confidence']:.2f}",fill=color)
    preview.thumbnail((1050,1485))
    preview.save(out/'previews'/(page['page_id']+'.jpg'),quality=90)
    return dict(page_id=page['page_id'],original_size_hw=[h,w],questions=qs,unassigned=unassigned)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--pdf',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--replay',action='store_true',help='Reuse STEP13 model C predictions for the original 2025_11.pdf')
    args=p.parse_args()
    pdf=args.pdf.resolve()
    with fitz.open(str(pdf)) as doc:
        if not len(doc) or doc.needs_pass:raise ValueError('Empty or protected PDF')
        if args.replay:
            if len(doc)!=20 or hashlib.sha256(pdf.read_bytes()).hexdigest()!='ad13d3f1858b880e79384e65fffd6bcb762e52b3bacd3be0a1e0c879675abe86':raise ValueError('Replay needs the original STEP12 PDF. Otherwise omit --replay.')
            cached,source=replay(pdf)
        else:predict,source=detector(args.device)
        out=ROOT/'results/step14_pdf'/(pdf.stem+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        (out/'crops').mkdir(parents=True);(out/'previews').mkdir()
        records=[]
        for n,pg in enumerate(doc,1):
            pid=f'{pdf.stem}_p{n:03}'
            pix=pg.get_pixmap(matrix=fitz.Matrix(2,2),colorspace=fitz.csRGB,alpha=False)
            im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
            page=cached[pid] if args.replay else dict(page_id=pid,original_size_hw=[im.height,im.width],detections=predict(im))
            records.append(export_page(im,page,out))
            print(pid,len(records[-1]['questions']),flush=True)
    qs=[q for r in records for q in r['questions']]
    summary=dict(pdf=pdf.name,mode='replay' if args.replay else 'inference',source=source,model='C',sha256=SHA,
        conf=.25,padding_input_px=8,coordinate_space='rendered_page_xyxy_pixels_2x',pages=len(records),candidates=len(qs),
        review_candidates=[q['candidate_id'] for q in qs if q['review']],empty_pages=[r['page_id'] for r in records if not r['questions']])
    for name,obj in [('summary',summary),('questions',dict(summary=summary,pages=records))]:
        (out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2));print('STEP14 DONE',out)
if __name__=='__main__':main()
