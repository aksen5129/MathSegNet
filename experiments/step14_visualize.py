"""Run from MathSegNet. Existing results: --pdf FILE [--json FILE]. Batch: --unseen FOLDER."""
from pathlib import Path
import argparse, csv, json, math, subprocess, sys
from collections import Counter
from datetime import datetime
from PIL import Image,ImageDraw,ImageFont
try:
    import pymupdf as fitz
except ImportError:
    import fitz
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/step14_pdf'
SHA='5a9d6795e9d466c2eef59dd8b257e10ed46e96d3d8c5ea8499aac2657ce5fb46'
C={'question_number':'#DB305C','text':'#009569','equation':'#1469EA','question_choice':'#AC46CF','geometry':'#EA7700','graph':'#0089B0','table':'#875B35'}
N=dict(zip(C,['번호','본문','수식','선택지','도형','그래프','표']))
ink='#142B45';muted='#526780'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
from functools import lru_cache
@lru_cache(maxsize=24)
def font(n,b=False):
    for f,i in [('C:/Windows/Fonts/malgun'+('bd' if b else '')+'.ttf',0),('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',1)]:
        if Path(f).exists():return ImageFont.truetype(f,n,index=i)
    raise FileNotFoundError('Use Malgun Gothic or Noto Sans CJK KR')
def rect(e,w,h):
    a,b,c,d=e['bbox_xyxy']
    return max(0,math.floor(a)),max(0,math.floor(b)),min(w,math.ceil(c)),min(h,math.ceil(d))
def paste(canvas,im,x,y,w,h):
    s=min(w/im.width,h/im.height)
    a,b=round(im.width*s),round(im.height*s)
    canvas.paste(im.resize((a,b),Image.Resampling.LANCZOS),(x+(w-a)//2,y+(h-b)//2))
def panel(im,p,q,highlight,overlay,els,folder,kind):
    slide=Image.new('RGB',(1920,1080),'#F1F5FA');d=ImageDraw.Draw(slide)
    def label(x,y,s,n=24,color=ink,b=False):
        d.text((x,y),s,font=font(n,b),fill=color,anchor='lt')
    label(52,34,kind+'    /    '+q['candidate_id'],26,'#1469EA',True)
    label(52,83,'문항 영역과 내부 요소 검출',46,ink,True)
    label(1320,96,'Dual Head C    ·    conf 0.25    ·    pad 8 px',25,muted)
    for x,w,title in [(48,496,'01   페이지 내 문항 위치'),(564,788,'02   문항 내부 요소'),(1372,500,'03   유형별 예측 예시')]:
        d.rounded_rectangle((x,166,x+w,939),16,fill='white')
        label(x+22,192,title,27,ink,True)
    paste(slide,highlight,64,244,464,674)
    paste(slide,overlay,580,244,756,674)
    samples=[next((e for e in els if e[0]==k),None) for k in C]
    samples=[e for e in samples if e]
    if not samples:label(1400,265,'연결된 요소 없음',23,muted)
    for i,(k,score,crop) in enumerate(samples):
        H=670//len(samples);y=244+i*H
        label(1396,y+5,N[k]+'   %.2f'%score,21,C[k],True)
        paste(slide,crop,1396,y+33,448,H-42)
        d.line((1396,y+H-2,1845,y+H-2),fill='#E7EDF5',width=1)
    for i,k in enumerate(C):
        x=54+i*150;d.rectangle((x,979,x+22,1001),fill=C[k]);label(x+34,978,N[k],23)
    label(1130,979,'문항 신뢰도 %.2f    /    연결된 예측 %d개    /    %s'%(q['confidence'],len(els),'검토 필요' if q['review'] else '검토 표시 없음'),23,muted)
    label(52,1031,'테두리는 모델 예측입니다. 오른쪽은 유형별 최고 신뢰도 예시이며, 같은 위치에 여러 예측이 겹칠 수 있습니다.',20,muted)
    slide.save(folder/'slides'/(q['candidate_id']+'.png'))
def find(pdf):
    for j in sorted(RESULTS.glob('*/questions.json'),key=lambda p:p.stat().st_mtime,reverse=True):
        s=read(j)['summary']
        if s.get('pdf')==pdf.name and s.get('mode')=='inference' and s.get('sha256')==SHA and 'manual_exclusions' not in s:return j
    raise FileNotFoundError('No STEP14 inference for '+pdf.name)
def render(pdf,j,out,kind):
    a=read(j);s=a['summary']
    if (s['pdf'],s['mode'],s['sha256'],s['conf'],s['padding_input_px'])!=(pdf.name,'inference',SHA,.25,8) or 'manual_exclusions' in s:raise ValueError('Expected raw STEP14 model C inference')
    for sub in ['pages','slides','elements','overlays']:(out/sub).mkdir(parents=True,exist_ok=False)
    rows=[];review=[];cnt=Counter()
    with fitz.open(str(pdf)) as doc:
        if len(doc)!=len(a['pages']):raise ValueError('Page count mismatch')
        for n,p in enumerate(a['pages'],1):
            pid=p['page_id'];pix=doc[n-1].get_pixmap(matrix=fitz.Matrix(2,2),colorspace=fitz.csRGB,alpha=False)
            im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples);w,h=im.size
            if pid!=f'{pdf.stem}_p{n:03}' or [h,w]!=p['original_size_hw']:raise ValueError(pid)
            pg=im.copy();draw=ImageDraw.Draw(pg)
            if not p['questions']:review.append([pid,'','empty_page','','','','',''])
            for q in p['questions']:
                r=q['crop_xyxy'];name=q['candidate_id'];color='#CC3045' if q['review'] else '#2455AF'
                draw.rectangle(r,outline=color,width=5)
                draw.text((r[0],max(0,r[1]-31)),name.split('_')[-1],font=font(23,True),fill=color)
                highlight=im.copy();ImageDraw.Draw(highlight).rectangle(r,outline='#1469EA',width=9)
                marked=im.copy();md=ImageDraw.Draw(marked);els=[]
                for i,e in enumerate(sorted(q['elements'],key=lambda e:-e['confidence']),1):
                    k=e['class_name'];b=rect(e,w,h);crop=im.crop(b);score=e['confidence']
                    path=f'elements/{name}_{i:02}_{k}.png';crop.save(out/path)
                    rows.append([pid,name,k,score,e['ioa'],*b,path]);cnt[k]+=1
                    md.rectangle(b,outline=C[k],width=3);els.append((k,score,crop))
                overlay=marked.crop(r);overlay.save(out/'overlays'/(name+'.png'))
                panel(im,p,q,highlight,overlay,els,out,kind)
                review.append([pid,name,'|'.join(q['review']),len(els),'','','',''])
            pg.save(out/'pages'/(pid+'.png'))
    for file,header,items in [('elements.csv',['page','candidate','class','confidence','ioa','x1','y1','x2','y2','file'],rows),('review.csv',['page','candidate','flag','linked','실제 문항번호','완전/잘림/혼입/중복','누락 문항번호','비고'],review)]:
        with (out/file).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f);writer.writerow(header);writer.writerows(items)
    info=dict(source=str(j),pdf=str(pdf),pages=s['pages'],candidates=s['candidates'],linked=len(rows),classes=cnt,unassigned=sum(len(p['unassigned']) for p in a['pages']),review=s['review_candidates'],empty=s['empty_pages'])
    (out/'counts.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print('DONE',out,info['candidates'],len(rows))
def main():
    ap=argparse.ArgumentParser();g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--pdf',type=Path);g.add_argument('--unseen',type=Path);ap.add_argument('--json',type=Path);ap.add_argument('--device',default='cuda')
    args=ap.parse_args()
    files=[args.pdf] if args.pdf else sorted(p for p in args.unseen.iterdir() if p.suffix.lower()=='.pdf')
    if not files:raise ValueError('No PDFs')
    out=ROOT/'results/step14_visuals'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for pdf in files:
        if args.unseen:
            if pdf.stem in {'2023_06','2024_11','2026_03','2025_11'}:raise ValueError('Known exam: '+pdf.name)
            subprocess.run([sys.executable,str(Path(__file__).with_name('step14_extract.py')),'--pdf',str(pdf.resolve()),'--device',args.device],cwd=ROOT,check=True)
        j=find(pdf) if args.unseen or not args.json else args.json
        render(pdf,j,out/pdf.stem,'TEST' if pdf.stem=='2025_11' else 'UNSEEN PDF')
if __name__=='__main__':main()
