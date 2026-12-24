"""STEP 7 real-page forward/gradient diagnostic; no optimizer or weight saving."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'models/backbones'))
sys.path.insert(0,str(ROOT/'datasets'))
from shared_yolo import SharedYOLOBackbone
from hierarchical_page_dataset import HierarchicalPageDataset,collate_pages,rasterize_region_targets


def draw_preview(image, target, feats, path):
    rgb=(image.permute(1,2,0).detach().cpu().numpy()*255).round().astype(np.uint8)
    base=Image.fromarray(rgb)
    gt=base.copy(); draw=ImageDraw.Draw(gt)
    for b in target['question_boxes'].tolist(): draw.rectangle(b,outline='#e020b0',width=2)
    for b in target['element_boxes'].tolist(): draw.rectangle(b,outline='#2677d8',width=1)
    panels=[('Raster + GT (diagnostic only)',gt)]
    for name,f in feats.items():
        energy=f[0].detach().float().abs().mean(0).cpu().numpy()
        lo,hi=np.percentile(energy,[2,98]); norm=np.clip((energy-lo)/max(hi-lo,1e-8),0,1)
        heat=Image.fromarray(np.uint8(norm*255)).resize(base.size,Image.Resampling.BILINEAR)
        heat=np.array(heat,dtype=np.float32)/255
        color=np.stack([heat,np.sqrt(heat)*.55,1-heat],axis=-1)*255
        blend=np.uint8(.55*rgb+.45*color)
        panels.append((f'{name} | mean abs activation',Image.fromarray(blend)))
    pw=340; ph=round(base.height*pw/base.width)
    board=Image.new('RGB',(pw*4,ph+28),'white'); d=ImageDraw.Draw(board)
    for i,(title,panel) in enumerate(panels):
        board.paste(panel.resize((pw,ph),Image.Resampling.BILINEAR),(i*pw,28))
        d.text((i*pw+5,7),title,fill='black')
    board.save(path)


def check_shapes(feats, x):
    expected={'P3':8,'P4':16,'P5':32}
    if list(feats)!=list(expected): raise RuntimeError('Unexpected feature names')
    for k,s in expected.items():
        f=feats[k]
        if f.ndim!=4 or f.shape[0]!=x.shape[0] or tuple(f.shape[-2:])!=tuple(v//s for v in x.shape[-2:]):
            raise RuntimeError(f'Wrong shape for {k}: {f.shape}')
        if not torch.isfinite(f).all(): raise RuntimeError(f'Non-finite feature: {k}')


def diagnostic(model, images, targets, device, out):
    model.train()
    images=images.to(device)
    # This is the only shared forward in the joint gradient diagnostic.
    calls=[0]
    def count(*_): calls[0]+=1
    handle=model.register_forward_hook(count)
    try: feats=model(images)
    finally: handle.remove()
    check_shapes(feats,images)
    e_masks=[]; q_masks=[]
    for t in targets:
        e,q=rasterize_region_targets(t)
        e_masks.append(e)
        q_masks.append(q.amax(0,keepdim=True) if len(q) else torch.zeros((1,*t['input_size'])))
    e=torch.stack(e_masks).to(device); q=torch.stack(q_masks).to(device)
    # Diagnostic probes only, not STEP 8 segmentation heads.
    ep=nn.ModuleDict({k:nn.Conv2d(v.shape[1],8,1) for k,v in feats.items()}).to(device)
    qp=nn.ModuleDict({k:nn.Conv2d(v.shape[1],1,1) for k,v in feats.items()}).to(device)
    def loss(probes,mask):
        return torch.stack([F.binary_cross_entropy_with_logits(probes[k](v),
                  F.adaptive_max_pool2d(mask,v.shape[-2:])) for k,v in feats.items()]).mean()
    le,lq=loss(ep,e),loss(qp,q)
    shared=next(p for p in model.layers[0].parameters() if p.requires_grad and p.ndim==4)
    ge=torch.autograd.grad(le,shared,retain_graph=True)[0]
    gq=torch.autograd.grad(lq,shared,retain_graph=True)[0]
    model.zero_grad(set_to_none=True)
    (le+lq).backward()
    gj=shared.grad
    if calls[0]!=1 or any(not torch.isfinite(g).all() or g.norm().item()<=0 for g in (ge,gq,gj)):
        raise RuntimeError('Shared gradient test failed.')
    expected = ge.double() + gq.double()
    actual = gj.double()

    abs_error = (actual - expected).norm().item()
    rel_error = abs_error / max(
        expected.norm().item(),
        actual.norm().item(),
        1e-12
    )

    print(f'Gradient absolute error: {abs_error:.8e}')
    print(f'Gradient relative error: {rel_error:.8e}')

    if not np.isfinite(rel_error) or rel_error > 1e-3:
        raise RuntimeError(
            'Joint gradient differs from sum of task gradients.'
        )
    for p in list(model.parameters())+list(ep.parameters())+list(qp.parameters()):
        if p.grad is not None and not torch.isfinite(p.grad).all(): raise RuntimeError('Nonfinite gradient')
    draw_preview(images[0],targets[0],feats,out/'train_features.png')
    return {'shared_forward_calls':calls[0],'element_probe_loss':le.item(),'question_union_probe_loss':lq.item(),
            'element_grad_norm':ge.norm().item(),'question_grad_norm':gq.norm().item(),
            'joint_grad_norm':gj.norm().item(),'gradient_sum_matches':True,
            'feature_shapes':{k:list(v.shape) for k,v in feats.items()}}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights',default='yolo11n.pt')
    ap.add_argument('--height',type=int,default=1024); ap.add_argument('--width',type=int,default=736)
    ap.add_argument('--batch-size',type=int,default=1); ap.add_argument('--device',default='cuda')
    ap.add_argument('--run-name',default='step7'); ap.add_argument('--audit-only',action='store_true')
    args=ap.parse_args(); torch.manual_seed(42)
    if args.batch_size<1: raise ValueError('batch size must be positive')
    size=(args.height,args.width); root=ROOT/'data/hierarchical'
    datasets={s:HierarchicalPageDataset(root,s,size) for s in ('train','valid')}
    audit={}
    for s,ds in datasets.items():
        q=e=0
        for i in range(len(ds)):
            _,t=ds[i]; q+=len(t['question_boxes']); e+=len(t['element_boxes'])
        audit[s]={'pages':len(ds),'questions':q,'elements':e,'exams':sorted({r['exam_id'] for r in ds.rows})}
    print(json.dumps(audit,indent=2),flush=True)
    if args.audit_only: print('DATASET AUDIT OK'); return
    if args.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    device=torch.device(args.device)
    import ultralytics
    out=ROOT/'outputs/backbone'/args.run_name; report=ROOT/'results/backbone'/args.run_name
    if out.exists() or report.exists(): raise FileExistsError('Run already exists; choose a new --run-name.')
    out.mkdir(parents=True); report.mkdir(parents=True)
    model=SharedYOLOBackbone(args.weights).to(device)
    # Choose a real training page with both task targets for the gradient test.
    train=datasets['train']; valid=datasets['valid']
    ids=[i for i,r in enumerate(train.rows) if int(r['questions']) and int(r['elements'])]
    if not ids: raise RuntimeError('No training page with both tasks.')
    images,targets=collate_pages([train[i] for i in ids[:args.batch_size]])
    diag=diagnostic(model,images,targets,device,out)
    print(json.dumps(diag,indent=2),flush=True)
    model.eval()
    with torch.no_grad():
        x,t=valid[0]; f=model(x.unsqueeze(0).to(device)); check_shapes(f,x.unsqueeze(0))
        draw_preview(x,t,f,out/'valid_features.png')
    summary={'status':'PASS','device':str(device),'torch':torch.__version__,'ultralytics':ultralytics.__version__,
             'weights':args.weights,'input_size':list(size),'audit':audit,
             'parameters':sum(p.numel() for p in model.parameters()),'train_pages':[t['page_id'] for t in targets],
             'valid_page':t['page_id'],'diagnostic':diag,'optimizer_steps':0}
    (report/'backbone_check.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('SHARED BACKBONE CHECK PASSED')


if __name__=='__main__': main()
