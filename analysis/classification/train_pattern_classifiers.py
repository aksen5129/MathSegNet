"""MathSegNet STEP 5: paired GT-crop feature comparison (nine experiments).
Place in analysis/classification/ and run from MathSegNet root.
Existing STEP 3 and 4 outputs are read-only. No external models or downloads.
"""
from pathlib import Path
import argparse
import json
import random
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DENSITY = ROOT / 'results/density_pdf/density_metrics.csv'
MANIFEST = ROOT / 'results/projection/bins_128/projection_manifest.csv'
CROPS = ROOT / 'data/processed/density_crops'
CLASSES = ('text', 'equation', 'question_number', 'question_choice')
EXAMS = ('2024_11.pdf', '2026_03.pdf')
EXPECTED = dict(zip(CLASSES, (324, 177, 92, 66)))
PDF_FEATURES = ['pdf_object_density', 'pdf_object_occupancy'] + [
    f'pdf_{kind}_{metric}' for kind in ('text', 'vector', 'image')
    for metric in ('density', 'occupancy')]
EXPERIMENTS = {
    'A1': 'Pixel Density', 'A2': 'PDF Object Density + Occupancy',
    'A3': 'Pixel + PDF Density/Occupancy', 'B1': 'Pixel Projection',
    'B2': 'PDF Object Projection', 'B3': 'Pixel + Object Projection',
    'C1': 'Raster Image', 'C2': 'PDF Object Map', 'C3': 'Raster + Object Map',
}
COMPARISONS = [('A3','A1'), ('B3','B1'), ('C3','C1'), ('B1','A1'),
               ('B2','A2'), ('C1','B1'), ('C2','B2')]


def load_data():
    d = pd.read_csv(DENSITY, encoding='utf-8-sig', dtype={'sample_id': str})
    p = pd.read_csv(MANIFEST, encoding='utf-8-sig', dtype={'sample_id': str})
    for name, table in [('STEP 3', d), ('STEP 4', p)]:
        if table.empty or table.sample_id.duplicated().any():
            raise ValueError(f'{name}: empty or duplicate sample IDs')
    if set(d.sample_id) != set(p.sample_id):
        raise ValueError('STEP 3/4 sample IDs differ: rerun STEP 4 after STEP 3.')
    fields = ['sample_id','class','page_id','source_pdf','width','height']
    df = d.merge(p[fields + ['feature_file']], on=fields, how='inner', validate='one_to_one')
    if len(df) != len(d):
        raise ValueError('STEP 3/4 metadata differ.')
    df = df[df['class'].isin(CLASSES)].sort_values('sample_id').reset_index(drop=True)
    if set(df.source_pdf) != set(EXAMS):
        raise ValueError(f'Expected {EXAMS}; found {df.source_pdf.unique()}')
    if df.groupby('class').size().to_dict() != EXPECTED:
        print('WARNING: current class totals differ from the original STEP 3 totals.')
    support = pd.crosstab(df.source_pdf, df['class']).reindex(index=EXAMS, columns=CLASSES, fill_value=0)
    if (support == 0).any().any():
        raise ValueError('A class is absent in an exam; four-class LOEO not valid.')
    print('\nClass support by source exam:\n', support.to_string(), flush=True)
    print(f'Samples: {len(df)}; pages: {df.page_id.nunique()}', flush=True)
    return df, support


def letterbox(chw, height=128, width=256):
    # Same transform for all channels; zero is white/background after inversion.
    _, h, w = chw.shape
    scale = min(height / h, width / w)
    nh = max(1, min(height, round(h * scale)))
    nw = max(1, min(width, round(w * scale)))
    top, left = (height - nh)//2, (width - nw)//2
    result = np.zeros((len(chw), height, width), dtype=np.float32)
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    for i, channel in enumerate(chw):
        result[i, top:top+nh, left:left+nw] = cv2.resize(channel.astype(np.float32), (nw, nh), interpolation=method)
    return result


def load_features(df, selected):
    # Build only requested modality families, avoiding duplicate large tensors.
    cache = {}
    if any(e.startswith('A') for e in selected):
        a = df[['pixel_density']].to_numpy(np.float32)
        o = df[PDF_FEATURES].to_numpy(np.float32)
        if not np.isfinite(a).all() or not np.isfinite(o).all():
            raise ValueError('Non-finite density feature')
        cache['pixel_density'], cache['object_density'] = a, o
    if any(e.startswith('B') for e in selected):
        pix, obj = [], []
        for row in df.itertuples(index=False):
            with np.load(ROOT / row.feature_file, allow_pickle=False) as z:
                p, o = z['pixel_projection'], z['object_projection']
                if p.shape != (2,128) or o.shape != (3,2,128):
                    raise ValueError(f'Invalid projection shape: {row.sample_id}')
                if not np.isfinite(p).all() or not np.isfinite(o).all():
                    raise ValueError(f'Non-finite projection: {row.sample_id}')
                if not np.allclose(p.mean(axis=1), row.pixel_density, atol=1e-6):
                    raise ValueError(f'Stale projection: {row.sample_id}')
                target = np.array([row.pdf_text_occupancy, row.pdf_vector_occupancy, row.pdf_image_occupancy])[:,None]
                if not np.allclose(o.mean(axis=2), target, atol=1e-6):
                    raise ValueError(f'Stale object projection: {row.sample_id}')
                pix.append(p.astype(np.float32)); obj.append(o.reshape(6,128).astype(np.float32))
        cache['pixel_projection'], cache['object_projection'] = np.stack(pix), np.stack(obj)
    if any(e.startswith('C') for e in selected):
        ras, obj = [], []
        for row in df.itertuples(index=False):
            with np.load(CROPS / f'{row.sample_id}.npz', allow_pickle=False) as z:
                gray, maps = z['gray'], z['pdf_object_map']
                if gray.shape != (row.height,row.width) or maps.shape != (3,*gray.shape):
                    raise ValueError(f'Invalid crop shape: {row.sample_id}')
                if not np.isin(maps, [0,1]).all():
                    raise ValueError(f'Expected binary maps: {row.sample_id}')
                target = [row.pdf_text_occupancy, row.pdf_vector_occupancy, row.pdf_image_occupancy]
                if not np.allclose(maps.mean(axis=(1,2)), target, atol=1e-6):
                    raise ValueError(f'Stale object map: {row.sample_id}')
                arr = np.concatenate([(1-gray.astype(np.float32)/255)[None], maps.astype(np.float32)], axis=0)
                arr = letterbox(arr)
                ras.append(arr[:1].copy()); obj.append(arr[1:].copy())
        cache['raster'], cache['object_map'] = np.stack(ras), np.stack(obj)
    return cache


def get_x(cache, exp):
    first, second = {'A':('pixel_density','object_density'), 'B':('pixel_projection','object_projection'), 'C':('raster','object_map')}[exp[0]]
    if exp[1] == '1': return cache[first]
    if exp[1] == '2': return cache[second]
    return np.concatenate([cache[first],cache[second]], axis=1)


def make_model(exp, channels):
    if exp[0] == 'A':
        return nn.Sequential(nn.Linear(channels,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Dropout(.15),nn.Linear(32,len(CLASSES)))
    if exp[0] == 'B':
        return nn.Sequential(nn.Conv1d(channels,32,5,padding=2),nn.BatchNorm1d(32),nn.ReLU(),nn.MaxPool1d(2),
            nn.Conv1d(32,48,5,padding=2),nn.BatchNorm1d(48),nn.ReLU(),nn.MaxPool1d(2),
            nn.Conv1d(48,64,3,padding=1),nn.BatchNorm1d(64),nn.ReLU(),nn.AdaptiveAvgPool1d(16),
            nn.Flatten(),nn.Linear(64*16,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,len(CLASSES)))
    return nn.Sequential(nn.Conv2d(channels,16,3,padding=1,stride=2),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),
        nn.Conv2d(32,64,3,padding=1),nn.BatchNorm2d(64),nn.ReLU(),nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d((4,8)),nn.Flatten(),nn.Linear(64*4*8,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,len(CLASSES)))


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_one(x, y, df, exp, train_exam, test_exam, seed, args, device, out):
    set_seed(seed)
    tr = np.flatnonzero(df.source_pdf.to_numpy() == train_exam)
    te = np.flatnonzero(df.source_pdf.to_numpy() == test_exam)
    assert not set(df.iloc[tr].page_id) & set(df.iloc[te].page_id)
    xtr, xte = x[tr], x[te]
    mu = sigma = None
    if exp.startswith('A'):
        mu = xtr.mean(axis=0); sigma = xtr.std(axis=0)
        sigma = np.where(sigma < 1e-6, 1., sigma)
        xtr, xte = (xtr-mu)/sigma, (xte-mu)/sigma
    train = TensorDataset(torch.from_numpy(xtr), torch.from_numpy(y[tr]))
    test = TensorDataset(torch.from_numpy(xte), torch.from_numpy(y[te]))
    loader = DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed))
    test_loader = DataLoader(test,batch_size=args.batch_size,shuffle=False,num_workers=0)
    model = make_model(exp,x.shape[1]).to(device)
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    counts = np.bincount(y[tr], minlength=len(CLASSES))
    weights = len(tr)/(len(CLASSES)*counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32,device=device))
    history = []
    if device.type == 'cuda': torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train(); total_loss = 0.; seen = 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx),by)
            loss.backward(); optimizer.step()
            total_loss += float(loss.detach())*len(by); seen += len(by)
        history.append({'epoch':epoch,'train_loss':total_loss/seen})
    if device.type == 'cuda': torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    # Fixed final epoch; held-out exam is evaluated only after training.
    model.eval(); predictions = []
    with torch.inference_mode():
        for bx, _ in test_loader:
            predictions.extend(model(bx.to(device)).argmax(dim=1).cpu().tolist())
    truth, pred = y[te], np.asarray(predictions)
    labels = list(range(len(CLASSES)))
    precision, recall, f1, support = precision_recall_fscore_support(truth,pred,labels=labels,zero_division=0)
    cm = confusion_matrix(truth,pred,labels=labels)
    tag = f'{exp}_{Path(test_exam).stem}_seed{seed}'
    run = {'experiment':exp,'feature':EXPERIMENTS[exp],'train_exam':train_exam,'heldout_exam':test_exam,'seed':seed,
        'n_train':len(tr),'n_eval':len(te),'accuracy':accuracy_score(truth,pred),
        'macro_f1':f1_score(truth,pred,labels=labels,average='macro',zero_division=0),
        'balanced_accuracy':float(recall.mean()),'parameters':params,'train_seconds':elapsed}
    per_class = [{**{k:run[k] for k in ('experiment','train_exam','heldout_exam','seed')},'class':c,
                 'precision':precision[i],'recall':recall[i],'f1':f1[i],'support':support[i]} for i,c in enumerate(CLASSES)]
    pred_table = df.iloc[te][['sample_id','source_pdf','page_id','class']].copy()
    pred_table['predicted'] = [CLASSES[i] for i in pred]
    pred_table['experiment'],pred_table['seed'] = exp,seed
    pd.DataFrame(history).to_csv(out/'histories'/f'{tag}.csv',index=False)
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(out/'confusion'/f'{tag}.csv')
    if args.save_weights:
        torch.save({'state_dict':model.state_dict(),'experiment':exp,'classes':CLASSES,'channels':x.shape[1],
                    'density_mean':None if mu is None else mu.tolist(),'density_std':None if sigma is None else sigma.tolist(),
                    'train_exam':train_exam,'heldout_exam':test_exam,'seed':seed},out/'weights'/f'{tag}.pt')
    print(f'{tag}: accuracy={run["accuracy"]:.4f} macro_F1={run["macro_f1"]:.4f} ({elapsed:.1f}s)',flush=True)
    return run,per_class,pred_table


def write_reports(runs, classes, predictions, out):
    df = pd.DataFrame(runs)
    df.to_csv(out/'run_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(classes).to_csv(out/'per_class_metrics.csv',index=False,encoding='utf-8-sig')
    all_pred = pd.concat(predictions,ignore_index=True)
    all_pred.to_csv(out/'predictions.csv',index=False,encoding='utf-8-sig')
    metrics = ['accuracy','macro_f1','balanced_accuracy','train_seconds','parameters']
    # Equal weight to each exam; seed variation is descriptive, not independent evidence.
    fold = df.groupby(['experiment','heldout_exam'])[metrics].mean().reset_index()
    fold.to_csv(out/'by_exam.csv',index=False,encoding='utf-8-sig')
    summary = fold.groupby('experiment')[metrics].mean().add_suffix('_mean')
    summary['macro_f1_seed_fold_std'] = df.groupby('experiment').macro_f1.std(ddof=0)
    summary['runs'] = df.groupby('experiment').size()
    summary = summary.reset_index()
    summary.insert(1,'feature',summary.experiment.map(EXPERIMENTS))
    summary.to_csv(out/'experiment_summary.csv',index=False,encoding='utf-8-sig')
    deltas = []
    for a,b in COMPARISONS:
        left = df[df.experiment.eq(a)]; right = df[df.experiment.eq(b)]
        pair = left.merge(right,on=['heldout_exam','seed'],suffixes=('_a','_b'))
        for row in pair.itertuples(index=False):
            deltas.append({'comparison':f'{a}-{b}','heldout_exam':row.heldout_exam,'seed':row.seed,
                           'delta_macro_f1':row.macro_f1_a-row.macro_f1_b})
    pd.DataFrame(deltas,columns=['comparison','heldout_exam','seed','delta_macro_f1']).to_csv(out/'paired_deltas.csv',index=False,encoding='utf-8-sig')
    fig,ax = plt.subplots(figsize=(11,5))
    positions=np.arange(len(summary)); width=.34
    for j,exam in enumerate(EXAMS):
        vals=fold[fold.heldout_exam.eq(exam)].set_index('experiment').reindex(summary.experiment).macro_f1
        ax.bar(positions+(j-.5)*width, vals, width, label=f'Held out: {exam}')
    ax.set_xticks(positions,summary.experiment); ax.set_ylim(0,1); ax.set_ylabel('Macro F1 (seed mean)'); ax.legend(); ax.grid(axis='y',alpha=.2)
    fig.tight_layout(); fig.savefig(out/'compare_macro_f1.png',dpi=150); plt.close(fig)
    # Confusion matrix for each experiment: pooled repeated predictions, row-normalized.
    for exp, group in all_pred.groupby('experiment'):
        cm=confusion_matrix(group['class'],group.predicted,labels=list(CLASSES))
        norm=cm/np.maximum(1,cm.sum(axis=1,keepdims=True))
        fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues')
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j,i,f'{norm[i,j]:.2f}',ha='center',va='center',color='white' if norm[i,j]>.55 else 'black')
        ax.set_xticks(range(len(CLASSES)),CLASSES,rotation=30,ha='right'); ax.set_yticks(range(len(CLASSES)),CLASSES)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(f'{exp}: pooled folds/seeds (row normalized)'); fig.colorbar(im,ax=ax)
        fig.tight_layout(); fig.savefig(out/'confusion'/f'{exp}_pooled.png',dpi=140); plt.close(fig)
    print('\n',summary[['experiment','accuracy_mean','macro_f1_mean','balanced_accuracy_mean']].round(4).to_string(index=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Validate all selected feature files, no training')
    parser.add_argument('--experiments',nargs='+',choices=list(EXPERIMENTS),default=list(EXPERIMENTS))
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    parser.add_argument('--run-name',default='main')
    parser.add_argument('--save-weights',action='store_true')
    args=parser.parse_args()
    if args.epochs<1 or args.batch_size<2 or args.lr<=0 or len(set(args.seeds))!=len(args.seeds) or len(set(args.experiments))!=len(args.experiments):
        parser.error('Use positive epochs/lr, batch size >=2 and unique seeds/experiments.')
    if Path(args.run_name).name!=args.run_name or args.run_name in ('.','..',''):
        parser.error('run name must be a single folder name')
    df,support=load_data(); cache=load_features(df,args.experiments)
    for exp in args.experiments:
        x=get_x(cache,exp); print(f'{exp}: {x.shape}'); del x
    if args.check:
        print('CHECK OK: no training performed.'); return
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available.')
    if device.type=='cpu': torch.set_num_threads(min(4,torch.get_num_threads()))
    print('Device:',device,flush=True)
    out=ROOT/'results/classification'/args.run_name
    if out.exists():
        raise FileExistsError(f'{out} exists. Choose a new --run-name to preserve results.')
    for sub in ('histories','confusion','weights'):
        (out/sub).mkdir(parents=True,exist_ok=True)
    support.to_csv(out/'class_support.csv',encoding='utf-8-sig')
    df[['sample_id','source_pdf','page_id','class']].to_csv(out/'sample_manifest.csv',index=False,encoding='utf-8-sig')
    config={**vars(args),'device_actual':str(device),'torch':torch.__version__,'classes':CLASSES,
            'density_object_columns':PDF_FEATURES,'raster_shape':[128,256],'projection_bins':128,
            'selection':'fixed final epoch; no held-out tuning; inverse-frequency CE weights from train exam only'}
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    y=df['class'].map({c:i for i,c in enumerate(CLASSES)}).to_numpy(np.int64)
    runs,classes,predictions=[],[],[]
    for exp in args.experiments:
        x=get_x(cache,exp)
        for seed in args.seeds:
            for train_exam,test_exam in (EXAMS,EXAMS[::-1]):
                run,pc,pred=train_one(x,y,df,exp,train_exam,test_exam,seed,args,device,out)
                runs.append(run); classes.extend(pc); predictions.append(pred)
                # Preserve completed runs if a later run is interrupted.
                pd.DataFrame(runs).to_csv(out/'run_metrics_partial.csv',index=False)
        del x
    write_reports(runs,classes,predictions,out)
    print('Completed:',len(runs),'runs. Results:',out,flush=True)


if __name__=='__main__':
    main()
