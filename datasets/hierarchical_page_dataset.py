"""Read STEP 6 manifest and JSON; resize image and all boxes together."""
import csv
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

ELEMENT_CLASSES = ['equation','geometry','graph','instruction','question_choice',
                   'question_number','table','text']


class HierarchicalPageDataset(Dataset):
    def __init__(self, root, split='train', size=(1024,736)):
        self.root = Path(root)
        self.size = tuple(size)  # H, W
        if any(v <= 0 or v % 32 for v in self.size):
            raise ValueError('H and W must be positive multiples of 32.')
        with (self.root/'manifest.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        if len({r['page_id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate pages in manifest.')
        exams = {}
        for r in rows:
            exams.setdefault(r['exam_id'], set()).add(r['split'])
        if any(len(v)>1 for v in exams.values()):
            raise ValueError('Exam overlap between splits.')
        classes = json.loads((self.root/'classes.json').read_text(encoding='utf-8-sig'))
        if classes['element'] != ELEMENT_CLASSES:
            raise ValueError('Unexpected element class mapping.')
        self.rows = [r for r in rows if r['split']==split]
        if not self.rows:
            raise ValueError(f'No pages for split={split}')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        a = json.loads((self.root/r['annotation']).read_text(encoding='utf-8-sig'))
        if any(a[k] != r[k] for k in ('split','page_id','exam_id','image')):
            raise ValueError(f'Manifest/annotation mismatch: {r}')
        if a['element_classes'] != ELEMENT_CLASSES or a['mask_type'] != 'bbox_region_weak':
            raise ValueError('Unexpected annotation type/classes.')
        with Image.open(self.root/r['image']) as im:
            im = im.convert('RGB')
        w,h = im.size
        if (w,h) != (a['width'],a['height']):
            raise ValueError('Image/annotation dimensions differ.')
        H,W = self.size
        scale = min(W/w,H/h)
        nw,nh = max(1,round(w*scale)),max(1,round(h*scale))
        left,top = (W-nw)//2,(H-nh)//2
        sx,sy = nw/w,nh/h
        canvas = Image.new('RGB',(W,H),(255,255,255))
        canvas.paste(im.resize((nw,nh),Image.Resampling.BILINEAR),(left,top))
        image = torch.from_numpy(np.array(canvas).copy()).permute(2,0,1).float()/255
        def boxes(objects):
            values=[]
            for o in objects:
                x,y,X,Y = o['bbox_xyxy']
                if not all(math.isfinite(v) for v in (x,y,X,Y)) or not (0<=x<X<=w and 0<=y<Y<=h):
                    raise ValueError(f'Invalid box: {r["page_id"]} {o}')
                values.append([x*sx+left,y*sy+top,X*sx+left,Y*sy+top])
            return torch.tensor(values,dtype=torch.float32).reshape(-1,4)
        qs,es = a['questions'],a['elements']
        if len(qs)!=int(r['questions']) or len(es)!=int(r['elements']):
            raise ValueError('Manifest counts differ from JSON.')
        qids=[q['instance_id'] for q in qs]
        if len(set(qids)) != len(qids) or len({e['object_id'] for e in es})!=len(es):
            raise ValueError('Duplicate instance/object IDs.')
        qmap={qid:i for i,qid in enumerate(qids)}
        parents=[]
        for e in es:
            p=e['parent_id']
            if p is None:
                if e['parent_status']!='external':
                    raise ValueError(f'Unresolved parent: {r["page_id"]} {e}')
                parents.append(-1)
            else:
                if e['parent_status']!='assigned' or e['class']=='instruction':
                    raise ValueError('Unexpected parent assignment.')
                parents.append(qmap[p])
            if ELEMENT_CLASSES[e['element_class_id']] != e['class']:
                raise ValueError('Element class ID mismatch.')
        for q in qs:
            expected={e['object_id'] for e in es if e['parent_id']==q['instance_id']}
            if set(q['children_ids']) != expected:
                raise ValueError('Inconsistent children_ids.')
        target = dict(page_id=r['page_id'],exam_id=r['exam_id'],split=r['split'],
                      element_boxes=boxes(es), question_boxes=boxes(qs),
                      element_labels=torch.tensor([e['element_class_id'] for e in es],dtype=torch.long),
                      element_parent_indices=torch.tensor(parents,dtype=torch.long),
                      element_object_ids=torch.tensor([e['object_id'] for e in es],dtype=torch.long),
                      question_instance_ids=torch.tensor(qids,dtype=torch.long),
                      original_size=(h,w),input_size=(H,W),scale_xy=(sx,sy),pad_xy=(left,top))
        return image,target


def collate_pages(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def rasterize_region_targets(target):
    """Temporary dense weak masks at model input size, not glyph contours."""
    H,W=target['input_size']
    e=torch.zeros((len(ELEMENT_CLASSES),H,W),dtype=torch.float32)
    q=torch.zeros((len(target['question_boxes']),H,W),dtype=torch.float32)
    def fill(dst, boxes, ids):
        for box,i in zip(boxes.tolist(),ids):
            x,y,X,Y=box
            dst[int(i),max(0,math.floor(y)):min(H,math.ceil(Y)),
                max(0,math.floor(x)):min(W,math.ceil(X))]=1
    fill(e,target['element_boxes'],target['element_labels'].tolist())
    fill(q,target['question_boxes'],range(len(q)))
    return e,q
