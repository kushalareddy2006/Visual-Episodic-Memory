import cv2, numpy as np
from . import store as S, engine as E
from .ranking import unit

def feature(im,kind):
    if kind=='hsv':return unit(cv2.calcHist([cv2.cvtColor(im,cv2.COLOR_BGR2HSV)],[0,1],None,[16,8],[0,180,0,256]).ravel())
    if kind=='clip':return E.image_features([im])[0]
    from transformers import AutoImageProcessor,AutoModel
    from PIL import Image
    import torch
    if 'dino' not in E.MODELS:
        r=S.read(S.BASE/'10_instance_matching/20261126T132409Z_fa5a8f4f/encoder_registry.json');p=E.verified(r);E.MODELS['dino']=(AutoModel.from_pretrained(str(p),local_files_only=True,use_safetensors=True).eval(),AutoImageProcessor.from_pretrained(str(p),local_files_only=True))
    m,p=E.MODELS['dino'];x=p(images=[Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))],return_tensors='pt')
    with torch.inference_mode():return unit(m(**x).last_hidden_state[0,0,:].float().numpy())
def gallery():
    old=S.db_rows('crop_index'); out=[]
    for r in old:out.append(dict(r,id='old:'+str(r['crop_id'])))
    for p in (S.STATE/'indexes').glob('*/crops.json'):
        for r in S.read(p):out.append(dict(r,id=p.parent.name+':'+r['crop_id'],crop_path=str(p.parent/'crops'/(r['crop_id']+'.jpg'))))
    return out
def find_crop(cid):
    for r in gallery():
        if r['id']==cid:return r
    raise KeyError('Crop not found')
def match(im,kind,exclude=None):
    results=[]
    with E.LOCK:
        q=feature(im,kind); oldfile=S.MEM/f'crop_{kind}_embeddings.npy';old=np.load(oldfile,allow_pickle=False,mmap_mode='r') if oldfile.is_file() else None
        for r in gallery():
            if r['id']==exclude:continue
            if r['id'].startswith('old:') and old is not None:v=old[int(r['embedding_row'])]
            else:
                path=S.resolve(r['crop_path']);a=cv2.imread(str(path))
                if a is None:continue
                cache=path.with_suffix('.'+kind+'.npy') if not r['id'].startswith('old:') else None
                if cache and cache.is_file():v=np.load(cache,allow_pickle=False)
                else:
                    v=feature(a,kind)
                    if cache:np.save(cache,v)
            if v.shape!=q.shape:raise ValueError('Gallery embedding dimensions mismatch')
            results.append(dict(id=r['id'],clip_uid=r['clip_uid'],timestamp_sec=r['timestamp_sec'],class_name=r.get('class_name'),track_uid=r.get('track_uid'),score=float(unit(v)@q)))
    return sorted(results,key=lambda x:-x['score'])[:12]
