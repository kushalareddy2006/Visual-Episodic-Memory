import threading, time, re
import numpy as np
from . import store as S
from .ranking import *
LOCK=threading.RLock(); MODELS={}
def registry(kind):
    p=S.latest('25_incremental_expansion','model_registry.json') if kind=='expanded' else S.B15
    if not p:raise ValueError('Notebook 25 registry not found')
    return S.read(p/'model_registry.json')
def verified(reg):
    p=S.resolve(reg['path'])
    for name,sha in reg['files'].items():
        if S.digest(p/name)!=sha:raise ValueError('Fingerprint mismatch: '+name)
    return p

def encoder():
    if 'clip' not in MODELS:
        from transformers import CLIPModel,CLIPProcessor
        enc=registry('original')['encoder_registry'];p=verified(enc)
        torch.set_num_threads(4)
        model=CLIPModel.from_pretrained(str(p),local_files_only=True,use_safetensors=True).eval()
        if model.config.projection_dim!=512:raise ValueError('Expected 512-D CLIP archive')
        MODELS['clip']=(model,CLIPProcessor.from_pretrained(str(p),local_files_only=True))
    return MODELS['clip']
def text_features(texts):
    m,p=encoder();x=p(text=texts,padding=True,truncation=True,max_length=m.config.text_config.max_position_embeddings,return_tensors='pt')
    with torch.inference_mode():v=m.text_projection(m.text_model(input_ids=x['input_ids'],attention_mask=x.get('attention_mask'),return_dict=True).pooler_output)
    return unit(v.float().numpy())
def image_features(images):
    from PIL import Image
    import cv2
    m,p=encoder();x=p(images=[Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)) for im in images],return_tensors='pt')
    with torch.inference_mode():v=m.visual_projection(m.vision_model(pixel_values=x['pixel_values'],return_dict=True).pooler_output)
    return unit(v.float().numpy())
def ranker(kind):
    if kind not in MODELS:
        r=registry(kind);p=verified(r)
        if r['input_dim']!=532 or tuple(r['scales'])!=SCALES_NEW or r['target_fps']!=1 or r['proposal_nms']!=.5:raise ValueError('Incompatible ranker registry')
        if r['encoder_registry']['files']!=registry('original')['encoder_registry']['files']:raise ValueError('Encoder mismatch')
        m=CompactRanker();m.load_state_dict(torch.load(p/r['selected_checkpoint'],map_location='cpu',weights_only=True));MODELS[kind]=(m.eval(),float(r['fusion_weight']))
    return MODELS[kind]
def narrative_scores(uid,query,bounds,semantic=False):
    from sklearn.feature_extraction.text import TfidfVectorizer
    n=S.narrations(uid)
    if not n:return None
    n=sorted(n,key=lambda x:x['timestamp_sec']);t=np.array([x['timestamp_sec'] for x in n]);docs=[x['text'] for x in n]
    if semantic:
        from sentence_transformers import SentenceTransformer
        if 'minilm' not in MODELS:MODELS['minilm']=SentenceTransformer(str(S.V2/'24_text_cache/minilm_checkpoint') if (S.V2/'24_text_cache/minilm_checkpoint/modules.json').is_file() else 'sentence-transformers/all-MiniLM-L6-v2',device='cpu',local_files_only=True)
        m=MODELS['minilm'];v=m.encode(docs+[query],normalize_embeddings=True);sims=np.maximum(v[:-1]@v[-1],0)
    else:
        a=[]
        for opts in [dict(analyzer='word',ngram_range=(1,2),stop_words='english',sublinear_tf=True),dict(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True)]:
            v=TfidfVectorizer(**opts)
            try:mat=v.fit_transform(docs);a.append((mat@v.transform([query]).T).toarray().ravel())
            except ValueError:pass
        if not a:return None
        sims=np.mean(a,axis=0)
    scores=[]
    for a,b in bounds:
        lo=np.searchsorted(t,a-3);hi=np.searchsorted(t,b+3,side='right');dist=np.maximum(np.maximum(a-t[lo:hi],t[lo:hi]-b),0);scores.append(float(np.max(sims[lo:hi]*np.exp(-dist/3))) if hi>lo else 0.)
    return np.array(scores) if np.ptp(scores)>1e-8 and max(scores)>0 else None

def structured(r,query,current_time):
    q=query.lower();last='last seen' in q or 'last appearance' in q; all_seen='all appearances' in q or 'all occurrences' in q; now=('visible' in q and ('moment' in q or 'now' in q))
    if not(last or all_seen or now):return None
    obs=S.observations(r['id']); labels=sorted({str(x['class_name']) for x in obs},key=len,reverse=True)
    matched=[l for l in labels if re.search(r'\b'+re.escape(l.lower())+r's?\b',q)]
    if now:
        candidates=[x for x in obs if abs(float(x['timestamp_sec'])-current_time)<=.5]
        ts=sorted({float(x['timestamp_sec']) for x in candidates},key=lambda t:abs(t-current_time))
        if ts:
            t=ts[0]; names=sorted({x['class_name'] for x in candidates if x['timestamp_sec']==t});return dict(method='sampled object lookup',results=[dict(start=t,end=t,score=None,evidence=t)],message='Predicted objects at nearest sampled frame: '+', '.join(names)+'. Not exhaustive.')
        return dict(method='sampled object lookup',results=[],message='No object observations near the current playback time.')
    if not matched:return dict(method='sampled object lookup',results=[],message='No matching object class in stored observations. This does not prove the object was absent.')
    label=matched[0];t=sorted({float(x['timestamp_sec']) for x in obs if x['class_name']==label}); chosen=t[-1:] if last else t[:5]
    return dict(method='sampled object lookup',results=[dict(start=a,end=a,score=None,evidence=a) for a in chosen],message=(f'Last sampled prediction of {label} at {t[-1]:.1f}s. Not a confirmed location or physical identity.' if last else f'{label}: {len(t)} sampled timestamps; showing first five. See detection observations for the complete list.'))
def search(r,query,method,current_time=0):
    st=structured(r,query,current_time)
    if st is not None:return dict(st,latency_ms=None)
    start=time.perf_counter();F,t,d=S.features(r)
    with LOCK:
        bank=build_bank(F,t,d);q=text_features([query,visual_prompt(query)]);x,sem=make_features(bank,q);used=method;threshold=.5
        if method=='clip':scores=percentile(sem)
        else:
            m,w=ranker('original' if method in ('original','narration','minilm') else 'expanded');scores=fusion_scores(score_logits(m,x),sem,w)
            if method in ('narration','minilm'):
                n=narrative_scores(r['id'],query,bank['bounds'],method=='minilm')
                if n is None:used='original (no usable narration signal)'
                else:scores=percentile(n) if method=='narration' else .5*percentile(n)+.5*scores;threshold=.3
        result=temporal_nms([(float(a),float(b),float(s)) for (a,b),s in zip(bank['bounds'],scores)],threshold=threshold)
    return dict(method=used,latency_ms=round((time.perf_counter()-start)*1000,1),results=[dict(start=a,end=b,score=s,evidence=float(t[np.argmin(abs(t-(a+b)/2))])) for a,b,s in result],message='Candidate moments, not confirmed answers. Review video evidence; scores are relative ranks, not probabilities.')
