import os, json, hashlib, sqlite3, re
from pathlib import Path, PureWindowsPath
import pandas as pd
import numpy as np
ROOT=Path(os.environ.get('VIM_PROJECT_ROOT',r'E:\Computervision')).resolve()
APP=Path(__file__).resolve().parents[1]
DATA=ROOT/'Dataset'; BASE=ROOT/'outputs/vim_notebooks'; V2=ROOT/'outputs/vim_v2'
MEM=BASE/'18_persistent_visual_memory/20261128T140513Z_1a75e493'
B15=BASE/'15_nlq_ranking_refinement/20261126T183602Z_c597435d'
REG7=BASE/'07_detector_optimization/20261126T122912Z_4e801625/model_registry.json'
STATE=Path(os.environ.get('VIM_APP_STATE',str(APP/'state'))).resolve(); STATE.mkdir(parents=True,exist_ok=True)
EXT={'.mp4','.avi','.mov','.mkv','.webm'}
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def resolve(p):
    for old in [r'C:\Users\kusha\OneDrive\Documents\Computervision',r'E:\Computervision']:
        try:return ROOT.joinpath(*PureWindowsPath(str(p)).relative_to(PureWindowsPath(old)).parts)
        except ValueError:pass
    p=Path(p);return p if p.is_absolute() else ROOT/p

def latest(stage, required):
    p=V2/stage
    options=sorted((x for x in p.glob('*') if x.is_dir() and (x/required).is_file()),reverse=True)
    for x in options:
        if (x/'run_summary.json').is_file():
            try:
                if read(x/'run_summary.json').get('status') not in ('complete','completed','completed_exploratory','success',None):continue
            except Exception:continue
        return x
    return None

def csv(p):
    return pd.read_csv(p) if p and Path(p).is_file() else pd.DataFrame()
def records(df):return json.loads(df.to_json(orient='records'))
def db_rows(table,uid=None):
    allowed={'clips','frame_index','tracks','track_observations','context_detections','crop_index','spatial_relations','apparent_motion'}
    if table not in allowed:raise ValueError('Unknown table')
    p=MEM/'visual_memory.sqlite3'
    if not p.is_file():return []
    with sqlite3.connect(p.as_uri()+'?mode=ro',uri=True) as c:
        c.row_factory=sqlite3.Row
        return [dict(r) for r in c.execute(f'SELECT * FROM {table}'+(' WHERE clip_uid=?' if uid else ''),(uid,) if uid else ())]
def own_db():
    c=sqlite3.connect(STATE/'app.sqlite3',timeout=30);c.row_factory=sqlite3.Row
    c.execute('CREATE TABLE IF NOT EXISTS uploads(id TEXT PRIMARY KEY, name TEXT, path TEXT, sha TEXT UNIQUE)');c.commit();return c

def library():
    m=csv(ROOT/'outputs/full_dataset/02_preprocessing/model_input_manifest.csv'); meta={str(r['clip_uid']):r for r in records(m)} if 'clip_uid' in m else {}
    old={r['clip_uid']:r for r in db_rows('clips')}; cache={}
    for stage in ['25_incremental_expansion','26_independent_evaluation']:
        run=latest(stage,'feature_receipts.csv')
        if run:
            for r in records(csv(run/'feature_receipts.csv')):
                folder=resolve(r['cache_path'])
                if (folder/'frame_embeddings.npy').is_file() and (folder/'frame_embedding_index.csv').is_file():cache[r['clip_uid']]=r
    rows={}
    for p in DATA.rglob('*') if DATA.exists() else []:
        if not p.is_file() or p.suffix.lower() not in EXT:continue
        uid=p.stem
        if uid in rows:continue
        md=meta.get(uid,{});o=old.get(uid,{});ca=cache.get(uid,{})
        rows[uid]=dict(id=uid,name=uid,path=str(p),source='Ego4D',split=md.get('split','unknown'),duration=float(o.get('duration_sec') or ca.get('duration_sec') or md.get('video_duration_sec') or 0),frames=int(o.get('indexed_frame_count') or ca.get('frames') or 0),origin='memory18' if o else 'cache25/26' if ca else '',cache=ca.get('cache_path'))
    with own_db() as c:
        for r in c.execute('SELECT * FROM uploads'):
            if Path(r['path']).is_file():
                import cv2
                cap=cv2.VideoCapture(r['path']);fps=cap.get(cv2.CAP_PROP_FPS);duration=cap.get(cv2.CAP_PROP_FRAME_COUNT)/fps if fps>0 else 0;cap.release()
                rows[r['id']]=dict(id=r['id'],name=r['name'],path=r['path'],source='Upload',split='custom',duration=duration,frames=0,origin='',cache=None)
    for uid,r in rows.items():
        p=STATE/'indexes'/uid/'meta.json'
        if p.is_file():
            a=read(p)
            if (p.parent/'features.npy').is_file() and (p.parent/'times.npy').is_file():r.update(duration=a['duration'],frames=a['frames'],origin='app27')
    return rows

def get_video(uid):
    r=library().get(uid)
    if not r:raise KeyError('Video not found')
    return r

def public(r):return {k:v for k,v in r.items() if k not in ('path','cache')}
def features(r):
    uid=r['id']; origin=r['origin']
    if origin=='app27':
        p=STATE/'indexes'/uid;F=np.load(p/'features.npy',allow_pickle=False);t=np.load(p/'times.npy',allow_pickle=False)
    elif origin=='memory18':
        idx=pd.DataFrame(db_rows('frame_index',uid)).sort_values('embedding_row');F=np.load(MEM/'frame_clip_embeddings.npy',mmap_mode='r',allow_pickle=False)[idx.embedding_row.to_numpy(int)];t=idx.timestamp_sec.to_numpy(float)
    elif origin=='cache25/26':
        p=resolve(r['cache']);idx=csv(p/'frame_embedding_index.csv').sort_values('embedding_row');F=np.load(p/'frame_embeddings.npy',allow_pickle=False)[idx.embedding_row.to_numpy(int)];t=idx.timestamp_sec.to_numpy(float)
    else:raise ValueError('Video is not indexed. Process it first.')
    if F.shape!=(len(t),512) or not len(t) or not np.isfinite(F).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError('Incompatible embedding cache')
    order=np.argsort(t);return np.asarray(F[order],np.float32),t[order],max(float(r['duration']),float(t.max())+.001)

def observations(uid):
    p=STATE/'indexes'/uid/'objects.json'
    if p.is_file():return read(p)
    return [dict(r,observation_type='track') for r in db_rows('track_observations',uid)]+[dict(r,observation_type='detection') for r in db_rows('context_detections',uid)]
def narrations(uid):
    p=latest('22_narration_hybrid','aligned_narrations.csv')
    d=csv(p/'aligned_narrations.csv') if p else pd.DataFrame()
    return records(d[d.clip_uid==uid][['timestamp_sec','text']]) if 'clip_uid' in d else []

def analytics():
    specs=[('Independent visual retrieval','26_independent_evaluation','heldout_metrics.csv'),('Ranking latency (excluding encoding)','26_independent_evaluation','ranking_latency.csv'),('Detection development — optimized, confidence-truncated AP','23b_detector_optimization','before_after_metrics.csv'),('Narration-assisted development (human text)','22_narration_hybrid','development_metrics.csv'),('Semantic internal validation','24_semantic_temporal_retrieval','validation_metrics.csv'),('Expanded visual training','25_incremental_expansion','training_history.csv'),('Expanded visual development','25_incremental_expansion','development_metrics.csv')]
    out=[]
    for title,stage,file in specs:
        p=latest(stage,file);out.append(dict(title=title,source=stage+'/'+file,rows=records(csv(p/file)) if p else []))
    p=V2/'23_ground_truth_evaluation/detector_metrics.csv';out.append(dict(title='Detection development — baseline, confidence-truncated AP',source='23_ground_truth_evaluation/detector_metrics.csv',rows=records(csv(p))))
    return out
