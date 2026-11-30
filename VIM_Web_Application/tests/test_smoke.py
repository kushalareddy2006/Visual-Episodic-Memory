"""Synthetic integration tests only. No dataset or pretrained models needed."""
import time, sqlite3, json
from pathlib import Path
import cv2, numpy as np, pandas as pd, pytest
from fastapi.testclient import TestClient
from backend import store as S, engine as E, ranking as R, jobs as J
from backend.main import app

@pytest.fixture
def local(tmp_path,monkeypatch):
    root=tmp_path/'project'; data=root/'Dataset';data.mkdir(parents=True);base=root/'outputs/vim_notebooks';mem=base/'memory';mem.mkdir(parents=True);v2=root/'outputs/vim_v2';v2.mkdir();state=tmp_path/'appstate';state.mkdir()
    for k,v in dict(ROOT=root,DATA=data,BASE=base,MEM=mem,V2=v2,STATE=state,B15=base/'ranker',REG7=base/'detector.json').items():monkeypatch.setattr(S,k,v)
    p=data/'demo.mp4';w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),5,(64,48))
    for i in range(15):w.write(np.full((48,64,3),i*12,np.uint8))
    w.release();assert p.stat().st_size>0
    with sqlite3.connect(mem/'visual_memory.sqlite3') as c:
        pd.DataFrame([dict(clip_uid='demo',duration_sec=3,indexed_frame_count=3)]).to_sql('clips',c,index=False)
        pd.DataFrame([dict(clip_uid='demo',embedding_row=i,timestamp_sec=float(i)) for i in range(3)]).to_sql('frame_index',c,index=False)
        row=dict(clip_uid='demo',timestamp_sec=1.,class_name='bottle',confidence=.8,x1=5,y1=5,x2=25,y2=25,frame_width=64,frame_height=48,track_id=1,track_uid='demo:1')
        for table in ['tracks','context_detections','track_observations']:pd.DataFrame([row]).to_sql(table,c,index=False)
        pd.DataFrame(columns=['clip_uid','crop_id','crop_path','embedding_row']).to_sql('crop_index',c,index=False)
    rng=np.random.default_rng(2);F=R.unit(rng.normal(size=(3,512)));np.save(mem/'frame_clip_embeddings.npy',F)
    return TestClient(app),p

def test_ranker_math():
    rng=np.random.default_rng(1);F=R.unit(rng.normal(size=(15,512)));q=R.unit(rng.normal(size=(2,512)));b=R.build_bank(F,np.arange(15),15.0);x,s=R.make_features(b,q);assert x.shape[1]==532;assert np.isfinite(x).all();m=R.CompactRanker().eval();scores=R.fusion_scores(R.score_logits(m,x),s,.5);r=R.rank_segments(b,scores);assert 1<=len(r)<=5;assert all(0<=a<b<=15 for a,b,_ in r)

def test_inventory_and_media(local):
    c,p=local;assert c.get('/api/health').status_code==200;stats=c.get('/api/stats').json();assert stats['videos']==1 and stats['embeddings']==3
    a=c.get('/api/videos').json();assert a['items'][0]['id']=='demo' and 'path' not in a['items'][0];assert c.get('/api/videos/demo/frame?t=1&overlay=true').headers['content-type']=='image/jpeg';assert c.get('/api/videos/demo/media',headers={'Range':'bytes=0-31'}).status_code==206;assert c.get('/api/videos/missing').status_code==404
    assert c.get('/api/videos/demo/objects?q=bottle').json()['total']==2;assert c.get('/api/videos/demo/timeline').json()['tracks'];assert c.get('/api/memory/frame_index').json()['total']==3;assert c.get('/api/memory/invalid').status_code==422
    a=c.post('/api/videos/demo/search',json={'query':'Where was the bottle last seen?'}).json();assert a['results'][0]['start']==1 and a['results'][0]['score'] is None

def test_upload_dedup_and_index(local,monkeypatch):
    c,p=local;b=p.read_bytes();r=c.post('/api/upload',files={'file':('test.mp4',b,'video/mp4')});assert r.status_code==200,r.text;uid=r.json()['id'];assert c.post('/api/upload',files={'file':('copy.mp4',b,'video/mp4')}).json()['id']==uid;assert c.post('/api/upload',files={'file':('bad.exe',b,'application/octet-stream')}).status_code==400
    # Stand-in encoder only for testing plumbing, never shipped as app inference.
    monkeypatch.setattr(E,'encoder',lambda:None);monkeypatch.setattr(E,'image_features',lambda ims:R.unit(np.ones((len(ims),512),np.float32)));monkeypatch.setattr(E,'text_features',lambda texts:R.unit(np.ones((len(texts),512),np.float32)))
    job=c.post(f'/api/videos/{uid}/index',json={'detector':'none','tracker':'none'});assert job.status_code==200,job.text;jid=job.json()['id']
    for _ in range(100):
        a=c.get('/api/jobs/'+jid).json()
        if a['status'] not in ('queued','running'):break
        time.sleep(.05)
    assert a['status']=='complete',a;assert c.get(f'/api/videos/{uid}').json()['frames']==3
    r=c.post(f'/api/videos/{uid}/search',json={'query':'find a moment','method':'clip'});assert r.status_code==200,r.text;assert len(r.json()['results'])>0
    assert c.post(f'/api/videos/{uid}/index',json={'detector':'none','tracker':'none'}).status_code==422

def test_analytics_reads_actual_artifact(local):
    c,p=local;folder=S.V2/'23b_detector_optimization'/'run1';folder.mkdir(parents=True);(folder/'run_summary.json').write_text(json.dumps({'status':'completed_exploratory'}));pd.DataFrame([{'model':'test','precision':.4}]).to_csv(folder/'before_after_metrics.csv',index=False)
    a=c.get('/api/analytics').json();assert next(x for x in a if 'optimized' in x['title'])['rows'][0]['precision']==.4
