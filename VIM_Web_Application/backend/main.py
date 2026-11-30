from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal
from pathlib import Path
import uuid, hashlib, os, cv2, numpy as np
from . import store as S, engine as E, jobs as J, reid as R
app=FastAPI(title='VIM Visual Episodic Memory',version='1.0')
def video(uid):
    try:return S.get_video(uid)
    except KeyError as e:raise HTTPException(404,str(e))
def fail(e):raise HTTPException(422,str(e))
def safe_rows(rows):
    return [{k:v for k,v in r.items() if 'path' not in k.lower()} for r in rows]
@app.get('/api/health')
def health():
    return dict(dataset=S.DATA.is_dir(),memory=(S.MEM/'visual_memory.sqlite3').is_file(),original=(S.B15/'model_registry.json').is_file(),expanded=S.latest('25_incremental_expansion','model_registry.json') is not None,detector=S.REG7.is_file(),device='CPU',note='Registry presence only; fingerprints checked at model load')
@app.get('/api/stats')
def stats():
    a=list(S.library().values());n=S.latest('22_narration_hybrid','aligned_narrations.csv');new=[r for r in a if r['origin']=='app27'];obs=[x for r in new for x in S.observations(r['id'])];return dict(videos=len(a),indexed=sum(bool(r['origin']) for r in a),embeddings=sum(r['frames'] for r in a),detections=len(S.db_rows('context_detections'))+len(obs),tracks=len(S.db_rows('tracks'))+len({x['track_uid'] for x in obs if x.get('track_uid')}),narrations=len(S.csv(n/'aligned_narrations.csv')) if n else 0,uploads=sum(r['source']=='Upload' for r in a))
@app.get('/api/videos')
def videos(q:str='',indexed:str='all',split:str='all',page:int=Query(1,ge=1),size:int=Query(12,ge=1,le=100)):
    a=[r for r in S.library().values() if q.lower() in (r['name']+' '+r['id']).lower() and (indexed=='all' or bool(r['origin'])==(indexed=='yes')) and (split=='all' or r['split']==split)];a.sort(key=lambda r:(not bool(r['origin']),r['name']));return dict(total=len(a),items=[S.public(r) for r in a[(page-1)*size:page*size]])
@app.get('/api/videos/{uid}')
def detail(uid:str):return S.public(video(uid))
@app.get('/api/videos/{uid}/media')
def media(uid:str):return FileResponse(video(uid)['path'])
@app.get('/api/videos/{uid}/frame')
def frame(uid:str,t:float=Query(0,ge=0),overlay:bool=False,q:str=''):
    r=video(uid);cap=cv2.VideoCapture(r['path'])
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,im=cap.read()
        if not ok:raise HTTPException(404,'Frame not decodable')
        if overlay:
            obs=S.observations(uid);near=[x for x in obs if abs(float(x['timestamp_sec'])-t)<.11]
            if q.strip() and near:
                labels=sorted({str(x.get('class_name','')).lower() for x in obs if x.get('class_name')}, key=len, reverse=True)
                matched=[lab for lab in labels if lab and __import__('re').search(r'\b'+__import__('re').escape(lab)+r's?\b', q.lower())]
                filtered=[x for x in near if str(x.get('class_name','')).lower() in matched]
                if filtered:
                    near=filtered
            for x in near:
                a,b,c,d=map(int,[x['x1'],x['y1'],x['x2'],x['y2']]);cv2.rectangle(im,(a,b),(c,d),(80,220,100),2);cv2.putText(im,str(x['class_name'])+' '+str(x.get('track_id') or ''),(a,max(15,b)),cv2.FONT_HERSHEY_SIMPLEX,.5,(80,220,100),2)
        h,w=im.shape[:2];im=cv2.resize(im,(min(w,960),max(1,int(h*min(w,960)/w))));ok,b=cv2.imencode('.jpg',im)
        if not ok:raise HTTPException(500,'Frame encoding failed')
        return Response(b.tobytes(),media_type='image/jpeg',headers={'Cache-Control':'private, max-age=3600' if not overlay else 'no-cache'})
    finally:cap.release()
# On-demand evidence uses the archived detector, not pilot observations.
import threading, re
from functools import lru_cache
_EVIDENCE_LOCK=threading.Lock()
@lru_cache(maxsize=1)
def evidence_model():
    from ultralytics import YOLO
    return YOLO(str(J.detector('yolo26n')))
@app.get('/api/videos/{uid}/annotated-evidence')
def annotated_evidence(uid:str,t:float=Query(0,ge=0),q:str=''):
    cap=cv2.VideoCapture(video(uid)['path'])
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,im=cap.read()
        if not ok:raise HTTPException(404,'Evidence frame not decodable')
    finally:cap.release()
    try:
        with _EVIDENCE_LOCK:
            out=evidence_model().predict(im,conf=.25,imgsz=640,device='cpu',verbose=False)[0]
        rows=[(str(out.names[int(c)]),float(score),bb) for c,score,bb in zip(out.boxes.cls.cpu().tolist(),out.boxes.conf.cpu().tolist(),out.boxes.xyxy.cpu().tolist())]
    except Exception as e:raise HTTPException(503,'Evidence detector unavailable: '+str(e))
    query=q.lower();matched=[x for x in rows if re.search(r'\b'+re.escape(x[0].lower())+r's?\b',query) or (x[0]=='refrigerator' and re.search(r'\bfridge\b',query))]
    chosen=matched or rows
    for label,score,bb in chosen:
        a,b,c,d=map(int,bb);color=(80,220,100) if matched else (0,190,255)
        cv2.rectangle(im,(a,b),(c,d),color,3);cv2.putText(im,f'{label} {score:.2f}',(a,max(20,b-5)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
    h,w=im.shape[:2];im=cv2.resize(im,(min(w,960),max(1,int(h*min(w,960)/w))))
    status='Query class detected' if matched else ('Other detections only - no query class match' if rows else 'No objects detected')
    cv2.rectangle(im,(0,0),(im.shape[1],48),(20,20,20),-1)
    cv2.putText(im,status,(8,19),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
    cv2.putText(im,f'Evidence: {t:.2f} s',(8,39),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
    ok,b=cv2.imencode('.jpg',im)
    if not ok:raise HTTPException(500,'Evidence encoding failed')
    return Response(b.tobytes(),media_type='image/jpeg',headers={'Cache-Control':'no-store'})

@app.post('/api/upload')
async def upload(file:UploadFile=File(...)):
    suffix=Path(file.filename or '').suffix.lower()
    if suffix not in S.EXT:raise HTTPException(400,'Unsupported video extension')
    folder=S.STATE/'uploads';folder.mkdir(exist_ok=True);uid=uuid.uuid4().hex;p=folder/(uid+suffix);h=hashlib.sha256();count=0
    try:
        with p.open('wb') as f:
            while chunk:=await file.read(1024*1024):
                count+=len(chunk)
                if count>4*1024**3:raise HTTPException(413,'4 GiB upload limit')
                h.update(chunk);f.write(chunk)
        cap=cv2.VideoCapture(str(p));ok=cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT)>0;cap.release()
        if not ok:raise HTTPException(422,'Video could not be decoded')
        with S.own_db() as c:
            old=c.execute('SELECT id FROM uploads WHERE sha=?',(h.hexdigest(),)).fetchone()
            if old:p.unlink();return dict(id=old['id'],duplicate=True)
            c.execute('INSERT INTO uploads VALUES(?,?,?,?)',(uid,Path(file.filename).name,str(p),h.hexdigest()));c.commit()
        return dict(id=uid,duplicate=False)
    except Exception:
        p.unlink(missing_ok=True);raise
class Config(BaseModel):
    detector:Literal['yolo26n','faster_rcnn','none']='yolo26n';tracker:Literal['bytetrack','botsort','none']='bytetrack';tracking_fps:float=Field(5,ge=1,le=10);confidence:float=Field(.25,ge=.01,le=1)
@app.post('/api/videos/{uid}/index')
def index(uid:str,config:Config):
    r=video(uid)
    try:return J.start(r,config.model_dump())
    except Exception as e:fail(e)
@app.get('/api/jobs/{jid}')
def job(jid:str):
    if jid not in J.JOBS:raise HTTPException(404,'Job not found')
    return J.JOBS[jid].copy()
@app.post('/api/jobs/{jid}/cancel')
def cancel(jid:str):job(jid);J.update(jid,cancel=True);return job(jid)
class Search(BaseModel):
    query:str=Field(min_length=1,max_length=500);current_time:float=Field(0,ge=0);method:Literal['expanded','original','clip','narration','minilm']='expanded'
@app.post('/api/videos/{uid}/search')
def search(uid:str,s:Search):
    r=video(uid)
    try:return E.search(r,s.query,s.method,s.current_time)
    except Exception as e:fail(e)
@app.get('/api/videos/{uid}/objects')
def objects(uid:str,q:str='',confidence:float=Query(0,ge=0,le=1),page:int=Query(1,ge=1),size:int=Query(100,ge=1,le=1000),t:float|None=None):
    video(uid);a=[r for r in S.observations(uid) if q.lower() in (str(r.get('class_name',''))+' '+str(r.get('track_uid',''))).lower() and float(r.get('confidence',0))>=confidence and (t is None or abs(float(r['timestamp_sec'])-t)<.11)];a.sort(key=lambda r:float(r['timestamp_sec']));return dict(total=len(a),items=safe_rows(a[(page-1)*size:page*size]))
@app.get('/api/videos/{uid}/timeline')
def timeline(uid:str):
    video(uid);a=S.observations(uid);groups={}
    for r in a:
        key=r.get('track_uid') or 'class:'+r['class_name'];groups.setdefault(key,[]).append(r)
    events=[];tracks=[]
    for key,g in groups.items():
        g.sort(key=lambda x:x['timestamp_sec']);a,b=g[0],g[-1];label=a['class_name'];events.extend([dict(t=a['timestamp_sec'],text=label+' first sampled appearance',kind='observation'),dict(t=b['timestamp_sec'],text=label+' last sampled appearance',kind='observation')]);tracks.append(dict(id=key,label=label,first=a['timestamp_sec'],last=b['timestamp_sec'],count=len(g),tracked=not key.startswith('class:')))
    events.extend(dict(t=r['timestamp_sec'],text=r['text'],kind='human narration') for r in S.narrations(uid));return dict(events=sorted(events,key=lambda x:x['t']),tracks=tracks)
@app.get('/api/crops')
def crops(page:int=Query(1,ge=1),size:int=Query(30,ge=1,le=100)):
    a=R.gallery();return dict(total=len(a),items=safe_rows(a[(page-1)*size:page*size]))
@app.get('/api/crop/{cid}')
def crop(cid:str):
    try:r=R.find_crop(cid);p=S.resolve(r['crop_path']);return FileResponse(p) if p.is_file() else Response(status_code=404)
    except KeyError:raise HTTPException(404,'Crop not found')
@app.post('/api/reid')
async def reid(kind:Literal['hsv','dinov2','clip']=Form('dinov2'),crop_id:str=Form(''),file:UploadFile|None=File(None)):
    try:
        if file:
            b=await file.read(20*1024*1024+1)
            if len(b)>20*1024*1024:raise ValueError('Reference image too large')
            im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
        else:im=cv2.imread(str(S.resolve(R.find_crop(crop_id)['crop_path'])))
        if im is None:raise ValueError('Invalid reference image')
        from starlette.concurrency import run_in_threadpool
        return await run_in_threadpool(R.match,im,kind,crop_id)
    except Exception as e:fail(e)
@app.get('/api/analytics')
def analytics():return S.analytics()
@app.get('/api/memory/{table}')
def memory(table:str,page:int=Query(1,ge=1),size:int=Query(50,ge=1,le=200),uid:str|None=None):
    try:
        a=S.db_rows(table,uid);return dict(total=len(a),items=safe_rows(a[(page-1)*size:page*size]))
    except Exception as e:fail(e)
if (S.APP/'frontend/dist').exists():app.mount('/',StaticFiles(directory=S.APP/'frontend/dist',html=True),name='frontend')
