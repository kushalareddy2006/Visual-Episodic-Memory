import threading, uuid, shutil, os, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from . import store as S, engine as E
POOL=ThreadPoolExecutor(max_workers=1); JOBS={}; GUARD=threading.RLock()
def update(j,**kw):
    with GUARD:JOBS[j].update(kw)
def detector(name):
    reg=next((x for x in S.read(S.REG7) if x['model']==name and x['status']=='archived'),None)
    if not reg:raise ValueError('Archived detector not found: '+name)
    p=S.resolve(reg['path'])
    if S.digest(p)!=reg['sha256']:raise ValueError('Detector fingerprint mismatch')
    return p

def process(j,r,config):
    uid=r['id']; final=S.STATE/'indexes'/uid; tmp=final.with_name(uid+'.partial'); cap=None
    try:
        update(j,status='running',stage='Validating video')
        cap=cv2.VideoCapture(r['path']);fps=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps<=0 or count<=0:raise ValueError('OpenCV cannot decode video or metadata')
        dur=count/fps;step=max(1,round(fps));track_step=max(1,round(fps/config['tracking_fps']));conf=config['confidence'];mode=config['detector'];tracker=config['tracker']
        if mode=='faster_rcnn' and tracker!='none':raise ValueError('Faster R-CNN supports detection only here; select YOLO for tracking')
        if tmp.exists():shutil.rmtree(tmp)
        tmp.mkdir(parents=True); (tmp/'crops').mkdir()
        with E.LOCK:
            cached=S.features(r) if r['origin'] else None
            if cached is None:E.encoder()
            if mode=='yolo26n':
                from ultralytics import YOLO
                # Fresh tracker state for each video; no cross-video IDs.
                net=YOLO(str(detector(mode)))
            elif mode=='faster_rcnn':
                import torch
                from torchvision.models.detection import fasterrcnn_resnet50_fpn
                from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
                net=fasterrcnn_resnet50_fpn(weights=None,weights_backbone=None);net.load_state_dict(torch.load(detector(mode),map_location='cpu',weights_only=True));net.eval();names=FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta['categories']
            else:net=None
            vec=[];times=[];batch=[];obs=[];crops=[];seen=set();k=0; crop_limit=240
            while True:
                if JOBS[j]['cancel']:raise InterruptedError('Cancelled by user')
                ok=cap.grab()
                if not ok:break
                is_clip=cached is None and k%step==0; is_det=net is not None and k%track_step==0
                if is_clip or is_det:
                    ok,im=cap.retrieve()
                    if not ok:raise ValueError(f'Decode failed at frame {k}')
                    h,w=im.shape[:2]
                    if is_clip:batch.append(im.copy());times.append(k/fps)
                    if len(batch)>=8:vec.append(E.image_features(batch));batch=[]
                    if is_det:
                        if mode=='yolo26n':
                            kw=dict(conf=conf,imgsz=640,device='cpu',verbose=False)
                            out=(net.track(im,persist=True,tracker=tracker+'.yaml',**kw) if tracker!='none' else net.predict(im,**kw))[0];b=out.boxes
                            ids=b.id.cpu().tolist() if b.id is not None else [None]*len(b)
                            rows=[(out.names[int(c)],float(s),bb,int(t) if t is not None else None) for c,s,bb,t in zip(b.cls.cpu().tolist(),b.conf.cpu().tolist(),b.xyxy.cpu().tolist(),ids)]
                        else:
                            import torch
                            tensor=torch.from_numpy(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).permute(2,0,1).float()/255
                            with torch.inference_mode():b=net([tensor])[0]
                            rows=[(names[int(c)],float(s),bb,None) for c,s,bb in zip(b['labels'].tolist(),b['scores'].tolist(),b['boxes'].tolist()) if s>=conf]
                        for label,score,bb,tid in rows:
                            x1,y1,x2,y2=map(float,bb);x1,x2=np.clip([x1,x2],0,w);y1,y2=np.clip([y1,y2],0,h)
                            if x2<=x1 or y2<=y1:continue
                            rec=dict(clip_uid=uid,frame_index=k,timestamp_sec=k/fps,class_name=label,confidence=score,x1=float(x1),y1=float(y1),x2=float(x2),y2=float(y2),frame_width=w,frame_height=h,track_id=tid,track_uid=f'{uid}:{tracker}:{tid}' if tid is not None else None,experiment=mode+'_'+tracker,observation_type='track' if tid is not None else 'detection')
                            obs.append(rec);key=(tid,label) if tid is not None else (label,k//max(1,round(fps*5)))
                            if len(crops)<crop_limit and key not in seen:
                                crop=im[int(y1):int(y2),int(x1):int(x2)]
                                if min(crop.shape[:2])>=8:
                                    cid=str(len(crops));cv2.imwrite(str(tmp/'crops'/f'{cid}.jpg'),crop);crops.append(dict(rec,crop_id=cid));seen.add(key)
                k+=1
                if k%max(1,round(fps))==0:update(j,progress=min(95,round(95*k/count)),stage=f'Indexing frame {k:,} / {count:,}',frames=len(times),objects=len(obs))
            if batch:vec.append(E.image_features(batch))
            if not vec and cached is None:raise ValueError('No frames decoded')
            if JOBS[j]['cancel']:raise InterruptedError('Cancelled by user')
        update(j,stage='Saving visual memory',progress=97)
        F=np.concatenate(vec) if cached is None else cached[0];times=times if cached is None else cached[1];dur=dur if cached is None else cached[2];np.save(tmp/'features.npy',F);np.save(tmp/'times.npy',np.asarray(times));(tmp/'objects.json').write_text(S.json.dumps(obs));(tmp/'crops.json').write_text(S.json.dumps(crops));(tmp/'meta.json').write_text(S.json.dumps(dict(duration=dur,frames=len(F),config=config)))
        final.parent.mkdir(exist_ok=True,parents=True)
        if final.exists():raise ValueError('An app index already exists; original cache preserved')
        tmp.rename(final);update(j,status='complete',progress=100,stage='Search-ready',frames=len(F),objects=len(obs))
    except InterruptedError as e:update(j,status='cancelled',stage=str(e))
    except Exception as e:update(j,status='error',stage=str(e))
    finally:
        if cap is not None:cap.release()
        if tmp.exists():shutil.rmtree(tmp,ignore_errors=True)
def start(r,config):
    with GUARD:
        if any(x['video_id']==r['id'] and x['status'] in ('queued','running') for x in JOBS.values()):raise ValueError('Video already processing')
        if r['origin']=='app27':raise ValueError('Video already indexed in app')
        if r['origin'] and config['detector']=='none':raise ValueError('Existing CLIP cache already available')
        j=uuid.uuid4().hex;JOBS[j]=dict(id=j,video_id=r['id'],status='queued',stage='Waiting for CPU worker',progress=0,cancel=False,frames=0,objects=0)
        POOL.submit(process,j,r,config);return JOBS[j].copy()
