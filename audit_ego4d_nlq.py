#!/usr/bin/env python3
"""Read-only audit for a local Ego4D NLQ dataset (Windows/Linux).

Usage:
  python audit_ego4d_nlq.py --root "D:\\Projects\\Computervision\\Dataset_NLQ_Prepared"
  python audit_ego4d_nlq.py --root "..." --sample-decode --full-decode

The audit NEVER modifies or deletes input files. Reports are written to a separate
folder (default: <root>_audit_report, a sibling of the dataset).
"""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import traceback
import zipfile
from datetime import datetime

VIDEOS = {'.mp4', '.mov', '.avi', '.mkv', '.webm', '.m4v', '.mpeg', '.mpg'}
FEATURES = {'.npy', '.npz', '.pt', '.pth', '.pkl', '.pickle', '.h5', '.hdf5', '.safetensors'}
IMAGES = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
JSONS = {'.json', '.jsonl', '.ndjson'}
SPLITS = ('train', 'val', 'valid', 'validation', 'test')
MAX_SAMPLES = 100


def as_number(x):
    try:
        if x is None or isinstance(x, bool):
            return None
        y = float(x)
        return y if math.isfinite(y) else None
    except (ValueError, TypeError, OverflowError):
        return None


def first(d, *names):
    for name in names:
        if isinstance(d, dict) and d.get(name) not in (None, ''):
            return d[name]
    return None


def split_of(path, root):
    try:
        parts = [x.lower() for x in path.relative_to(root).parts]
    except ValueError:
        parts = [str(path).lower()]
    for part in parts:
        t = part.replace('validation','val').replace('valid','val')
        if t.startswith('train') or '_train' in t or 'train_' in t:
            return 'train'
        if t == 'val' or t.startswith('val_') or t.endswith('_val') or '_val.' in t:
            return 'val'
        if t.startswith('test') or '_test' in t or 'test_' in t:
            return 'test'
    return 'unknown'


def norm_split(v, fallback='unknown'):
    v = str(v or '').strip().lower()
    if v in ('training', 'train'): return 'train'
    if v in ('validation', 'valid', 'val', 'dev'): return 'val'
    if v in ('test', 'testing'): return 'test'
    return fallback


def read_root(path):
    try:
        with path.open('r', encoding='utf-8-sig') as f:
            return json.load(f)
    except Exception as e:
        return e


def detect_rows(d, parent_video=None, parent_split=None):
    """Yield normalized (clip, context) from official Ego4D or flat prepared JSON."""
    if isinstance(d, list):
        for item in d:
            yield from detect_rows(item, parent_video, parent_split)
        return
    if not isinstance(d, dict):
        return
    split = norm_split(first(d, 'split', 'subset', 'partition'), parent_split or 'unknown')
    video_id = str(first(d,'video_uid', 'source_video_uid', 'video_id') or parent_video or '').strip()
    # Official structure: each video contains canonical clips and each clip has annotations.
    if isinstance(d.get('videos'), list):
        for video in d['videos']:
            yield from detect_rows(video, video_id or None, split)
        return
    if isinstance(d.get('clips'), list):
        for clip in d['clips']:
            yield from detect_rows(clip, video_id or None, split)
        return
    for key in ('records','samples','data','entries','items'):
        if isinstance(d.get(key), list) and not first(d, 'clip_uid','clip_id'):
            for item in d[key]:
                yield from detect_rows(item, video_id or None, split)
            return
    # NLQ entries can also occur as flat query records, e.g. {clip_uid, question, start, end}.
    clip_id = str(first(d,'clip_uid','clip_id','clip_uuid') or '').strip()
    query_entries = []
    if isinstance(d.get('annotations'), list):
        for ann in d['annotations']:
            if isinstance(ann, dict):
                if isinstance(ann.get('language_queries'), list):
                    for q in ann['language_queries']:
                        if isinstance(q, dict): query_entries.append((q,ann.get('annotation_uid')))
                elif ('query' in ann or 'question' in ann) and 'query_sets' not in ann:
                    query_entries.append((ann,ann.get('annotation_uid')))
    elif isinstance(d.get('language_queries'), list):
        for q in d['language_queries']:
            if isinstance(q,dict): query_entries.append((q,d.get('annotation_uid')))
    elif ('query' in d or 'question' in d or 'text_query' in d or 'text' in d) and (clip_id or video_id):
        query_entries = [(d,d.get('annotation_uid'))]
    # Only expose clip records with NLQ, or a top-level NLQ clip that has annotations=[] (test).
    is_nlq_clip = bool((clip_id or query_entries) and (query_entries or 'annotations' in d or 'language_queries' in d))
    if is_nlq_clip:
        yield {'clip_uid':clip_id,'video_uid':video_id,'split':split,'clip_start_sec':as_number(d.get('clip_start_sec')),
               'clip_end_sec':as_number(d.get('clip_end_sec')),'video_start_sec':as_number(d.get('video_start_sec')),
               'video_end_sec':as_number(d.get('video_end_sec')),
               'video_path':first(d,'video_path','clip_path','file_path','filepath','path','file_name'),
               'query_entries':query_entries}


def read_annotation_json(path, root, max_json_mb):
    if path.stat().st_size > max_json_mb*1024*1024:
        return [], 'skipped-large-JSON'
    if path.suffix.lower() in ('.jsonl','.ndjson'):
        results=[]
        try:
            with path.open(encoding='utf-8-sig') as f:
                for line_no, line in enumerate(f,1):
                    if not line.strip(): continue
                    ob=json.loads(line)
                    results.extend(detect_rows(ob, parent_split=split_of(path,root)))
            return results, None
        except Exception as ex:
            return [], f'invalid-jsonl:{type(ex).__name__} line={line_no}: {ex}'
    d = read_root(path)
    if isinstance(d, Exception):
        return [], f'invalid-json:{type(d).__name__}: {d}'
    return list(detect_rows(d,parent_split=split_of(path,root))), None


def read_annotation_csv(path, root):
    try:
        with path.open('r',newline='',encoding='utf-8-sig') as f:
            r=csv.DictReader(f)
            names=set(r.fieldnames or [])
            if not names.intersection({'clip_uid','clip_id','clip_uuid'}) or not names.intersection({'query','question','text_query'}):
                return [],None
            grouped={}
            for row in r:
                uid=str(first(row,'clip_uid','clip_id','clip_uuid') or '').strip()
                if not uid: continue
                split=norm_split(first(row,'split','subset'),split_of(path,root))
                key=(uid,split)
                rec=grouped.setdefault(key,{'clip_uid':uid,'video_uid':str(first(row,'video_uid','video_id') or ''),
                  'split':split,'clip_start_sec':None,'clip_end_sec':None,
                  'video_start_sec':as_number(first(row,'video_start_sec','video_offset')),
                  'video_end_sec':None,'video_path':first(row,'video_path','path','file_path'),
                  'query_entries':[]})
                rec['query_entries'].append((row,first(row,'annotation_uid')))
            return list(grouped.values()),None
    except Exception as ex:
        return [],f'invalid-csv:{type(ex).__name__}: {ex}'


def probe(path, ffprobe, cv2=None, sample_decode=False, full_decode=False, ffmpeg=None):
    result={'path':str(path),'duration':None,'fps':None,'width':None,'height':None,'codec':None,
            'probe_status':'not_checked','sample_decode_status':'not_checked','full_decode_status':'not_checked','notes':''}
    if ffprobe:
        cmd=[ffprobe,'-v','error','-show_entries','format=duration:stream=index,codec_type,codec_name,width,height,avg_frame_rate,duration',
             '-of','json',str(path)]
        try:
            p=subprocess.run(cmd,capture_output=True,text=True,timeout=45)
            if p.returncode!=0:
                result['probe_status']='FAILED'
                result['notes']=p.stderr.strip()[:300]
            else:
                x=json.loads(p.stdout)
                vid=next((z for z in x.get('streams',[]) if z.get('codec_type')=='video'),None)
                if not vid:
                    result['probe_status']='FAILED:no-video-stream'
                else:
                    result['probe_status']='ok'
                    result['duration']=as_number(x.get('format',{}).get('duration')) or as_number(vid.get('duration'))
                    result['width']=vid.get('width')
                    result['height']=vid.get('height')
                    result['codec']=vid.get('codec_name')
                    s=str(vid.get('avg_frame_rate') or '0/1').split('/')
                    if len(s)==2 and as_number(s[1]): result['fps']=as_number(s[0])/as_number(s[1])
        except Exception as e:
            result['probe_status']='FAILED:'+type(e).__name__
            result['notes']=str(e)[:300]
    elif cv2:
        try:
            v=cv2.VideoCapture(str(path))
            if v.isOpened():
                fps=v.get(cv2.CAP_PROP_FPS) or 0
                n=v.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                result['duration']=n/fps if fps>0 else None
                result['fps']=fps or None
                result['width']=int(v.get(cv2.CAP_PROP_FRAME_WIDTH))
                result['height']=int(v.get(cv2.CAP_PROP_FRAME_HEIGHT))
                result['probe_status']='ok:opencv-fallback'
            else:
                result['probe_status']='FAILED:cannot-open'
            v.release()
        except Exception as e:
            result['probe_status']='FAILED:'+type(e).__name__
            result['notes']=str(e)[:300]
    if sample_decode:
        if not cv2:
            result['sample_decode_status']='unavailable:opencv-not-installed'
        else:
            try:
                v=cv2.VideoCapture(str(path))
                if not v.isOpened():
                    result['sample_decode_status']='FAILED:cannot-open'
                else:
                    dur=result['duration']
                    if dur is None:
                        fps=v.get(cv2.CAP_PROP_FPS) or 0
                        num=v.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                        dur=num/fps if fps>0 else 0
                    ts=[0,max(0,dur*.5),max(0,dur-2)] if dur and dur>4 else [0]
                    failures=[]
                    for t in ts:
                        v.set(cv2.CAP_PROP_POS_MSEC,t*1000)
                        ok,frame=v.read()
                        if not ok or frame is None or frame.size==0: failures.append(round(t,1))
                    result['sample_decode_status']='ok' if not failures else 'FAILED:'+','.join(map(str,failures))
                v.release()
            except Exception as e:
                result['sample_decode_status']='FAILED:'+type(e).__name__
    if full_decode:
        if not ffmpeg:
            result['full_decode_status']='unavailable:ffmpeg-not-installed'
        else:
            # Decode video stream and discard output; validates each frame at cost of reading the entire video.
            cmd=[ffmpeg,'-nostdin','-hide_banner','-loglevel','error','-xerror','-i',str(path),
                 '-map','0:v:0','-an','-f','null','-']
            try:
                r=subprocess.run(cmd,capture_output=True,text=True,timeout=3600)
                result['full_decode_status']='ok' if r.returncode==0 else 'FAILED'
                if r.returncode: result['notes']+=' | '+r.stderr[-500:]
            except Exception as e:
                result['full_decode_status']='FAILED:'+type(e).__name__
    return result


def save_csv(path, rows, columns):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        w.writeheader()
        for r in rows:
            x={k: json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,set,tuple)) else v for k,v in r.items()}
            w.writerow(x)


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def run(args):
    root=Path(args.root).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f'ERROR: Folder not accessible: {root}\nCheck that drive/path exists. No audit was performed.')
    out=Path(args.output).expanduser().resolve() if args.output else root.with_name(root.name+'_audit_report')
    if out==root or root in out.parents:
        raise SystemExit('ERROR: Output must be OUTSIDE dataset root to avoid modifying it or recursively scanning reports.')
    out.mkdir(parents=True,exist_ok=True)
    files=[]; errors=[]; exts=collections.Counter(); totals=collections.Counter(); bydir=collections.Counter()
    print('Scanning files recursively (read-only):',root,flush=True)
    def on_walk_error(e): errors.append({'path':str(e.filename),'error':str(e)})
    for base,dirs,names in os.walk(root, onerror=on_walk_error):
        for name in names:
            p=Path(base)/name
            try:
                st=p.stat()
            except OSError as e:
                errors.append({'path':str(p),'error':str(e)})
                continue
            ext=p.suffix.lower() or '(none)'
            exts[ext]+=1
            totals['size_bytes']+=st.st_size
            bydir[str(p.parent.relative_to(root))]+=1
            files.append({'path':str(p),'relative_path':str(p.relative_to(root)),'ext':ext,'bytes':st.st_size,
                          'split':split_of(p,root),'stem':p.stem,'is_video':ext in VIDEOS,'is_feature':ext in FEATURES})
    files.sort(key=lambda x:x['relative_path'].lower())
    video_files=[Path(x['path']) for x in files if x['is_video']]
    video_index=collections.defaultdict(list)
    video_rel_index={str(p.relative_to(root)).replace('\\','/').lower():p for p in video_files}
    for p in video_files: video_index[p.stem.lower()].append(p)
    duplicate_video_stems={k:v for k,v in video_index.items() if len(v)>1}
    annotations=[]; annotation_sources=[]; annotated_files=set()
    annotation_errors=[]
    for x in files:
        p=Path(x['path']); ext=x['ext']
        if ext not in JSONS|{'.csv'}: continue
        # Avoid loading large narrations / other bulky JSONs and mark them as skipped.
        try:
            rows,err=(read_annotation_csv(p,root) if ext=='.csv' else read_annotation_json(p,root,args.max_json_mb))
        except Exception as e:
            rows=[];err=f'parse-exception:{type(e).__name__}: {e}'
        if err:
            if err.startswith('skipped-large'):
                annotation_sources.append({'file':x['relative_path'],'status':'skipped_large_json','clips':0,'queries':0})
            else:
                annotation_errors.append({'file':x['relative_path'],'error':err})
            continue
        if not rows:
            continue
        annotated_files.add(str(p))
        nqueries=sum(len(r['query_entries']) for r in rows)
        annotation_sources.append({'file':x['relative_path'],'status':'parsed','clips':len(rows),'queries':nqueries})
        for row in rows:
            row['source_file']=x['relative_path']
            row['split']=norm_split(row['split'],split_of(p,root))
            annotations.append(row)
    missing_uid_rows=[{'source_file':a['source_file'],'video_uid':a['video_uid'],
                       'query_count':len(a['query_entries'])} for a in annotations if not a['clip_uid']]
    clip_records=collections.defaultdict(list)
    for a in annotations:
        if a['clip_uid']:
            clip_records[a['clip_uid'].lower()].append(a)
    all_clips=set(clip_records)
    media_records=[]
    ann_report=[]; query_report=[]; missing_ann=[]; no_annotation=[]; overlap=[]; problems=[]
    splits=collections.defaultdict(set); video_split=collections.defaultdict(set)
    for a in annotations:
        uid=a['clip_uid'].lower()
        if uid: splits[uid].add(a['split'])
        if a['video_uid']: video_split[a['video_uid'].lower()].add(a['split'])
    ann_id_splits=collections.defaultdict(set)
    for a in annotations:
        for _,ann_id in a['query_entries']:
            if ann_id: ann_id_splits[str(ann_id)].add(a['split'])
    for ann_id, s in ann_id_splits.items():
        real=s-{'unknown'}
        if len(real)>1: overlap.append({'type':'annotation_uid','uid':ann_id,'splits':','.join(sorted(real))})
    for uid, s in splits.items():
        real=s-{'unknown'}
        if len(real)>1: overlap.append({'type':'clip_uid','uid':uid,'splits':','.join(sorted(real))})
    for uid,s in video_split.items():
        real=s-{'unknown'}
        if len(real)>1: overlap.append({'type':'video_uid','uid':uid,'splits':','.join(sorted(real))})
    # Check individual clip annotations and their query windows.
    uids_ref={}
    for uid,rows in clip_records.items():
        exact=video_index.get(uid,[])
        vid_ids={r['video_uid'].lower() for r in rows if r['video_uid']}
        source_paths=sorted({p for v in vid_ids for p in video_index.get(v,[])},key=str)
        referenced_paths=[]
        for row in rows:
            if row.get('video_path'):
                name=str(row['video_path']).replace('\\','/').lower()
                direct=video_rel_index.get(name.lstrip('./'))
                if direct: referenced_paths.append(direct)
                else:
                    referenced_paths.extend(p for p in video_files if str(p).replace('\\','/').lower()==name or str(p).replace('\\','/').lower().endswith('/'+name))
        referenced_paths=sorted(set(referenced_paths),key=str)
        media_kind='canonical_clip' if exact else ('explicit_path' if referenced_paths else ('source_video_only' if source_paths else 'missing_media'))
        candidates=exact if exact else (referenced_paths if referenced_paths else source_paths)
        # Preferred exact clip ID; 'source_video_only' means trimming/offset handling is required.
        uids_ref[uid]={'matches':candidates,'kind':media_kind,'source_video_uids':sorted(vid_ids)}
        qry_count=0; null_queries=0; bad_times=0
        meta=rows[0]
        for row in rows:
            for q,ann_uid in row['query_entries']:
                qry_count+=1
                qtext=first(q,'query','question','text_query','text')
                if not isinstance(qtext,str) or not qtext.strip(): null_queries+=1
                s=as_number(first(q,'clip_start_sec','start_sec','start_time','start'))
                e=as_number(first(q,'clip_end_sec','end_sec','end_time','end'))
                # Handle flat CSV requiring 'timestamps' as serialized list.
                if s is None or e is None:
                    ts=q.get('timestamps') or q.get('timestamp')
                    if isinstance(ts,str):
                        try: ts=json.loads(ts)
                        except: ts=None
                    if isinstance(ts,(list,tuple)) and len(ts)>=2:
                        s=s if s is not None else as_number(ts[0])
                        e=e if e is not None else as_number(ts[1])
                issue=[]
                if s is None or e is None:
                    if row['split']!='test': issue.append('missing_query_time')
                else:
                    if s<0 or e<0 or e<s: issue.append('invalid_query_time')
                    elif e-s < .05: issue.append('near_zero_duration')
                    clip_dur = (row['clip_end_sec']-row['clip_start_sec'] if row['clip_end_sec'] is not None and row['clip_start_sec'] is not None else None)
                    if clip_dur is None and row['video_end_sec'] is not None and row['video_start_sec'] is not None:
                        clip_dur = row['video_end_sec']-row['video_start_sec']
                    if clip_dur is not None and e>clip_dur+0.25: issue.append('query_outside_clip_annotation_range')
                if not qtext and row['split']!='test': issue.append('missing_query_text')
                if issue: bad_times+=1
                query_report.append({'clip_uid':row['clip_uid'],'video_uid':row['video_uid'],'split':row['split'],
                   'query':qtext or '','query_start':s,'query_end':e,'annotation_uid':ann_uid or '',
                   'source_file':row['source_file'],'problems':';'.join(issue)})
        ann_report.append({'clip_uid':meta['clip_uid'],'video_uid':meta['video_uid'],
          'split':','.join(sorted({r['split'] for r in rows})), 'matching_video_type':media_kind,
          'matching_video_path':str(candidates[0]) if candidates else '',
          'number_of_matching_video_files':len(candidates), 'query_count':qry_count,
          'missing_query_text_count':null_queries,'queries_with_issues':bad_times,
          'expected_duration_sec':((meta['video_end_sec']-meta['video_start_sec']) if meta['video_end_sec'] is not None and meta['video_start_sec'] is not None else None),
          'sources':';'.join(sorted({r['source_file'] for r in rows}))})
        if media_kind=='missing_media': missing_ann.append({'clip_uid':meta['clip_uid'],'video_uid':meta['video_uid'],
                    'split':meta['split'],'reason':'no clip_uid.mp4 or video_uid.mp4 found'})
    if not annotations:
        errors.append({'path':str(root),'error':'NO recognizable NLQ annotation records found. Possibly a different prepared format, empty folder, or oversized JSON skipped.'})
    ffprobe=shutil.which('ffprobe'); ffmpeg=shutil.which('ffmpeg')
    cv2=None
    if args.sample_decode or not ffprobe:
        try: import cv2
        except ImportError: pass
    print(f'Found {len(files)} files, {len(video_files)} video files, {len(all_clips)} annotated NLQ clip IDs, {len(query_report)} NLQ queries.',flush=True)
    print('Checking ALL video metadata. This can take a while for large datasets.',flush=True)
    for i,p in enumerate(video_files,1):
        x=probe(p,ffprobe,cv2,args.sample_decode,args.full_decode,ffmpeg)
        x['relative_path']=str(p.relative_to(root))
        x['bytes']=p.stat().st_size
        x['id']=p.stem
        x['split']=split_of(p,root)
        x['annotated_clip_id_match']=p.stem.lower() in all_clips
        x['is_source_video_for_annotated_clip']=any(p.stem.lower() in ref['source_video_uids'] for ref in uids_ref.values())
        if not x['annotated_clip_id_match'] and not x['is_source_video_for_annotated_clip']:
            no_annotation.append({'video_path':x['relative_path'],'stem':p.stem,'note':'no NLQ clip UID or source video UID match; may be unrelated or unlabeled test media'})
        media_records.append(x)
        if i%100==0:print(f'  Probed {i}/{len(video_files)} videos',flush=True)
    media_by_path={m['path']:m for m in media_records}
    queries_by_clip=collections.defaultdict(list)
    for q in query_report:
        queries_by_clip[q['clip_uid'].lower()].append(q)
    for row in ann_report:
        uid=row['clip_uid'].lower(); ref=uids_ref[uid]
        candidates=ref['matches']
        if candidates:
            matched=media_by_path.get(str(candidates[0]))
            if matched:
                dur=matched['duration']; expected=row['expected_duration_sec']
                if dur is not None and expected is not None:
                    if ref['kind']=='canonical_clip' and abs(dur-expected)>args.duration_tolerance:
                        problems.append({'type':'clip_duration_mismatch','clip_uid':uid,
                           'source':matched['relative_path'],'detail':f'actual={dur:.2f}s expected={expected:.2f}s'})
                    if ref['kind']=='source_video_only':
                        e_candidates=[r['video_end_sec'] for r in clip_records[uid] if r['video_end_sec'] is not None]
                        if e_candidates and max(e_candidates)>dur+args.duration_tolerance:
                            problems.append({'type':'source_video_too_short','clip_uid':uid,
                             'source':matched['relative_path'],'detail':f'video_end={max(e_candidates):.2f}s actual_video={dur:.2f}s'})
                if dur is not None and ref['kind'] in ('canonical_clip','explicit_path'):
                    for q in queries_by_clip.get(uid,[]):
                        if q['query_end'] is not None and q['query_end']>dur+0.25:
                            q['problems'] += (';' if q['problems'] else '')+'query_outside_actual_media'
                if dur is None:
                    problems.append({'type':'unknown_video_duration','clip_uid':uid,'source':matched['relative_path'],'detail':matched['probe_status']})
    # Detect duplicate annotations with the same clip uid repeated in files (warnings; includes official copies).
    duplicate_annotation_clip_rows=[{'clip_uid':uid,'records':len(rows),'files':';'.join(sorted({r['source_file'] for r in rows}))}
      for uid,rows in clip_records.items() if len(rows)>1]
    # Source file includes all extensions; hashing optional and can be slow.
    hashed=[]
    if args.hash_videos:
        for i,p in enumerate(video_files,1):
            try: hashed.append({'path':str(p.relative_to(root)),'sha256':sha256(p)})
            except Exception as e: errors.append({'path':str(p),'error':'hash: '+str(e)})
            if i%100==0: print(f'  Hashed {i}/{len(video_files)} videos',flush=True)
    groups=collections.defaultdict(list)
    for r in hashed: groups[r['sha256']].append(r['path'])
    duplicate_hashes={h:p for h,p in groups.items() if len(p)>1}
    # Feature detection by ID: coverage optional, never interpreted as an NLQ annotation requirement.
    feature_files=[x for x in files if x['is_feature']]
    features_stems={x['stem'].lower() for x in feature_files}
    unmatched_features=[x for x in feature_files if x['stem'].lower() not in all_clips]
    # Presence scan for related benchmark material. A filename is evidence of presence,
    # not proof that its contents are complete, correctly labeled, or compatible.
    def resource_type(f):
        name=f['relative_path'].lower().replace('\\','/')
        stem=f['stem'].lower()
        if f['ext'] not in JSONS|{'.csv','.json.gz','.csv.gz'}: return None
        if stem.startswith('nlq') or '/nlq/' in name: return 'nlq'
        if stem.startswith('vq2d') or stem.startswith('vq_') or 'egotracks' in name or '/vq2d/' in name: return 'vq2d_or_egotracks'
        if stem.startswith('vq3d') or '/vq3d/' in name: return 'vq3d'
        if stem.startswith('moments') or stem.startswith('mq_') or '/moments/' in name or '/mq/' in name: return 'moment_queries'
        if 'fho' in stem or 'hand_object' in name or 'object_state_change' in name: return 'fho_or_object_state_change'
        if 'narration' in name: return 'narrations'
        if stem.startswith('av_') or '/av_' in name: return 'audio_visual_diarization'
        if stem in ('ego4d','manifest') or 'manifest' in stem: return 'dataset_manifest'
        return None
    related_sources=collections.defaultdict(list)
    for f in files:
        kind=resource_type(f)
        if kind: related_sources[kind].append(f['relative_path'])
    status_counts=collections.Counter(x['matching_video_type'] for x in ann_report)
    clips_with_media=sum(x['matching_video_type']!='missing_media' for x in ann_report)
    qissues=collections.Counter(issue for q in query_report for issue in q['problems'].split(';') if issue)
    medissues=collections.Counter()
    for m in media_records:
        if not m['probe_status'].startswith('ok'):medissues['cannot_probe']+=1
        if m['sample_decode_status'].startswith('FAILED'):medissues['failed_sample_decode']+=1
        if m['full_decode_status'].startswith('FAILED'):medissues['failed_full_decode']+=1
        if m['bytes']==0:medissues['zero_size_video']+=1
        if m['duration'] is not None and m['duration'] <=0:medissues['invalid_duration']+=1
    annotated_splits=collections.Counter()
    split_queries=collections.Counter()
    for c in ann_report:
        for spl in c['split'].split(','): annotated_splits[spl]+=1
    for q in query_report: split_queries[q['split']]+=1
    critical_query_issues={'invalid_query_time','query_outside_clip_annotation_range','missing_query_time','missing_query_text','query_outside_actual_media'}
    if not all_clips or missing_ann or medissues or overlap or problems or duplicate_video_stems or any(qissues[k] for k in critical_query_issues) or annotation_errors or missing_uid_rows or any(f['bytes']==0 for f in files):
        overall='INCOMPLETE_OR_ISSUES'
    elif status_counts['source_video_only'] or status_counts['explicit_path']:
        overall='CHECK_MEDIA_OFFSETS_AND_CUSTOM_PATHS'
    else:
        overall='BASIC_CHECKS_PASSED'
    summary={
      'created_at':datetime.now().isoformat(timespec='seconds'),'dataset_root':str(root),'report_dir':str(out),
      'overall_status': overall,
      'files':len(files),'zero_byte_files':sum(f['bytes']==0 for f in files),'total_gib':round(totals['size_bytes']/2**30,3),
      'video_files':len(video_files),'video_gib':round(sum(x['bytes'] for x in media_records)/2**30,3),
      'annotated_nlq_clip_uids':len(all_clips),'nlq_query_rows':len(query_report),
      'nlq_records_missing_clip_uid':len(missing_uid_rows),
      'annotated_by_split':dict(annotated_splits),'queries_by_split':dict(split_queries),
      'clip_media_match_status':dict(status_counts),'missing_media_clips':len(missing_ann),
      'annotated_clip_media_coverage_percent':round(100*clips_with_media/max(1,len(ann_report)),2),
      'exact_canonical_clip_coverage_percent':round(100*status_counts['canonical_clip']/max(1,len(ann_report)),2),
      'unmatched_video_files':len(no_annotation),'duplicate_video_filenames':len(duplicate_video_stems),
      'clip_or_video_split_leakage':len(overlap),'query_issues':dict(qissues),
      'media_issues':dict(medissues),'duration_inconsistencies':len(problems),
      'annotation_files_parsed':sum(s['status']=='parsed' for s in annotation_sources),
      'nlq_annotated_clips_without_queries':sum(1 for row in ann_report if row['query_count']==0),
      'image_files':sum(f['ext'] in IMAGES for f in files),
      'archive_files_not_opened':sum(f['ext'] in {'.zip','.rar','.7z','.tar','.gz','.tgz'} for f in files),
      'annotation_source_files':annotation_sources,'annotation_parse_errors':annotation_errors,
      'duplicate_annotation_clip_uids':len(duplicate_annotation_clip_rows),'feature_files':len(feature_files),
      'feature_stems_exact_matching_clip_uid':len(features_stems&all_clips),
      'feature_files_not_matching_clip_uid':len(unmatched_features),
      'related_dataset_resources_detected_by_filename':dict(related_sources),
      'file_extensions':dict(exts.most_common()),'largest_subfolders_by_file_count':bydir.most_common(30),
      'ffprobe_available':bool(ffprobe),'opencv_available':bool(cv2),
      'sample_decode_requested':args.sample_decode,'full_decode_requested':args.full_decode,
      'hash_videos_requested':args.hash_videos,'duplicate_sha256_video_groups':len(duplicate_hashes),
      'filesystem_walk_errors':errors,
      'notes':['Source video matching (video_uid) is NOT equivalent to a downloaded canonical clip (clip_uid): temporal offsets/trimming are required.',
               'A video without an NLQ annotation might be an unannotated test clip or a clip used for other tasks; classify separately, not as automatic corruption.',
               'NLQ does NOT supply exhaustive bounding-box tracks or object-instance labels; VQ/FHO/MQ data may be needed for object memory and events.',
               'Missing local feature files are not errors if your pipeline will extract embeddings on demand.',
               'Basic checks cannot establish that an annotation semantically matches visible video content; that requires manual review.',
               'For complete video corruption coverage, rerun with --full-decode (slow).']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    save_csv(out/'inventory_all_files.csv', files, ['relative_path','ext','bytes','split','stem','is_video','is_feature'])
    save_csv(out/'zero_byte_files.csv',[f for f in files if f['bytes']==0],['relative_path','ext','bytes','split','stem'])
    save_csv(out/'nlq_clip_coverage.csv',ann_report,['clip_uid','video_uid','split','matching_video_type','matching_video_path','number_of_matching_video_files','query_count','missing_query_text_count','queries_with_issues','expected_duration_sec','sources'])
    save_csv(out/'nlq_query_validation.csv',query_report,['clip_uid','video_uid','split','query','query_start','query_end','annotation_uid','source_file','problems'])
    save_csv(out/'video_integrity.csv', media_records,['relative_path','id','bytes','split','probe_status','duration','fps','width','height','codec','sample_decode_status','full_decode_status','annotated_clip_id_match','is_source_video_for_annotated_clip','notes'])
    save_csv(out/'nlq_missing_video.csv',missing_ann,['clip_uid','video_uid','split','reason'])
    save_csv(out/'videos_without_nlq_match.csv',no_annotation,['video_path','stem','note'])
    save_csv(out/'split_leakage.csv',overlap,['type','uid','splits'])
    save_csv(out/'duration_mismatches.csv',problems,['type','clip_uid','source','detail'])
    save_csv(out/'annotation_parse_errors.csv',annotation_errors,['file','error'])
    save_csv(out/'annotation_records_missing_clip_uid.csv',missing_uid_rows,['source_file','video_uid','query_count'])
    save_csv(out/'annotation_duplicate_clip_rows.csv',duplicate_annotation_clip_rows,['clip_uid','records','files'])
    save_csv(out/'duplicate_video_filenames.csv',[{'stem':k,'paths':';'.join(str(p.relative_to(root)) for p in ps)} for k,ps in duplicate_video_stems.items()],['stem','paths'])
    if hashed:
        save_csv(out/'video_sha256.csv',hashed,['path','sha256'])
    def md_list(key, collection, col, n=15):
        vals=list(collection)[:n]
        return ('\n'.join(f'- `{v.get(col,"?")}`' for v in vals) or '- None found')
    report=f'''# Ego4D NLQ dataset audit\n\nGenerated: {summary['created_at']}  \nDataset: `{root}`  \n\n## Quick summary\n\n| Check | Result |\n|---|---:|\n| Files | {summary['files']:,} |
| Zero-byte files (any type) | {summary['zero_byte_files']:,} |\n| Disk usage (GiB) | {summary['total_gib']} |\n| Video files | {summary['video_files']:,} |\n| NLQ annotated unique clip IDs | {summary['annotated_nlq_clip_uids']:,} |\n| NLQ language query rows | {summary['nlq_query_rows']:,} |
| NLQ records missing clip_uid | {len(missing_uid_rows):,} |
| Annotated clips with no query rows | {summary['nlq_annotated_clips_without_queries']:,} |\n| Annotated clips matched to canonical clip file | {status_counts['canonical_clip']:,} |\n| Annotated clips matched only to source video | {status_counts['source_video_only']:,} |
| Annotated clips with some media match (%) | {summary['annotated_clip_media_coverage_percent']}% |
| Annotated clips with exact canonical clip file (%) | {summary['exact_canonical_clip_coverage_percent']}% |\n| Annotated clips missing both media matches | {status_counts['missing_media']:,} |\n| Video files without any NLQ match | {len(no_annotation):,} |\n| Split-leakage entries | {len(overlap):,} |\n| Media integrity warnings | {sum(medissues.values()):,} |\n| Duration mismatch warnings | {len(problems):,} |\n| NLQ annotation files parsed | {summary['annotation_files_parsed']:,} |\n\nOverall automated status: **{summary['overall_status']}**. Basic checks passing is not proof of semantic correctness.\n\n## Coverage explanation\n\n- `canonical_clip`: file stem matches the annotation `clip_uid`; this is the strongest one-to-one filename match.\n- `explicit_path`: annotation supplies a real video path rather than a standard UID filename; check whether it represents a canonical clip or original source.
- `source_video_only`: a media file exists for `video_uid`, but **not** the canonical `clip_uid`; slicing via the annotation's `video_start_sec`/`video_end_sec` is required.\n- `missing_media`: no matching clip UID or source video UID; check `nlq_missing_video.csv`.\n- `videos_without_nlq_match`: may be extra clips, non-NLQ data, or unlabeled test videos, not necessarily a dataset error.\n\n## Train/val/test\n\nAnnotated clips: `{dict(annotated_splits)}`  \nQuery records: `{dict(split_queries)}`  \nClip or source-video UID crossing splits: **{len(overlap)}**.\n\n## Query annotation warnings\n\n`{dict(qissues)}`\n\nNear-zero-duration windows are reported separately: Ego4D's original NLQ benchmark notes that some older annotations had such windows. Inspect their release/version before editing labels.\n\n## Video integrity\n\n`{dict(medissues)}`\n\nffprobe installed: **{bool(ffprobe)}**; OpenCV imported: **{bool(cv2)}**; sample frame decode requested: **{args.sample_decode}**; full video decode requested: **{args.full_decode}**.\n\nImportant: opening a file and checking its metadata does not guarantee every frame decodes successfully. Run with `--full-decode` for that stronger check.\n\n## Missing annotation-to-video links (first 15)\n\n{md_list('missing',missing_ann,'clip_uid')}\n\n## Video files without NLQ matching IDs (first 15)\n\n{md_list('extras',no_annotation,'video_path')}\n\n## Related annotation resource files (filename-only detection)\n\n`{json.dumps(dict(related_sources), indent=2)}`\n\nFilename presence does not guarantee annotation schema or video matching.\n\n## Data needed for the Visual Memory application\n\n- **NLQ**: language questions and corresponding temporal intervals; trains and evaluates natural-language temporal localization.\n- **Canonical clips**: required to run visual inference; one exact `clip_uid` match per annotated clip is ideal.\n- **VQ2D / EgoTracks**: query-object crops and response tracks, needed to benchmark persistent object matching and last-seen behavior.\n- **MQ and/or FHO**: preferred labeled events / hand-object interaction data for supervised event recognition.\n- **Narrations**: optional but highly useful as timestamped weak semantic labels; often indexed by source `video_uid`, not `clip_uid`.\n- **Embeddings/features**: optional generated artifacts, not obligatory downloads.\n\n## Important limitations\n\n- A file named after a UID does not prove it contains the correct footage. Spot-check representative annotated windows visually.\n- If prepared data uses custom JSON formats, check `annotation_files_parsed` and `annotation_parse_errors.csv`; the audit recognizes official Ego4D and common flat JSON/JSONL/CSV schemas.\n- Any JSON larger than {args.max_json_mb} MiB is skipped to avoid loading multi-GB narration archives into RAM.\n- Archives (.zip/.7z/.rar/.tar/.gz) are inventoried but their contents are NOT audited until extracted.\n- The output folder is a sibling of the dataset and the script does not modify source files.\n\n## All detailed audit files\n\n`inventory_all_files.csv`, `zero_byte_files.csv`, `nlq_clip_coverage.csv`, `nlq_query_validation.csv`, `video_integrity.csv`, `nlq_missing_video.csv`, `videos_without_nlq_match.csv`, `split_leakage.csv`, `duration_mismatches.csv`, `annotation_duplicate_clip_rows.csv`, `duplicate_video_filenames.csv`, `annotation_parse_errors.csv`, `annotation_records_missing_clip_uid.csv`, `summary.json`.\n'''
    (out/'AUDIT_REPORT.md').write_text(report,encoding='utf-8')
    # A compact ZIP makes it easier to share the complete diagnostic report.
    # Video files and original annotation JSON are NEVER included.
    bundle=out/'VIM_AUDIT_REPORTS.zip'
    with zipfile.ZipFile(bundle, mode='w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(out.iterdir()):
            if fp.is_file() and fp != bundle and fp.suffix.lower() in ('.json','.md','.csv'):
                zf.write(fp, arcname=fp.name)
    print('\n=== AUDIT SUMMARY ===')
    for k in ['overall_status','files','video_files','annotated_nlq_clip_uids','nlq_query_rows','clip_media_match_status','missing_media_clips','unmatched_video_files','clip_or_video_split_leakage','query_issues','media_issues','duration_inconsistencies']:
        print(f'  {k}: {summary[k]}')
    print('\nDetailed reports saved outside the dataset:',out)
    print('Open AUDIT_REPORT.md first. Share VIM_AUDIT_REPORTS.zip for an exact diagnosis.')


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root',default=r'C:\Users\kusha\OneDrive\Documents\Dataset_NLQ_Prepared',help='Dataset folder')
    ap.add_argument('--output',help='Report folder OUTSIDE dataset (default: sibling <dataset>_audit_report)')
    ap.add_argument('--sample-decode',action='store_true',help='Attempt to decode first, middle, and near-end frame of EVERY video using cv2')
    ap.add_argument('--full-decode',action='store_true',help='Decode EVERY frame of EVERY video with ffmpeg; can be very slow')
    ap.add_argument('--hash-videos',action='store_true',help='SHA256 every video to detect byte-identical duplicates; slow disk reads')
    ap.add_argument('--max-json-mb',type=int,default=200,help='Ignore JSON larger than this many MiB (narrations often huge); default 200')
    ap.add_argument('--duration-tolerance',type=float,default=3.,help='Max seconds difference for duration validation, default 3s')
    args=ap.parse_args()
    run(args)

if __name__=='__main__':
    main()
