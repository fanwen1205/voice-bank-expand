"""本地只读进度网页；按已知音色ID提供音频，不开放任意文件路径。"""
import argparse
import gzip
import hashlib
import hmac
import io
import json
import math
import mimetypes
import re
import threading
import time
import wave
from functools import lru_cache
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import parse_qs,unquote,urlsplit

from pipeline.src.shared.common import local_project_path, read_jsonl
from dashboard.snapshot import AUDIO_BATCHES,CASTBOX_RUNS,JA_SCREENING,COMMON_VOICE_JA_ID,SPANISH_YODAS_BATCHES,ROOT,WEB,_common_voice_ja,_ja_50000h,_dataset,_duplexchat,_spanish_yodas,measured_release_policy,rules,s12_catalog_bytes,snapshot,stage_progress,yodas_formal_pair_directory
from dashboard.auditions import CACHE as LISTENING_CACHE, audition_run, catalog
from dashboard.random_auditions import EmptyGroup, draw, resolve_draw
from dashboard.ranked_auditions import METRICS as QUALITY_METRICS, ranking, ranked_sample, stage_groups
from dashboard.s11_progress import scored_sentences, sentence_audio
from .japanese_audio import workspace_file, workspace_path
from dashboard.genshin_gaps import current_genshin_gaps
from dashboard.snapshot import SPANISH_YODAS_0201_ID,OPENSLR_ES_ID,SPANISH_STAGE_BATCHES,JA_FINAL_LISTENING

CACHE={};LOCK=threading.Lock()
REVIEW_KEY=ROOT/'pipeline/dashboard_site/.local/common-voice-review.key'
REVIEW_COOKIE='__Host-cv-ja-review'
REVIEW_LIFETIME=30*24*60*60
JAPANESE_EVALUATIONS=('ja-50000h','genshin-ja','duplexchat-ja',COMMON_VOICE_JA_ID)


def get_snapshot(*, review=False):
    with LOCK:
        if time.monotonic()-CACHE.get('at',0)>5 or 'data' not in CACHE:
            full=snapshot(live=True,review=True)
            languages=[]
            for language in full['languages']:
                datasets=[dict(dataset,voices=[],delivery=None,listening_available=False) if dataset.get('private_review')
                          else dataset for dataset in language['datasets']]
                languages.append(dict(language,datasets=datasets))
            CACHE.update(at=time.monotonic(),data=dict(full,languages=languages),review_data=full)
        return CACHE['review_data' if review else 'data']


def review_signature(message):
    try:
        key=REVIEW_KEY.read_bytes().strip()
    except FileNotFoundError:
        return None
    if not re.fullmatch(rb'[0-9a-f]{64}',key):
        return None
    return hmac.digest(key,message.encode('ascii'),'sha256').hex()


def has_review_cookie(headers):
    for part in headers.get('Cookie','').split(';'):
        name,_,value=part.strip().partition('=')
        if name!=REVIEW_COOKIE:
            continue
        match=re.fullmatch(r'([0-9]{1,12})\.([0-9a-f]{64})',value)
        if not match or not time.time()<int(match[1])<=time.time()+REVIEW_LIFETIME+1:
            return False
        signature=review_signature('session:'+match[1])
        return bool(signature and hmac.compare_digest(signature,match[2]))
    return False


@lru_cache(maxsize=1)
def original_genshin():
    batch='genshin-ja-ovrl35'
    definitions=rules()
    dataset=_dataset(batch,'Genshin',AUDIO_BATCHES[batch],definitions,live=True)
    dataset.update(work_directory='japanese/Genshin',stage_progress=stage_progress(dataset,definitions,'ja'))
    return dataset


def select_stage(batch, stage_id, *, saved_audio=False):
    if batch=='genshin-ja-ovrl35' or (saved_audio and batch=='genshin-ja' and stage_id=='s10'):
        datasets=[original_genshin()]
    elif batch in (COMMON_VOICE_JA_ID,'ja-50000h'):
        definitions=rules()
        dataset=_ja_50000h(definitions,live=True) if batch=='ja-50000h' else _common_voice_ja(definitions)
        if dataset is None:return None
        dataset.update(work_directory=str(AUDIO_BATCHES[batch].relative_to(ROOT/'work')),
                       stage_progress=stage_progress(dataset,definitions,'ja'))
        datasets=[dataset]
    elif batch in (*JAPANESE_EVALUATIONS,'genshin-ja-ovrl30'):
        target='duplexchat-ja' if batch=='duplexchat-ja' else 'genshin-ja'
        base=AUDIO_BATCHES[target]
        definitions=rules()
        if target=='duplexchat-ja':
            dataset=_duplexchat(definitions,live=True)
        else:
            path=base/'active_screening.json'
            active=json.loads(path.read_bytes()) if path.is_file() else None
            dataset=_dataset(target,'Genshin',base,definitions,live=True,active=active)
        dataset.update(work_directory=str(base.relative_to(ROOT/'work')),
                       stage_progress=stage_progress(dataset,definitions,'ja'))
        datasets=[dataset]
    elif batch=='yodas3-es':
        base = AUDIO_BATCHES[batch]
        definitions = rules()
        dataset = _spanish_yodas(batch, definitions, live=True)
        dataset.update(work_directory=str(base.relative_to(ROOT/'work')),
                       stage_progress=stage_progress(dataset,definitions,'es'))
        datasets=[dataset]
    else:
        datasets=[dataset for lang in get_snapshot()['languages'] for dataset in lang['datasets'] if dataset['id']==batch]
    for dataset in datasets:
        for stage in dataset['stage_progress']:
            if stage['id']!=stage_id:
                continue
            if batch in SPANISH_STAGE_BATCHES:
                if stage.get('status') in ('pending','skipped','no_input'):
                    return None
                if stage_id in ('s0','s12'):
                    # Source recordings and annotated references each have one population.
                    name='manifest.jsonl' if stage_id=='s0' else 'results.jsonl'
                    stage=dict(stage,mode='samples',sample_file=name,passed=stage['processed'],rejected=0,review=0)
                elif stage_id=='s5' and stage.get('pending_proposals'):
                    stage=dict(stage,review=stage['pending_proposals'])
            if stage.get('status')=='historical_partial':
                return None
            if (batch in (*JAPANESE_EVALUATIONS,'genshin-ja-ovrl30','genshin-ja-ovrl35')
                    and stage_id=='s5' and stage.get('pending_proposals')):
                stage=dict(stage,review=stage['pending_proposals'])
            if dataset['id']=='genshin-ja' and stage['directory'].startswith('screening_runs/ovrl30/'):
                return dict(dataset,id='genshin-ja-ovrl30'),stage
            if batch=='genshin-ja-ovrl30':
                return None
            return dataset,stage


def resolve_reference_audio(batch_id,voice_id):
    """仅接受已知批次清单中的音色，并限制在该批次参考音频目录。"""
    base=AUDIO_BATCHES.get(batch_id)
    if base is None:return None
    if batch_id=='genshin-ja':
        current=resolve_reference_audio('genshin-ja-ovrl30',voice_id)
        return current or resolve_reference_audio('genshin-ja-ovrl35',voice_id)
    if batch_id in ('ja-50000h','duplexchat-ja','genshin-ja-ovrl35','genshin-ja-ovrl30',COMMON_VOICE_JA_ID):
        selection=select_stage(batch_id,'reference',saved_audio=True)
        if selection is None or selection[1].get('total') is None:
            return None
        try:
            directory=workspace_path(base/selection[1]['directory'],base)
        except FileNotFoundError:
            return None
        manifests=[directory/'passed.jsonl',directory/'rejected.jsonl']
        roots=[directory/'references']
    else:
        manifests=[base/'s10_reference_duration/results.jsonl']
        roots=[base/directory/'references'
               for directory in ('s11_clone','s10_reference_assembly','s10_reference_duration')]
    allowed={row['voice_id']:row
             for manifest in manifests if manifest.is_file() for row in read_jsonl(manifest)
             if row.get('reference_audio_path')}
    row=allowed.get(voice_id)
    if row is None:return None
    file=local_project_path(row['reference_audio_path'])
    if file.suffix!='.wav':return None
    try:
        file=workspace_file(file,ROOT.parent)
        return (file,row) if any(file.is_relative_to(workspace_path(root,base)) for root in roots) else None
    except FileNotFoundError:
        return None


def resolve_audio_path(batch_id, voice_id):
    if batch_id in JA_FINAL_LISTENING:
        # Castbox batches share a directory. Only look up the requested batch's approved IDs.
        dataset=next((d for lang in get_snapshot(review=True)['languages'] if lang['code']=='ja'
                      for d in lang['datasets'] if d['id']==batch_id),None)
        if not dataset or not any(v['id']==voice_id for v in dataset['voices']):
            return None
        directory=ROOT/'final/japanese'/JA_FINAL_LISTENING[batch_id]/'audio'
        path=directory/(voice_id+'.wav')
        if path.resolve()!=path or not path.is_file():
            return None
        return path
    reference = resolve_reference_audio(batch_id, voice_id)
    return reference[0] if reference else None


def resolve_reference_part(voice_id, part_number):
    """从成品参考音频按清单读取一段，保留原有采样值。"""
    reference = resolve_reference_audio(COMMON_VOICE_JA_ID, voice_id)
    if reference is None:
        return None
    file, row = reference
    parts = row.get('selected_segments') or ()
    if not 1 <= part_number <= len(parts):
        return None
    part = parts[part_number - 1]
    try:
        with wave.open(str(file), 'rb') as source:
            params = source.getparams()
            start = round(part['reference_start_s'] * params.framerate)
            stop = round(part['reference_end_s'] * params.framerate)
            if not 0 <= start < stop <= params.nframes:
                return None
            source.setpos(start)
            pcm = source.readframes(stop - start)
    except (FileNotFoundError, EOFError, wave.Error):
        return None
    if len(pcm) != (stop - start) * params.nchannels * params.sampwidth:
        return None
    checksum = part.get('pcm16_sha256')
    if checksum and hashlib.sha256(pcm).hexdigest() != checksum:
        return None
    output = io.BytesIO()
    with wave.open(output, 'wb') as clip:
        clip.setparams(params)
        clip.writeframes(pcm)
    return output.getvalue()


class Handler(BaseHTTPRequestHandler):
    def serve_sentences(self,batch,query):
        params=parse_qs(query,keep_blank_values=True)
        if set(params)!={'voice'} or len(params['voice'])!=1 or not re.fullmatch(r'[a-zA-Z0-9_]+',params['voice'][0]):
            return self.send('{}',status=400)
        voice=params['voice'][0]
        directory,rows=scored_sentences(AUDIO_BATCHES[batch],voice)
        if not rows:return self.send('{}',status=404)
        clips=[]
        for utt,row in sorted(rows.items()):
            audio=f'/api/audio/{batch}/s11_{voice}__{utt}' if sentence_audio(directory,row) else None
            clips.append(dict(utt_id=utt,target_text=row['target_text'],asr_text=row['asr_text'],
                              errors=row['substitutions']+row['deletions']+row['insertions'],
                              reference_units=row['reference_units'],cer=row['error_rate'],
                              passed=row['intelligibility_pass'],audio=audio))
        return self.send(json.dumps(dict(voice_id=voice,clips=clips),ensure_ascii=False,allow_nan=False),compress=True)

    def serve_delivery(self,batch,asset):
        data=get_snapshot(review=has_review_cookie(self.headers))
        delivery=next((dataset.get('delivery') for language in data['languages'] for dataset in language['datasets']
                       if dataset['id']==batch),None)
        if not delivery:
            return self.send('{}',status=404)
        directory=ROOT/delivery['directory']
        transcript=delivery.get('transcript_file')
        if asset=='音色清单.csv' or asset==(transcript or 'message.txt'):
            file=directory/asset
        else:
            file=next((directory/voice['wave'] for voice in delivery['voices']
                       if asset==voice['wave'] or (not transcript and asset==f"audio/{voice['voice_id']}.txt")),None)
            if file is None:
                return self.send('{}',status=404)
            if asset.endswith('.txt'):
                file=file.with_suffix('.txt')
        if not file.resolve().is_relative_to(directory.resolve()) or not file.is_file():
            return self.send('{}',status=404)
        if file.suffix=='.wav':
            return self.send_wav(file)
        mime='text/csv' if file.suffix=='.csv' else 'text/plain'
        return self.send(file.read_bytes(),mime+'; charset=utf-8')

    def begin_review(self,authorization):
        invitation=review_signature('invitation:'+COMMON_VOICE_JA_ID)
        if not invitation or not hmac.compare_digest(authorization.encode(),('Bearer '+invitation).encode()):
            return self.send('{}',status=401)
        expires=str(int(time.time())+REVIEW_LIFETIME)
        signature=review_signature('session:'+expires)
        if signature is None:
            return self.send('{}',status=401)
        self.send_response(204)
        self.send_header('Cache-Control','private, no-store')
        self.send_header('Set-Cookie',f'{REVIEW_COOKIE}={expires}.{signature}; Path=/; Max-Age={REVIEW_LIFETIME}; Secure; HttpOnly; SameSite=Lax')
        self.end_headers()

    def send(self,body,mime='application/json; charset=utf-8',status=200,*,compress=False,download_name=None):
        if isinstance(body,str):body=body.encode()
        encodings=self.headers.get('Accept-Encoding','').lower().split(',')
        use_gzip=compress and any(value.strip()=='gzip' for value in encodings)
        if use_gzip:body=gzip.compress(body,compresslevel=6,mtime=0)
        self.send_response(status);self.send_header('Content-Type',mime)
        if download_name:self.send_header('Content-Disposition',f'attachment; filename="{download_name}"')
        private_audio=getattr(self,'private_audio',False)
        vary=['Accept-Encoding'] if compress else []
        if private_audio:vary.extend(('Cookie','Authorization'))
        if vary:self.send_header('Vary',', '.join(vary))
        if use_gzip:self.send_header('Content-Encoding','gzip')
        self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','private, no-store' if private_audio else 'no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        # VS Code Simple Browser embeds this loopback-only dashboard in a webview.
        # Restricting frame ancestors to 'self' blocks the document before its JS loads.
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; media-src 'self' blob:; connect-src 'self'")
        self.end_headers()
        if self.command!='HEAD':self.wfile.write(body)

    def do_HEAD(self):self.do_GET()

    def send_wav(self,file):
        in_memory=isinstance(file,bytes)
        if not in_memory and (file is None or not file.is_file()):
            return self.send('{}',status=404)
        size=len(file) if in_memory else file.stat().st_size
        start=0;end=size-1;status=200
        header=self.headers.get('Range')
        if header:
            m=re.fullmatch(r'bytes=(\d*)-(\d*)',header)
            if not m or not any(m.groups()):return self.send('{}',status=416)
            if m[1]:start=int(m[1]);end=min(int(m[2]) if m[2] else end,end)
            else:start=max(0,size-int(m[2]))
            if start>end or start>=size:return self.send('{}',status=416)
            status=206
        self.send_response(status);self.send_header('Content-Type','audio/wav')
        if getattr(self,'private_audio',False):
            self.send_header('Cache-Control','private, no-store')
        self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end-start+1))
        self.send_header('X-Content-Type-Options','nosniff')
        if status==206:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.end_headers()
        if self.command!='HEAD':
            if in_memory:
                return self.wfile.write(memoryview(file)[start:end+1])
            with file.open('rb') as stream:
                stream.seek(start);remaining=end-start+1
                while remaining:
                    chunk=stream.read(min(65536,remaining))
                    if not chunk:break
                    self.wfile.write(chunk);remaining-=len(chunk)

    def do_GET(self):
        request=urlsplit(self.path)
        path=unquote(request.path)
        self.private_audio=False
        try:
            if get_snapshot().get('portable'):
                if path in ('/', '/index.html'):
                    return self.send((WEB / 'portable.html').read_bytes(), 'text/html; charset=utf-8')
                if path in ('/portable.js', '/portable.css'):
                    mime = 'text/javascript' if path.endswith('.js') else 'text/css'
                    return self.send((WEB / path[1:]).read_bytes(), mime + '; charset=utf-8')
                if path != '/api/snapshot':
                    return self.send('{}', status=404)
            if path in ('/','/index.html','/app.js','/style.css','/noto-sans-sc.ttf','/FONT_LICENSE.txt'):
                file='index.html' if path=='/' else path[1:]
                return self.send((WEB/file).read_bytes(),(mimetypes.guess_type(file)[0] or 'application/octet-stream')+('; charset=utf-8' if file.endswith(('.html','.js','.css','.txt')) else ''))
            if path=='/api/snapshot':
                self.private_audio=True
                return self.send(json.dumps(get_snapshot(review=has_review_cookie(self.headers)),ensure_ascii=False,allow_nan=False,separators=(',',':')),compress=True)
            annotation_route=re.fullmatch(r'/api/s12/([a-z0-9-]+)/annotations\.csv',path)
            if annotation_route and annotation_route[1] in SPANISH_YODAS_BATCHES:
                for language in get_snapshot()['languages']:
                    for dataset in language['datasets']:
                        if dataset['id']==annotation_route[1] and dataset.get('s12_catalog'):
                            stage=next(s for s in dataset['stages'] if s['id']=='s12')
                            body=s12_catalog_bytes(AUDIO_BATCHES[dataset['id']]/stage['directory'],dataset['s12_catalog']['sha256'])
                            if body is not None:
                                return self.send(body,'text/csv; charset=utf-8')
                return self.send('{}',status=404)
            pair_route=re.fullmatch(r'/api/s10-pairs/([a-z0-9-]+)(?:/([0-9a-f]{64})\.wav)?',path)
            if pair_route and pair_route[1] in SPANISH_YODAS_BATCHES:
                base=AUDIO_BATCHES[pair_route[1]]
                folder=yodas_formal_pair_directory(base)
                summary=base/'s10_consistency/summary.json'
                if not folder or not summary.is_file():return self.send('{}',status=404)
                manifest=folder/'catalog.json'
                if not manifest.is_file():return self.send('{}',status=404)
                body=manifest.read_bytes()
                catalog_data=json.loads(body)
                threshold=json.loads(summary.read_bytes()).get('config',{}).get('threshold')
                if threshold is None or catalog_data.get('threshold')!=threshold or not catalog_data.get('examples'):
                    return self.send('{}',status=404)
                if pair_route[2] is None:
                    public={k:catalog_data[k] for k in ('pair_count','raw_pass_count','eligible_pair_count','threshold')}
                    public['examples']=[]
                    for n,pair in enumerate(catalog_data['examples'],1):
                        clips=[dict(id=f'片段 {i}', **{k:c[k] for k in ('internal_min','wav_sha256','start_s','end_s')})
                               for i,c in enumerate(pair['clips'],1)]
                        public['examples'].append(dict(label=f'片段对 {n}',cross_min=pair['cross_min'],
                                                       eligible_pair=pair['eligible_pair'],clips=clips))
                    return self.send(json.dumps(public,ensure_ascii=False),compress=True)
                published={clip['wav_sha256'] for pair in catalog_data['examples'] for clip in pair['clips']}
                if pair_route[2] not in published:return self.send('{}',status=404)
                return self.send_wav(folder/(pair_route[2]+'.wav'))
            audio_batch = re.match(r'/api/(?:delivery|stage-examples|stage-ranked|stage-random|random-audio|stage-audio|audio)/([^/]+)(?:/|$)', path)
            if audio_batch and audio_batch[1] in (SPANISH_YODAS_0201_ID,OPENSLR_ES_ID) and path.startswith(('/api/delivery/','/api/audio/')):
                return self.send('{}',status=404)
            final_audio=bool(audio_batch and audio_batch[1] in JA_FINAL_LISTENING and path.startswith('/api/audio/'))
            if audio_batch and audio_batch[1] in (*CASTBOX_RUNS,*JA_SCREENING) and not final_audio:
                return self.send('{}',status=404)
            self.private_audio=final_audio or bool(audio_batch and audio_batch[1] in (*JAPANESE_EVALUATIONS,'genshin-ja-ovrl30','genshin-ja-ovrl35'))
            scores_only=False
            if self.private_audio:
                score_list=path==f'/api/stage-examples/{COMMON_VOICE_JA_ID}/s4'
                if score_list and self.headers.get('Authorization'):
                    return self.begin_review(self.headers['Authorization'])
                if not has_review_cookie(self.headers):
                    scores_only=score_list or path in (
                        f'/api/stage-ranked/{COMMON_VOICE_JA_ID}/s4/passed',
                        f'/api/stage-ranked/{COMMON_VOICE_JA_ID}/s4/rejected')
                    if not scores_only:return self.send('{}',status=401)
                    if score_list and request.query:return self.send('{}',status=400)
            match=re.fullmatch(r'/api/delivery/([a-z0-9-]+)/(音色清单\.csv|转写\.txt|message\.txt|audio/[^/]+\.(?:txt|wav))',path)
            if match:
                return self.serve_delivery(*match.groups())
            match=re.fullmatch(r'/api/stage-examples/([a-z0-9-]+)/(s\d+|reference)',path)
            if match:
                if match.groups()==('genshin-ja','s1') and parse_qs(request.query)=={'missing_sources':['csv']}:
                    try:
                        report=current_genshin_gaps()
                    except FileNotFoundError:
                        return self.send('{}',status=404)
                    return self.send(report,'text/csv; charset=utf-8',compress=True,download_name='genshin-ja-audio-gaps.csv')
                if match[1] in JAPANESE_EVALUATIONS and match[2]=='s11' and request.query:
                    return self.serve_sentences(match[1],request.query)
                selection=select_stage(*match.groups())
                if selection is None:return self.send('{}',status=404)
                groups=stage_groups(*selection,scores_only=scores_only)
                return self.send(json.dumps(groups,ensure_ascii=False,allow_nan=False))
            match=re.fullmatch(r'/api/stage-ranked/([a-z0-9-]+)/(s4)/(passed|rejected)',path)
            if match:
                batch,stage_id,tag=match.groups()
                selection=select_stage(batch,stage_id)
                if selection is None:return self.send('{}',status=404)
                try:
                    params=parse_qs(request.query,keep_blank_values=True,strict_parsing=True,max_num_fields=2)
                    if any(len(values)!=1 for values in params.values()):
                        raise ValueError('invalid parameter')
                    metric=params.pop('metric',['ovrl'])[0]
                    if metric not in QUALITY_METRICS:
                        raise ValueError('unknown metric')
                    if set(params)=={'rank'} and re.fullmatch(r'[1-9][0-9]{0,11}',params['rank'][0]):
                        position=dict(rank=int(params['rank'][0]))
                    elif set(params)=={'score'} or (set(params)=={'ovrl'} and metric=='ovrl'):
                        score=float(next(iter(params.values()))[0])
                        if not math.isfinite(score):
                            raise ValueError('invalid score')
                        position=dict(score=score)
                    else:
                        raise ValueError('invalid position')
                except (ValueError,OverflowError):
                    return self.send('{}',status=400)
                item=ranked_sample(*selection,ranking(*selection,tag,metric),scores_only=scores_only,**position)
                return self.send(json.dumps(item,ensure_ascii=False,allow_nan=False))
            match=re.fullmatch(r'/api/stage-random/([a-z0-9-]+)/(s\d+|reference)/(passed|rejected|review)',path)
            if match:
                batch,stage_id,tag=match.groups()
                selection=select_stage(batch,stage_id)
                if selection is None:return self.send('{}',status=404)
                try:
                    params=parse_qs(request.query,max_num_fields=32)
                except ValueError:
                    return self.send('{}',status=400)
                item=draw(*selection,tag,params.get('current',[''])[0],params.get('exclude',[]))
                return self.send(json.dumps(item,ensure_ascii=False,allow_nan=False))
            match=re.fullmatch(r'/api/random-audio/([a-z0-9-]+)/(s\d+|reference)/(passed|rejected|review)/(\d{1,12})/([0-9a-f]{24})\.wav',path)
            if match:
                batch,stage_id,tag,index,token=match.groups()
                selection=select_stage(batch,stage_id,saved_audio=True)
                if selection is None:return self.send('{}',status=404)
                return self.send_wav(resolve_draw(path,*selection,tag,int(index),token))
            match=re.fullmatch(r'/api/stage-audio/([a-z0-9-]+)/(s\d+|reference)/([0-9a-f]{16})/((?:passed|rejected|review)-\d+\.wav)',path)
            if match:
                batch,stage_id,version,filename=match.groups()
                run=audition_run(batch,stage_id)
                if stage_id in ('s7','s8') and not run:
                    selection=select_stage(batch,stage_id)
                    if selection and measured_release_policy(selection[1]):
                        group=catalog(*selection).get(filename.split('-')[0],{})
                        if not any(item['audio']==path for item in group.get('items',[])):
                            return self.send('{}',status=404)
                return self.send_wav(LISTENING_CACHE/batch/stage_id/run/version/filename)
            if path.startswith('/api/audio/'):
                match=re.fullmatch(r'/api/audio/(?:([a-z0-9-]+)/)?([a-zA-Z0-9_]+)(?:/parts/([1-9][0-9]{0,5}))?',path)
                if not match:return self.send('{}',status=404)
                batch,voice_id,part=match.groups()
                if part:
                    if batch!=COMMON_VOICE_JA_ID:return self.send('{}',status=404)
                    return self.send_wav(resolve_reference_part(voice_id,int(part)))
                if batch in JAPANESE_EVALUATIONS and voice_id.startswith('s11_'):
                    voice,sep,utt=voice_id[4:].partition('__')
                    if not sep:return self.send('{}',status=404)
                    directory,rows=scored_sentences(AUDIO_BATCHES[batch],voice)
                    return self.send_wav(sentence_audio(directory,rows.get(utt)))
                file=resolve_audio_path(batch or 'libritts-clean-100',voice_id)
                return self.send_wav(file)
            return self.send('{"error":"not found"}',status=404)
        except (BrokenPipeError,ConnectionResetError):pass
        except EmptyGroup:
            self.send('{"error":"本组没有可切换的样例"}',status=404)
        except Exception as exc:
            print(type(exc).__name__,str(exc),flush=True)
            self.send('{"error":"进度读取失败"}',status=500)

    def log_message(self,fmt,*args):
        if '/api/snapshot' not in (args[0] if args else ''):super().log_message(fmt,*args)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--host',default='127.0.0.1');ap.add_argument('--port',type=int,default=8890)
    args=ap.parse_args();get_snapshot()
    print(f'Voice Bank dashboard: http://{args.host}:{args.port}',flush=True)
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()


if __name__=='__main__':main()
