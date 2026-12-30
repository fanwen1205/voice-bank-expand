"""Shared S10 / S11 / standalone speaker inference primitives."""
import math

import numpy as np

SR=16000
MIN_SPEECH=3.
TARGET_WINDOW=6.


def unit_vector(vector):
    x=np.asarray(vector,dtype=np.float64)
    if x.ndim!=1 or not x.size or not np.isfinite(x).all():raise ValueError('无效 embedding')
    norm=float(np.linalg.norm(x))
    if norm<=1e-12:raise ValueError('零 embedding')
    return x/norm


def cosine(a,b):
    return float(np.clip(np.dot(unit_vector(a),unit_vector(b)),-1.,1.))


def balanced_windows(rec,source,*,source_offset_sample=0):
    """VAD 人声拼成内存序列；均衡分窗，每窗有效人声 3~6 秒，不补短窗。"""
    spans=[]
    for start,end in sorted(rec['vad_segments']):
        a=max(0,round(max(start,rec['start_s'])*SR)-source_offset_sample)
        b=min(len(source),round(min(end,rec['end_s'])*SR)-source_offset_sample)
        if b<=a:continue
        if spans and a<=spans[-1][1]:spans[-1]=(spans[-1][0],max(spans[-1][1],b))
        else:spans.append((a,b))
    total=sum(b-a for a,b in spans)
    if total<round(MIN_SPEECH*SR):raise ValueError('有效人声不足 3 秒，不能提取合格 embedding')
    active=np.concatenate([source[a:b] for a,b in spans])
    if not np.isfinite(active).all():raise ValueError('非法音频采样')
    count=max(1,math.ceil(total/(TARGET_WINDOW*SR)))
    cuts=np.linspace(0,total,count+1,dtype=np.int64)
    windows=[]
    for index,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
        selected=[];cursor=0
        for a,b in spans:
            left=max(int(lo),cursor);right=min(int(hi),cursor+b-a)
            if right>left:selected.append(dict(start_s=(source_offset_sample+a+left-cursor)/SR,end_s=(source_offset_sample+a+right-cursor)/SR))
            cursor+=b-a
        seconds=(hi-lo)/SR
        if not 3<=seconds<=8:raise ValueError('分窗长度不满足 3~8 秒')
        windows.append((np.array(active[lo:hi],dtype=np.float32,copy=True),
                        dict(window_index=index,speech_duration_s=float(seconds),source_segments=selected)))
    return windows


class WeSpeakerEmbedder:
    def __init__(self,model_dir,device):
        import torch
        import torchaudio.compliance.kaldi as kaldi
        import yaml
        from pipeline.src.shared.wespeaker.samresnet import SimAM_ResNet100_ASP
        self.torch,self.kaldi=torch,kaldi
        self.device=('cuda:0' if torch.cuda.is_available() else 'cpu') if device=='auto' else device
        if self.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('无法访问请求的 CUDA 设备')
        torch.set_num_threads(4)
        torch.manual_seed(0)
        cfg=yaml.safe_load((model_dir/'config.yaml').read_text())
        if cfg['model']!='SimAM_ResNet100_ASP':raise ValueError('权重配置不是指定的 SimAMResNet100')
        self.model=SimAM_ResNet100_ASP(**cfg['model_args'])
        state=torch.load(model_dir/'avg_model.pt',map_location='cpu',weights_only=True)
        if isinstance(state,dict) and 'state_dict' in state:state=state['state_dict']
        self.model.load_state_dict(state,strict=True)
        self.model.eval().to(self.device)
        print(f'SimAMResNet100 推理设备：{self.device}；严格加载官方权重',flush=True)

    def __call__(self,waveform):
        torch=self.torch
        # 与官方 wavform_norm=False 一致：float32 PCM 使用 int16 的幅度尺度。
        pcm=torch.from_numpy(waveform.copy()).unsqueeze(0)*32768.
        features=self.kaldi.fbank(pcm,num_mel_bins=80,frame_length=25,frame_shift=10,
                                  sample_frequency=SR,window_type='hamming',dither=0.)
        features=features-features.mean(dim=0,keepdim=True)
        with torch.inference_mode():
            out=self.model(features.unsqueeze(0).to(self.device))
            if isinstance(out,tuple):out=out[-1]
        return unit_vector(out[0].detach().cpu().numpy())
