"""Run the existing S6 CLI on independent GPU shards and verify their union."""
import argparse
import csv
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pipeline.src.shared.common import ROOT, read_jsonl, write_jsonl
from pipeline.src.stages.s4_dnsmos import sha256
from pipeline.src.stages import s6_asr as core


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--gpus', required=True, help='Physical GPU indices, comma separated')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--model', type=Path, default=ROOT.parent/'tts_eval/models/Qwen3-ASR-1.7B')
    args = ap.parse_args()
    gpus = args.gpus.split(',')
    if not all(g.isdigit() for g in gpus) or len(set(gpus)) != len(gpus) or args.batch_size < 1:
        ap.error('GPU indices must be distinct nonnegative integers; batch size must be positive')
    inp, out, model = args.input.resolve(), args.out.resolve(), args.model.resolve()
    if out == inp.parent or out in inp.parents:
        ap.error('Output must be independent of the input stage')
    rows = core.load_input(inp)
    if not rows:
        ap.error('No S5-passed candidates')
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.driver.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        size = math.ceil(len(rows)/args.batch_size/len(gpus))*args.batch_size
        jobs = [(gpu, rows[i:i+size]) for gpu, i in zip(gpus, range(0, len(rows), size))]
        cfg = dict(driver='s6_asr_parallel_v1', input=str(inp), input_sha256=sha256(inp),
                   model=str(model), inference_batch_size=args.batch_size, device='cuda:0',
                   max_error_rate=.05, reference_prompt=False,
                   shards=[dict(physical_gpu=gpu, count=len(part)) for gpu, part in jobs],
                   source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in
                                  (Path(__file__), Path(core.__file__), ROOT/'pipeline/src/shared/common.py',
                                   ROOT/'pipeline/src/stages/s3_yamnet.py', ROOT/'pipeline/src/stages/s4_dnsmos.py')},
                   model_configs={p.name:sha256(p) for p in sorted(model.glob('*.json'))},
                   model_weights={p.name:dict(bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                                  for p in sorted(model.glob('*.safetensors'))})
        config_path = out/'run_config.json'
        if config_path.exists() and json.loads(config_path.read_text()) != cfg:
            ap.error('Input, model, source or configuration changed; choose a new output directory')
        status = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                                          '--format=csv,noheader,nounits'], text=True)
        memory = dict(line.replace(' ', '').split(',') for line in status.splitlines())
        for gpu, _ in jobs:
            if gpu not in memory or int(memory[gpu]) > 256:
                ap.error(f'GPU {gpu} is unavailable or occupied; no ASR job started')
        config_path.write_text(json.dumps(cfg, indent=2))
        t0 = time.time()

        def run(job):
            gpu, part = job
            shard = out/'shards'/f'gpu_{gpu}'
            shard.mkdir(parents=True, exist_ok=True)
            shard_input, shard_output = shard/'input.jsonl', shard/'output'
            if shard_input.exists():
                assert list(read_jsonl(shard_input)) == part, 'Shard input changed'
            else:
                write_jsonl(shard_input, part)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE='1',
                       OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4')
            command = [sys.executable, '-m', 'pipeline.src.stages.s6_asr', '--input', str(shard_input),
                       '--out', str(shard_output), '--model', str(model), '--device', 'cuda:0',
                       '--batch-size', str(args.batch_size)]
            with (shard/'run.log').open('a') as log:
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            return shard_output

        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            completed = list(pool.map(run, jobs))
        results = {}
        for shard in completed:
            for r in read_jsonl(shard/'results.jsonl'):
                assert r['audio_id'] not in results, 'Duplicate shard result'
                results[r['audio_id']] = r
        assert set(results) == {r['audio_id'] for r in rows}, 'Incomplete shard union'
        ordered = [results[r['audio_id']] for r in rows]
        for original, result in zip(rows, ordered):
            assert all(result[k] == v for k, v in original.items()), 'Upstream fields changed'
        write_jsonl(out/'results.jsonl', ordered)
        write_jsonl(out/'passed.jsonl', (r for r in ordered if r['s6_pass']))
        write_jsonl(out/'rejected.jsonl', (r for r in ordered if not r['s6_pass']))
        write_jsonl(out/'review.jsonl', (r for r in ordered if r['s6_review_required']))
        fields = ['audio_id', 'speaker_id', 'reference_text', 's6_asr_text', 's6_metric', 's6_error_rate',
                  's6_substitutions', 's6_deletions', 's6_insertions', 's6_pass', 's6_reasons']
        with (out/'scores.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            for r in ordered:
                writer.writerow(dict(r, s6_reasons=';'.join(r['s6_reasons'])))
        summary = core.summarize(ordered, cfg)
        summary.update(elapsed_s_this_run=round(time.time()-t0, 2),
                       inference_batch_size_this_run=args.batch_size, physical_gpus=[g for g, _ in jobs],
                       batch_fallback_candidates=sum(bool(r.get('s6_batch_fallback_reason')) for r in ordered))
        (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        (out/'merge_verification.json').write_text(json.dumps(dict(
            total=len(ordered), unique_ids=True, complete_input_coverage=True, upstream_fields_unchanged=True,
            result_sha256=sha256(out/'results.jsonl'), shard_results={str(p):sha256(p/'results.jsonl') for p in completed}), indent=2))
        print(json.dumps({k:summary[k] for k in ('total', 'passed', 'rejected', 'elapsed_s_this_run')}, indent=2))


if __name__ == '__main__':
    main()
