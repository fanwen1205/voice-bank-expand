"""Publish live counts from a screening stage's append-only result file."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import signal
import subprocess
import time


class StageCounts:
    def __init__(self, stage):
        self.stage = stage
        self.position = 0
        self.file_id = None
        self.ids = set()
        self.sources = set()
        self.outcomes = Counter()
        self.reasons = Counter()
        self.review_candidates = 0

    def read_updates(self, path):
        if not path.is_file():
            return
        with path.open('rb') as stream:
            stat = os.fstat(stream.fileno())
            identity = (stat.st_dev, stat.st_ino)
            if identity != self.file_id or stat.st_size < self.position:
                self.__init__(self.stage)
                self.file_id = identity
            stream.seek(self.position)
            while stream.tell() < stat.st_size:
                line = stream.readline()
                if not line.endswith(b'\n'):
                    break
                self.position = stream.tell()
                row = json.loads(line)
                key = row['audio_id']
                if key in self.ids:
                    continue
                self.ids.add(key)
                if self.stage == 's2':
                    self.sources.add(row['source_audio_id'])
                if row[self.stage + '_pass']:
                    self.outcomes['passed'] += 1
                elif self.stage in ('s6', 's7') and row.get(self.stage + '_review_required'):
                    self.outcomes['review'] += 1
                else:
                    self.outcomes['rejected'] += 1
                if row.get(self.stage + '_error'):
                    self.outcomes['errors'] += 1
                if self.stage == 's5':
                    self.review_candidates += len(row.get('s5_review_candidates') or [])
                self.reasons.update(row.get(self.stage + '_reasons', ()))

    def publish(self, directory, source, total, state):
        processed = len(self.sources) if self.stage == 's2' else len(self.ids)
        data = dict(stage=self.stage, state=state, input=str(source),
                    source_total=total, sources_processed=processed, candidates=len(self.ids),
                    reasons=dict(self.reasons), updated_unix=time.time())
        data.update({key: self.outcomes[key] for key in ('passed', 'rejected', 'review', 'errors')})
        if self.stage == 's5':
            data['review_candidates'] = self.review_candidates
        target = directory / 'progress.json'
        temporary = target.with_name(f'.progress-{os.getpid()}.tmp')
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Upstream passed JSONL')
    parser.add_argument('--out', type=Path, required=True, help='Standard stage output directory')
    parser.add_argument('command', nargs=argparse.REMAINDER,
                        help='After --, optional stage command. Omit to follow an already running stage.')
    args = parser.parse_args()
    stage = args.out.name.split('_', 1)[0]
    if stage not in ('s2', 's3', 's4', 's5', 's6', 's7'):
        parser.error('Expected a standard S02–S07 stage directory')
    source = args.input.resolve()
    opener = gzip.open if source.suffix == '.gz' else open
    with opener(source, 'rb') as stream:
        total = sum(1 for line in stream if line.strip())
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    args.out.mkdir(parents=True, exist_ok=True)
    counts = StageCounts(stage)
    results = args.out / 'results.jsonl'
    summary = args.out / 'summary.json'
    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    process = subprocess.Popen(command) if command else None
    try:
        while True:
            counts.read_updates(results)
            code = process.poll() if process else None
            if process and code is not None:
                counts.read_updates(results)
                state = 'complete' if code == 0 and summary.is_file() else 'failed'
                counts.publish(args.out, source, total, state)
                return code or int(state == 'failed')
            if not process and summary.is_file():
                counts.publish(args.out, source, total, 'complete')
                return 0
            counts.publish(args.out, source, total, 'running')
            time.sleep(5)
    except BaseException:
        if process and process.poll() is None:
            process.terminate()
            process.wait()
        counts.read_updates(results)
        counts.publish(args.out, source, total, 'interrupted')
        raise


if __name__ == '__main__':
    raise SystemExit(main())
