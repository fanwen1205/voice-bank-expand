"""Apply each language's inclusive voice-level gate to complete formal S11 scores."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

POLICY = Path(__file__).resolve().parents[2] / "resources/final-asr-thresholds.json"
BATCH_POLICY = "final-asr-threshold.json"
THRESHOLDS = json.loads(POLICY.read_text(encoding="utf-8"))
COLUMNS = ["source_voice_id", "metric", "reference_units", "total_errors", "error_rate", "max_error_rate", "decision"]
COUNTS = ("reference_units", "substitutions", "deletions", "insertions")


def resolve_policy(language, stage=None, *, defaults=THRESHOLDS):
    if stage is not None:
        override = stage.parent / BATCH_POLICY
        if override.is_file():
            policy = json.loads(override.read_text(encoding="utf-8"))
            limit = policy.get("max_error_rate")
            if (policy.get("language") != language or policy.get("metric") not in ("wer", "cer")
                    or type(limit) not in (int, float) or not math.isfinite(limit) or not 0 <= limit <= 1):
                raise ValueError(f"Invalid final ASR policy for {language} at {override}")
            return policy, override
    return defaults.get(language), POLICY


def passes(errors, units, limit):
    if type(errors) is not int or type(units) is not int or errors < 0 or units <= 0:
        raise ValueError("Invalid ASR edit counts or reference denominator")
    fraction = Fraction(str(limit))
    return errors * fraction.denominator <= units * fraction.numerator


def ledger(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def by_id(rows):
    result = {}
    for row in rows:
        voice = row["voice_id"]
        if not voice or voice in result:
            raise ValueError(f"Missing or duplicate source voice ID {voice!r}")
        result[voice] = row
    return result


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def evaluate(stage, *, empty_language=None):
    """Restrict the denominator to duration-qualified REF voices when available."""
    parent = stage.parent
    files = [p for p in (parent/"s10_reference_duration/passed.jsonl", parent/"reference_duration/passed.jsonl") if p.is_file()]
    if len(files) > 1:
        raise ValueError(f"Multiple active reference ledgers under {parent}")
    summary = json.loads((stage/"summary.json").read_text(encoding="utf-8"))
    if summary.get("diagnostic"):
        return None
    evaluated = by_id(ledger(stage/"voices_evaluated.jsonl"))
    if len(evaluated) != summary["voices"]:
        raise ValueError("S11 summary and voice count differ")
    targets = by_id(ledger(files[0])) if files else {v:r for v,r in evaluated.items() if r.get("upstream_pass")}
    langs = {r["language"] for r in targets.values()} or set(summary.get("by_language", {}))
    if not langs and not targets and not evaluated and files and empty_language:
        langs = {empty_language}
    if len(langs) != 1:
        return None
    lang = langs.pop()
    policy, policy_path = resolve_policy(lang, stage)
    if policy is None:
        return None
    metric, limit = policy["metric"], policy["max_error_rate"]
    observed = summary.get("by_language",{}).get(lang,{}).get("metric")
    if observed and observed.lower() != metric:
        raise ValueError(f"Expected {metric} for {lang}; S11 ledger reports {observed}")
    totals = defaultdict(Counter)
    seen = set()
    for row in ledger(stage/"clips_results.jsonl"):
        voice = row["voice_id"]
        if voice not in targets:
            continue
        uid = row["utt_id"]
        if uid in seen or row.get("diagnostic") or row["language"] != lang:
            raise ValueError(f"Inconsistent formal S11 utterance {uid}")
        seen.add(uid)
        if row["status"] != "scored":
            continue
        if row["metric"] != metric or any(type(row[k]) is not int or row[k] < 0 for k in COUNTS):
            raise ValueError(f"Invalid {metric} edit counts for {uid}")
        t = totals[voice]
        t["scored"] += 1
        for key in COUNTS:
            t[key] += row[key]
    records = []
    for voice in sorted(targets):
        result = evaluated.get(voice,{})
        total = totals[voice]
        decision = "pending"
        units, errors, rate = None, None, None
        if result.get("evaluation_complete") and not result.get("diagnostic") and result.get("requested") == 50:
            if (result.get("language") != lang or not result.get("upstream_pass") or
                    result.get("scored") != total["scored"] or total["scored"] != 50):
                raise ValueError(f"{voice} does not have 50 matching formal utterances")
            units = total["reference_units"]
            errors = sum(total[k] for k in COUNTS[1:])
            if any(result.get(k) != total[k] for k in COUNTS) or result.get("total_errors") != errors:
                raise ValueError(f"Per-utterance edit counts disagree with voice summary for {voice}")
            decision = "passed" if passes(errors,units,limit) else "rejected"
            rate = errors / units
        records.append(dict(source_voice_id=voice,metric=metric, reference_units=units,total_errors=errors,
                            error_rate=rate,max_error_rate=limit,decision=decision))
    counts = Counter(r["decision"] for r in records)
    sources = {p.name:digest(p) for p in [stage/"voices_evaluated.jsonl",stage/"clips_results.jsonl",*files]}
    summary = dict(language=lang,metric=metric,max_error_rate=limit,comparison="<=",voices=len(targets),
                   evaluated=counts["passed"]+counts["rejected"],passed=counts["passed"],rejected=counts["rejected"],
                   pending=counts["pending"],status="pending" if counts["pending"] else "complete",
                   policy_sha256=digest(policy_path),source_sha256=sources)
    return summary, records


def publish(stage, *, empty_language=None):
    lock = os.open(stage, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock,fcntl.LOCK_EX)
        result = evaluate(stage, empty_language=empty_language)
        if result is None:
            return None
        summary, records = result
        with TemporaryDirectory(dir=stage,prefix=".final-asr-") as tmp:
            table = Path(tmp)/"final_asr_voices.csv"
            with table.open("w",encoding="utf-8",newline="") as stream:
                writer=csv.DictWriter(stream,COLUMNS)
                writer.writeheader()
                writer.writerows(records)
            summary["decisions_sha256"] = digest(table)
            receipt = Path(tmp)/"final_asr_gate.json"
            receipt.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
            table.replace(stage/table.name)
            receipt.replace(stage/receipt.name)
        return summary
    finally:
        os.close(lock)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",required=True,type=Path)
    parser.add_argument("--s11-directory", choices=("s11_clone", "s11_clone_minimax"), default="s11_clone")
    args=parser.parse_args()
    print(json.dumps(publish(args.batch/args.s11_directory),ensure_ascii=False))
