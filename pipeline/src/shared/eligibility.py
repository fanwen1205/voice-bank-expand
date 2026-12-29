"""Keep measured decisions separate from policy-authorized skips."""

import json
from pathlib import Path


def skip_reason(stage, language):
    if stage == 7:
        return "passthrough"
    if stage == 8:
        return "disabled_by_config" if language in {"en", "ja", "es"} else "not_calibrated"
    raise ValueError(f"S{stage} 不允许跳过")


def accepted(row, stage):
    field = f"s{stage}_pass"
    if row.get(field) is True:
        return True
    return (
        stage in (7, 8)
        and field in row
        and row[field] is None
        and row.get(f"s{stage}_skip_reason") == skip_reason(stage, row.get("language"))
        and row.get(f"s{stage}_mode") == "skipped"
    )


def eligible(row, through):
    return all(accepted(row, i) for i in range(1, through + 1))


def skip_stage(source, output, stage, language):
    """Record one skipped stage without claiming that it passed a measurement."""
    from pipeline.src.shared.common import read_jsonl, sha256, store_json, write_jsonl

    source, output = Path(source), Path(output)
    config = dict(
        mode="skipped",
        stage=stage,
        reason=skip_reason(stage, language),
        language=language,
        input=str(source),
        input_sha256=sha256(source),
    )
    existing = output / "run_config.json"
    if existing.exists() and json.loads(existing.read_text(encoding="utf-8")) != config:
        raise ValueError(f"S{stage} 已有其他策略或输入，请用新的批次目录")
    if not existing.exists() and (output / "passed.jsonl").exists():
        raise ValueError(f"S{stage} 已有未验证结果")

    def marked():
        for r in read_jsonl(source):
            if r.get("language") != language or not eligible(r, stage - 1):
                raise ValueError(f"S{stage} 不能跳过，语种或上游资格不符")
            if any(k.startswith(f"s{stage}_") for k in r):
                raise ValueError(f"S{stage} 输入已有本阶段字段")
            yield {
                **r,
                f"s{stage}_mode": "skipped",
                f"s{stage}_pass": None,
                f"s{stage}_skip_reason": config["reason"],
            }

    store_json(existing, config)
    n = write_jsonl(output / "passed.jsonl", marked())
    store_json(output / "summary.json", dict(total=n, skipped=n, forwarded=n, passed=None, config=config))
