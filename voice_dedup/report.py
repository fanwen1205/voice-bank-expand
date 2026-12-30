"""Local-only review reports. Never embed audio bytes or send anything externally."""
from collections import Counter
import csv
from html import escape
from pathlib import Path
from pipeline.src.shared.common import store_json
from .index import resolve, flagged

LABEL = {"passed": "通过", "unrated": "未设阈值", "exact": "同文件", "review": "待复核",
         "suspected": "高度疑似", "incomplete": "底库不完整", "invalid": "音频异常",
         "empty_bank": "空库"}
REVIEWABLE = {"suspected", "review", "unrated"}


def table(dest, columns, rows):
    with dest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["'" + x if isinstance(x, str) and x.startswith(("=", "+", "-", "@", "\t", "\r"))
                             else x for x in row])


def player(row, cfg):
    name = escape(row["source"] + "/" + row["path"])
    try:
        url = escape(resolve(cfg, row).absolute().as_uri(), quote=True)
    except ValueError:
        return name
    return f'<div><a href="{url}">{name}</a><audio controls preload="none" src="{url}"></audio></div>'


def write_report(folder, cfg, new, banks, results, extracted):
    folder.mkdir(parents=True, exist_ok=False)
    refs = [r for bank in banks for r in bank.rows]
    errors = [r for r in refs + new.rows if flagged(r, cfg)]
    summary = dict(counts=dict(Counter(r["status"] for r in results)), new=len(new.rows),
                   references=len(refs), usable_references=sum(not flagged(r, cfg) for r in refs),
                   review_threshold=cfg.review, duplicate_threshold=cfg.duplicate,
                   min_window_similarity=cfg.consistency, top_k=cfg.top_k, key=new.key,
                   extracted=extracted)
    store_json(folder/"summary.json", summary)
    table(folder/"errors.csv", ["source", "path", "reason", "min_window_sim"],
          ((r["source"], r["path"], r.get("error", "low_window_similarity"), r.get("min_window_sim"))
           for r in errors))
    cols = ["new_path", "status", "max_sim", "source", "matched_path", "sha256", "token", "decision"]
    def record(x):
        ref = x["exact"] or (x["hits"][0][0] if x["hits"] else {})
        return [x["row"]["path"], x["status"], x["best"], ref.get("source"), ref.get("path"),
                x["row"].get("sha256"), x["token"], ""]
    for name, statuses in (("results", LABEL), ("review", REVIEWABLE), ("duplicates", {"exact", "suspected"})):
        table(folder/(name+".csv"), cols, (record(x) for x in results if x["status"] in statuses))
    for name in ("top_matches", "candidates"):
        table(folder/(name+".csv"), ["new_path", "rank", "source", "reference", "sim"],
              ((x["row"]["path"], rank, ref["source"], ref["path"], sim)
               for x in results for rank, (ref, sim) in enumerate(x["hits"], 1)
               if (rank <= cfg.top_k if name == "top_matches" else cfg.review is not None and sim >= cfg.review)))
    with (folder/"report.html").open("w", encoding="utf-8") as f:
        f.write("""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>音色入库复核</title>
<style>body{font:15px/1.6 system-ui,sans-serif;background:#f3f6f6;color:#173943;margin:3% auto;max-width:1040px;padding:0 18px}
article{background:white;padding:14px 20px;margin:12px 0;border-radius:10px}summary{cursor:pointer}
div{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}audio{height:36px}
a{color:#086b74;overflow-wrap:anywhere}b{color:#8a441b}input,select{padding:8px;margin:4px}small{color:#536573}
</style><h1>入库前音色复核</h1>""")
        f.write(f'<p>新增 {len(results)} 条　·　可用底库 {summary["usable_references"]} / {len(refs)} 条'
                f'　·　每条展示前 {cfg.top_k} 个匹配</p>')
        f.write('<p>未设阈值时仅供复核。相似度不能单独确认说话人身份。请在 review.csv 的 decision 列填写 approve 或 reject。</p>')
        f.write('<input id="q" placeholder="搜索音频路径"><select id="s"><option value="">全部结果</option>')
        for status, count in summary["counts"].items():
            f.write(f'<option value="{status}">{LABEL[status]} · {count}</option>')
        f.write('</select>')
        for x in results:
            label = LABEL[x["status"]]
            best = "—" if x["best"] is None else f'{x["best"]:.4f}'
            f.write(f'<article data-s="{x["status"]}"><b>{label}　·　Max SIM {best}</b>')
            f.write(player(x["row"], cfg))
            if x["exact"]:
                f.write("<small>相同文件</small>"+player(x["exact"], cfg))
            if x["hits"]:
                f.write("<details><summary>对比试听</summary>")
                for i, (r, sim) in enumerate(x["hits"][:cfg.top_k], 1):
                    f.write(f'<small>#{i}　{sim:.4f}</small>'+player(r, cfg))
                f.write("</details>")
            f.write("</article>")
        f.write("""<script>
const query=document.querySelector('#q'),filter=document.querySelector('#s');
query.oninput=filter.onchange=()=>document.querySelectorAll('article').forEach(a=>{
 a.hidden=!!((filter.value&&filter.value!==a.dataset.s)||!a.textContent.toLowerCase().includes(query.value.toLowerCase()))
});
document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()}),true);
</script></html>""")
    return summary
