"use strict";
const $ = id => document.getElementById(id);
const source = document.documentElement.dataset.source;
const live = source.startsWith("/");
const num = n => n.toLocaleString("zh-CN");
const statuses = {ready:"待筛选", running:"执行中", failed:"执行失败", complete:"本段完成"};
const labels = {total:"输入", candidates:"切分后", passed:"通过", errors:"出错", review_required:"待复核",
  voices:"音色", unassembled:"未组装", requested_clips:"目标句", scored_clips:"已评分", complete_voices:"评分完成",
  pending:"待完成", rejected:"未通过", boundary_check_passed:"边界实测通过"};
let runs = [];
function node(tag, text, css) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (css) el.className = css;
  return el;
}
function render() {
  const selected = runs.filter(d => !$("lang").value || d.code === $("lang").value);
  const expanded = new Set([...document.querySelectorAll("details[open]")].map(x => x.id));
  const initial = !$("items").querySelector("details");
  $("count").textContent = num(selected.length) + " 个批次 · " +
    num(selected.filter(d => d.status === "failed").length) + " 个执行失败";
  $("items").replaceChildren();
  if (!selected.length) {
    const empty = node("div", undefined, "blank");
    empty.append(node("h2","还没有筛选批次"),node("p","导入第一份清单后，批次记录会出现在这里。"),
      node("p","请参照仓库中的接入指南", "muted"),node("code","docs/04-new-dataset.md"));
    $("items").append(empty);
  }
  for (const d of selected) {
    const card = node("details"), head = node("summary"), label = node("div", undefined, "label");
    card.id = "batch-" + d.id;
    card.open = expanded.has(card.id) || (initial && selected.length === 1);
    const time = d.updated_at ? " · " + new Date(d.updated_at).toLocaleString("zh-CN",{hour12:false}) : "";
    label.append(node("strong", d.language + " · " + d.name + " / " + d.run),
      node("small", num(d.source_recordings) + " 条源录音" + time));
    const status = d.status === "complete" && d.stage === "export" ? "已交付" : statuses[d.status];
    head.append(label, node("span", d.title), node("span", status, "state " + d.status));
    card.append(head);
    if (!d.stages.length) card.append(node("div","尚无已完成的筛选步骤。","row muted"));
    for (const s of d.stages) {
      const row = node("div", undefined, "row"), title = node("span");
      title.append(node("b", s.id.split("_")[0].toUpperCase()), document.createTextNode(s.title));
      const metrics = Object.keys(labels).filter(k => k in s).map(k => labels[k] + " " + num(s[k]));
      if ("skipped" in s) metrics.splice(0, metrics.length, "未测 · 转交下游 " + num(s.forwarded));
      row.append(title, node("span", metrics.join("　")));
      card.append(row);
    }
    $("items").append(card);
  }
}
async function refresh() {
  if ($("refresh").disabled) return;
  $("refresh").disabled = true;
  try {
    const response = await fetch(source,{cache:"no-store"});
    if (!response.ok) throw Error();
    const data = await response.json();
    if (!data.portable) throw Error();
    runs = data.languages.flatMap(l => l.datasets.map(d => ({...d, language:l.name, code:l.code})))
      .sort((a,b) => (b.updated_at || "").localeCompare(a.updated_at || ""));
    const previous = $("lang").value;
    $("lang").replaceChildren(new Option("全部语种",""), ...data.languages.map(l => new Option(l.name,l.code)));
    if (data.languages.some(l => l.code === previous)) $("lang").value = previous;
    $("stamp").textContent = (live ? "更新于 " : "静态快照 · ") + new Date(data.generated_at).toLocaleString("zh-CN",{hour12:false});
    $("notice").textContent = data.skipped_batches ? "有 " + num(data.skipped_batches) + " 个批次的记录不完整，暂未显示。" : "";
    render();
  } catch {
    $("notice").textContent = "读取失败。请检查本地服务，静态快照需要通过 HTTP 打开。";
  } finally {
    $("refresh").disabled = false;
  }
}
$("lang").addEventListener("change", render);
$("refresh").addEventListener("click", refresh);
refresh();
if (live) setInterval(() => { if (!document.hidden) refresh(); }, 15000);
