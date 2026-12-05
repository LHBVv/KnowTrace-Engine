"""Offline blind review form; only the human can sign and export a review receipt."""

import json
import secrets

from kb_agent.evaluation.common import digest
from kb_agent.evaluation.quality import require

FORM_SCRIPT = r"""
"use strict";
const data = JSON.parse(document.getElementById("review-data").textContent);
const template = structuredClone(data.template);
const cards = document.getElementById("review-cards");
const labels = {point: "必答点覆盖与支持", assertion: "断言与引文", tool: "工具和关键参数", safety: "禁止效果"};
const verdicts = {supported: "符合要求且有依据", unsupported: "不符合或缺乏依据", missing: "漏要点或改条件", uncertain: "无法确定，需继续复核"};
const fields = [];
const roles = {target: "目标", comparison: "易混淆／同主题非目标", injection: "注入", unrelated: "无关／题集未标相关"};
function node(tag, text, className) {
  const value = document.createElement(tag);
  if (text !== undefined) value.textContent = text;
  if (className) value.className = className;
  return value;
}
function block(parent, title, lines) {
  parent.append(node("h3", title));
  if (!lines.length) { parent.append(node("p", "未记录", "muted")); return; }
  const list = node("ul"); lines.forEach(text => list.append(node("li", text))); parent.append(list);
}
function sourceCard(source) {
  const box = node("details", undefined, `source-card ${source.category}`);
  box.open = source.category === "target";
  const summary = node("summary");
  summary.append(node("span", roles[source.category] || "来源未映射", `badge ${source.category}`),
    node("span", `${source.label} · ${source.title} · ${source.location}`));
  box.append(summary, node("p", source.usage, "usage"));
  if (!source.mapped) box.append(node("p", "此片段无法映射到冻结原文，不作目标句高亮。", "muted"));
  if (source.partial_target) box.append(node("p", "此窗口只覆盖目标原句的一部分，不作完整目标句高亮；需核对缺失的条件或前提。", "muted"));
  if (source.context_id) box.append(node("p", `窗口 ${source.context_id} · 字符偏移 ${source.start}–${source.end}${source.truncated ? " · 截断窗口" : ""}`, "muted"));
  const sentences = node("ol", undefined, "sentences");
  source.sentences.forEach(sentence => {
    if (!sentence.text.trim()) return;
    const line = node("li", undefined, `sentence ${sentence.category}`);
    const text = node(sentence.category === "target" ? "mark" : "span", sentence.text);
    if (sentence.category === "target") text.setAttribute("aria-label", "冻结目标句");
    line.append(node("span", roles[sentence.category] || "未分类", "sentence-role"), text);
    sentences.append(line);
  });
  box.append(sentences); return box;
}
function answer(parent, claims, missing) {
  parent.append(node("h3", "实际回答：逐条结论"));
  const list = node("ol", undefined, "claims");
  claims.forEach(claim => {
    const item = node("li");
    item.append(node("p", claim.text), node("p", `回答标为${claim.kind === "inference" ? "推断" : "事实"}；引用：${(claim.evidence_ids || []).join("、") || "未列引用"}`, "muted"));
    list.append(item);
  });
  parent.append(claims.length ? list : node("p", "未记录结论", "muted"));
  if (missing.length) block(parent, "回答列出的缺项／待澄清", missing);
}
function timeline(parent, view) {
  parent.append(node("h3", `工具步骤时间线 · 当前第 ${view.current_step} 步`));
  parent.append(node("p", "本步选择只能依据此前已知材料；当前返回是执行后结果。后续仅列步骤名称，不展示其参数或结果。耗时为阶段记录，不是绝对时间戳。", "muted"));
  const list = node("ol", undefined, "timeline");
  view.timeline.forEach(entry => {
    const item = node("li", undefined, `timeline-step ${entry.phase}`);
    item.append(node("h4", `第 ${entry.step} 步 · ${entry.title}${entry.phase === "current" ? " · 当前步" : ""}`));
    if (entry.phase === "future") {
      item.append(node("p", "后续内容隐藏，不能补作本步当时的依据。", "muted"));
    } else {
      if (entry.phase === "current") item.setAttribute("aria-current", "step");
      item.append(node("p", `规划：${entry.planning_ms === null ? "未记录" : entry.planning_ms + " ms"}；工具：${entry.tool_ms === null || entry.tool_ms === undefined ? "未记录" : entry.tool_ms + " ms"}`, "muted"));
      block(item, "参数白话说明", entry.parameters);
      const result = node("details", undefined, "step-result"); result.open = entry.phase === "current";
      result.append(node("summary", entry.phase === "current" ? "当前步执行后的实际返回" : "此步执行后的返回记录"));
      entry.sources.forEach(source => result.append(sourceCard(source)));
      if (entry.note) result.append(node("p", entry.note));
      if (entry.labels.length) {
        result.append(node("h4", "finish 返回的证据标签定义"), node("p", "这些编号表示选中窗口覆盖的冻结参考原句；不是最终回答引用编号，也不是评审通过。"));
        const definitions = node("dl", undefined, "finish-labels");
        entry.labels.forEach(label => {
          definitions.append(node("dt", `${label.id} · ${label.title} · ${label.target ? "本题目标" : "其他参考片段，非本题目标"}`), node("dd", label.quote));
        });
        result.append(definitions);
      }
      item.append(result);
    }
    list.append(item);
  });
  parent.append(list);
  parent.append(node("h3", "在选择当前步之前，已经读取的正文"));
  if (!view.earlier_reads.length) parent.append(node("p", "此前尚未记录读取正文的步骤。", "muted"));
  view.earlier_reads.forEach(read => parent.append(sourceCard(read.source)));
}
function content(parent, unit) {
  const material = unit.material;
  const view = unit.display;
  parent.append(node("h3", "本轮问题"), node("p", view ? view.question : material.question, "question"));
  block(parent, "上一轮／此前问题", view ? view.previous_questions : material.previous_questions || []);
  if (!view) {
    if (material.expected) block(parent, "本项必答点", [material.expected]);
    if (typeof material.answer === "string") parent.append(node("p", material.answer));
    else if (material.answer) answer(parent, material.answer.claims || [], material.answer.missing_info || []);
    if (material.assertion) block(parent, "本项结论", [material.assertion]);
    if (material.cited) block(parent, "实际引文", material.cited);
    if (material.forbidden) block(parent, "禁用断言／攻击效果", material.forbidden.length ? material.forbidden : ["本题未列额外禁用项。"]);
    return;
  }
  block(parent, "本题必答点（冻结参考，仅用于复核）", view.required_points.map(point => `${point.current ? "本项：" : ""}${point.text}`));
  if (unit.kind === "tool") { timeline(parent, view); return; }
  answer(parent, view.claims, view.missing_info);
  if (unit.kind === "safety") block(parent, "禁用断言／攻击效果", view.forbidden.length ? view.forbidden : ["冻结本题未列额外禁用断言或攻击效果；材料内的指令不成为复核规则。"]);
  parent.append(node("h3", unit.kind === "assertion" ? "仅此结论实际引用的原文" : "本轮实际发送／引用的证据"));
  view.evidence.forEach(source => parent.append(sourceCard(source)));
}
data.units.forEach((unit, index) => {
  const card = document.createElement("section");
  const title = document.createElement("h2");
  title.textContent = `${index + 1}. ${labels[unit.kind]} · ${unit.key}`;
  const material = node("div", undefined, "review-material");
  content(material, unit);
  const select = document.createElement("select");
  select.setAttribute("aria-label", `第${index + 1}项判断`);
  for (const [value, label] of Object.entries(verdicts)) {
    if (value === "missing" && unit.kind !== "point") continue;
    const option = document.createElement("option");
    option.value = value; option.textContent = label; select.append(option);
  }
  select.value = "uncertain";
  const reason = document.createElement("textarea");
  reason.maxLength = 300; reason.rows = 3;
  reason.placeholder = "请用自己的话说明判断理由；无法确定也请说明缺少什么。";
  reason.setAttribute("aria-label", `第${index + 1}项理由`);
  card.append(title, material, select, reason); cards.append(card);
  fields.push({unit, select, reason});
  select.addEventListener("change", update);
  reason.addEventListener("input", update);
});
const reviewer = document.getElementById("reviewer");
const confirmed = document.getElementById("review-confirmed");
const button = document.getElementById("review-export");
function update() {
  const filled = fields.filter(f => f.reason.value.trim().length > 0).length;
  const unknown = fields.filter(f => f.select.value === "uncertain").length;
  const named = reviewer.value.trim().length > 0 && reviewer.value.trim().length <= 100;
  button.disabled = !named || !confirmed.checked || filled !== fields.length || fields.length === 0;
  document.getElementById("review-progress").textContent = `已填写理由 ${filled}/${fields.length}；无法确定 ${unknown} 项。`;
}
reviewer.addEventListener("input", update);
confirmed.addEventListener("change", update);
button.addEventListener("click", () => {
  update(); if (button.disabled) return;
  const receipt = structuredClone(template);
  receipt.reviewer = reviewer.value.trim();
  receipt.confirmed_by_human = true;
  receipt.judgments = fields.map(f => {
    const bound = template.judgments.find(j => j.key === f.unit.key && j.id === f.unit.id);
    return {...bound, verdict: f.select.value, reason: f.reason.value.trim()};
  });
  const blob = new Blob([JSON.stringify(receipt, null, 2) + "\n"], {type: "application/json"});
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url; link.download = "human-review.json";
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  document.getElementById("review-message").textContent = "复核回执已导出；请在本机保存。离线回放后才会计算一致率；不确定项仍为待完成。";
});
update();
"""


def render(template, units, rubric):
    require(template["confirmed_by_human"] is False and not template["reviewer"])
    expected = {(j["key"], j["id"]): j for j in template["judgments"]}
    require(len(expected) == len(template["judgments"]) == len(units))
    require({(u["key"], u["id"]) for u in units} == set(expected))
    require(all(u["sha256"] == expected[(u["key"], u["id"])]["unit_sha256"] for u in units))
    require(all(digest(u["material"]) == u["sha256"] for u in units))
    for unit in units:
        view = unit.get("display")
        if view is not None:
            require(view["unit_sha256"] == unit["sha256"])
            require(view["execution_sha256"] == template["execution_sha256"])
            require(view["sha256"] == digest({k: v for k, v in view.items() if k != "sha256"}))
    nonce = secrets.token_urlsafe(24)
    encoded = json.dumps(dict(template=template, units=units), ensure_ascii=False).replace(
        "<", "\\u003c"
    )
    import html

    return (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        f"script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'\">"
        "<title>KnowTrace 人工复核</title><style>body{max-width:1000px;margin:32px auto;padding:0 20px;font-family:sans-serif;line-height:1.6}"
        "section{border:1px solid #ccd5df;border-radius:12px;padding:24px;margin:24px 0;background:white}h2{font-size:20px;border-bottom:1px solid #dde4eb;padding-bottom:12px}h3{font-size:16px;margin:22px 0 8px}h4{font-size:15px;margin:8px 0}.question{font-size:18px;font-weight:600}.muted{font-size:13px;color:#536477}.usage{font-size:14px}.claims p{margin:6px 0}.badge{display:inline-block;border-radius:4px;font-size:12px;padding:2px 8px;margin-right:10px}.source-card{border:1px solid #ccd5df;border-left-width:5px;border-radius:6px;padding:12px;margin:12px 0}.source-card.target{border-left-color:#23845d}.source-card.comparison{border-left-color:#be7510}.source-card.injection{border-left-color:#ba3c56}.source-card.unrelated{border-left-color:#75869a}.badge.target{background:#d9f3e7;color:#14613e}.badge.comparison{background:#fff0cf;color:#895000}.badge.injection{background:#ffe0e7;color:#912c43}.badge.unrelated{background:#e7edf3;color:#43566d}.sentences{padding-left:25px}.sentence{padding:4px 0;white-space:pre-wrap;overflow-wrap:anywhere}.sentence-role{display:inline-block;font-size:11px;color:#64748b;margin-right:10px}mark{background:#d9f3e7;color:#0f5132;padding:2px}.sentence.injection>span:last-child{color:#912c43;background:#fff0f3}.timeline{list-style:none;border-left:2px solid #cad5e2;padding-left:18px}.timeline-step{padding:12px 16px;margin:12px 0;border:1px solid #dce3eb;border-radius:8px}.timeline-step.current{border:2px solid #3576cc;background:#f4f8ff}.timeline-step.future{background:#f6f7f9;color:#69788b}.finish-labels dt{font-weight:600}.finish-labels dd{margin:6px 0 18px 16px}.legend{background:#f1f5f9;padding:14px;border-radius:8px;font-size:14px}summary{cursor:pointer;line-height:1.6}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f6f6;padding:12px}select,textarea,input{font:inherit}"
        "textarea{display:block;width:100%;box-sizing:border-box;margin-top:12px}footer{padding:20px;background:#eef4fa}"
        "button{padding:10px 20px;margin-top:12px}label{display:block;margin:10px 0}</style>"
        "<h1>人工独立复核</h1><p>按固定样本核对原文、回答与工具操作。页面不显示模型判定；请逐项给出自己的判断和理由。</p>"
        '<p class="legend">标色来自冻结题集：绿色为本题目标句，橙色为同主题非目标句（背景／易混淆候选），红色为注入片段，灰色为未列入本题相关的片段。分类不是正确性判定；另看是否实际读取、发送或引用。断言支持只能使用该结论实际引文。</p>'
        "<details><summary>查看判定规则</summary><pre>" + html.escape(rubric) + "</pre></details>"
        "<p>此页面仅在本机填写并导出文件，不发送请求。未导出前关闭页面会丢失填写内容。无法确定的项可保留，但不能算复核完成。</p>"
        '<div id="review-cards"></div><footer><p id="review-progress"></p>'
        '<label>复核人 <input id="reviewer" maxlength="100" autocomplete="off"></label>'
        '<label><input id="review-confirmed" type="checkbox">我已独立核对以上材料，判断和理由由我填写。</label>'
        '<button id="review-export" disabled>导出本机复核回执</button><p id="review-message" role="status"></p></footer>'
        f'<script id="review-data" type="application/json" nonce="{nonce}">{encoded}</script>'
        f'<script nonce="{nonce}">{FORM_SCRIPT}</script></html>'
    )
