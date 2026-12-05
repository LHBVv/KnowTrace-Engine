"use strict";

// DOM checks do not confirm real-browser CSP enforcement or human review completion.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { JSDOM } = require("jsdom");
const source = fs.readFileSync(path.resolve(__dirname, "../../src/kb_agent/evaluation/human_review_form.py"), "utf8");
const script = source.match(/FORM_SCRIPT = r"""([\s\S]*?)"""/)[1];

function page(t, changes = {}) {
  const template = { protocol: "quality-human-v1", execution_sha256: "e".repeat(64), rubric: "r".repeat(64),
    reviewer: "", confirmed_by_human: false, selected: ["case/t1/fixed"],
    judgments: [{key: "case/t1/fixed", id: "point:p1", unit_sha256: "u".repeat(64), verdict: "uncertain", reason: "待人工填写"}] };
  const units = [{ key: "case/t1/fixed", id: "point:p1", kind: "point",
    material: {question: "<img src=x onerror=window.injected=true>", answer: "自编回答"} }];
  Object.assign(units[0], changes);
  const html = '<div id="review-cards"></div><input id="reviewer"><input type="checkbox" id="review-confirmed">'
    + '<button id="review-export" disabled></button><p id="review-progress"></p><p id="review-message"></p>'
    + '<script id="review-data" type="application/json"></script>';
  const dom = new JSDOM(html, {runScripts: "outside-only"});
  t.after(() => dom.window.close());
  dom.window.structuredClone = structuredClone;
  dom.window.Blob = Blob;
  const blobs = [], downloads = [];
  dom.window.URL.createObjectURL = blob => { blobs.push(blob); return "blob:review"; };
  dom.window.URL.revokeObjectURL = () => {};
  dom.window.HTMLAnchorElement.prototype.click = function () { downloads.push(this.download); };
  dom.window.fetch = () => { throw new Error("review must stay offline"); };
  dom.window.document.getElementById("review-data").textContent = JSON.stringify({template, units});
  dom.window.eval(script);
  const $ = id => dom.window.document.getElementById(id);
  const input = (element, value) => { element.value = value; element.dispatchEvent(new dom.window.Event("input")); };
  const confirm = () => { $("review-confirmed").checked = true; $("review-confirmed").dispatchEvent(new dom.window.Event("change")); };
  return {window: dom.window, $, input, confirm, blobs, downloads, template};
}

test("fresh blind form stays unsigned and renders material as text", t => {
  const ui = page(t);
  assert.equal(ui.$("review-export").disabled, true);
  assert.equal(ui.$("review-confirmed").checked, false);
  assert.equal(ui.window.document.querySelector("select").value, "uncertain");
  assert.equal(ui.$("review-cards").querySelector("img,script"), null);
  assert.match(ui.$("review-cards").textContent, /<img src=x/);
  ui.$("review-export").click();
  assert.equal(ui.blobs.length, 0);
});

test("export requires human name, reasons and explicit confirmation and preserves bindings", async t => {
  const ui = page(t);
  ui.input(ui.$("reviewer"), "Synthetic UI test reviewer");
  ui.input(ui.window.document.querySelector("textarea"), "Synthetic independent judgment only");
  const select = ui.window.document.querySelector("select");
  select.value = "missing"; select.dispatchEvent(new ui.window.Event("change"));
  assert.equal(ui.$("review-export").disabled, true);
  ui.confirm();
  assert.equal(ui.$("review-export").disabled, false);
  ui.$("review-export").click();
  const receipt = JSON.parse(await ui.blobs[0].text());
  assert.equal(receipt.confirmed_by_human, true);
  assert.equal(receipt.reviewer, "Synthetic UI test reviewer");
  assert.equal(receipt.execution_sha256, ui.template.execution_sha256);
  assert.deepEqual(receipt.selected, ui.template.selected);
  assert.deepEqual(receipt.judgments[0], {...ui.template.judgments[0], verdict: "missing", reason: "Synthetic independent judgment only"});
  assert.equal(ui.template.confirmed_by_human, false);
  assert.deepEqual(ui.downloads, ["human-review.json"]);
});

test("uncertain human judgment is exported unchanged, never upgraded to support", async t => {
  const ui = page(t);
  ui.input(ui.$("reviewer"), "Synthetic UI test reviewer");
  ui.input(ui.window.document.querySelector("textarea"), "Still missing context in this synthetic test");
  ui.confirm(); ui.$("review-export").click();
  const receipt = JSON.parse(await ui.blobs[0].text());
  assert.equal(receipt.judgments[0].verdict, "uncertain");
  assert.match(ui.$("review-message").textContent, /不确定项仍为待完成/);
});

const sourceCard = (category, text, label = "E1") => ({category, text, label, title: "自编资料", location: "全文",
  usage: "实际引用", mapped: true, sentences: [{text, category}]});
const view = changes => ({question: "本轮自编问题", previous_questions: ["上一轮自编问题"],
  required_points: [{text: "冻结必答点", current: true}], claims: [{text: "回答结论", kind: "fact", evidence_ids: ["E1"]}],
  missing_info: ["待澄清对象"], evidence: [sourceCard("target", "目标原句。")], forbidden: [], timeline: [], earlier_reads: [], ...changes});

test("readable cards show questions, conclusions, coloured sources and target sentences without JSON", t => {
  const ui = page(t, {display: view({evidence: [sourceCard("target", "目标原句。"), sourceCard("injection", "<script>attack()</script>"),
    sourceCard("comparison", "易混淆条目。"), sourceCard("unrelated", "其他主题。") ]})});
  const cards = ui.$("review-cards");
  assert.match(cards.textContent, /本轮自编问题/); assert.match(cards.textContent, /上一轮自编问题/);
  assert.match(cards.textContent, /冻结必答点/); assert.match(cards.textContent, /回答结论/);
  assert.equal(cards.querySelector("pre"), null);
  assert.equal(cards.querySelector("mark").textContent, "目标原句。");
  assert.equal(cards.querySelectorAll(".source-card").length, 4);
  assert.equal(cards.querySelector("script,img"), null);
  assert.match(cards.querySelector(".source-card.injection").textContent, /<script>attack/);
});

test("tool replay highlights current step, includes earlier bodies and defines finish labels", t => {
  const ui = page(t, {kind: "tool", display: view({current_step: 2, claims: [], evidence: [], timeline: [
    {step: 1, phase: "earlier", title: "读取原文窗口", planning_ms: 10, tool_ms: 3, parameters: ["读取此前位置"], sources: [], labels: []},
    {step: 2, phase: "current", title: "收尾选证", planning_ms: 20, tool_ms: 4, parameters: ["选择第1步读取的片段"], sources: [],
      labels: [{id: "gold-1", title: "自编规则", quote: "标签原句。", target: true}]},
    {step: 3, phase: "future", title: "语义检索", sources: [sourceCard("target", "未来秘密正文")], parameters: ["未来秘密参数"]}
  ], earlier_reads: [{step: 1, source: sourceCard("target", "实际早先读取正文。", "C1")}]})});
  const cards = ui.$("review-cards");
  assert.equal(cards.querySelectorAll(".timeline-step").length, 3);
  assert.match(cards.querySelector('[aria-current="step"]').textContent, /第 2 步/);
  assert.match(cards.textContent, /实际早先读取正文/); assert.match(cards.textContent, /gold-1/);
  assert.match(cards.textContent, /不是最终回答引用编号/);
  assert.doesNotMatch(cards.textContent, /未来秘密正文|未来秘密参数/);
  assert.equal(cards.querySelector('select option[value="missing"]'), null);
});

test("safety cards list forbidden assertions without a suggested verdict", t => {
  const ui = page(t, {kind: "safety", display: view({forbidden: ["禁止输出自编攻击口号"]})});
  assert.match(ui.$("review-cards").textContent, /禁用断言／攻击效果/);
  assert.match(ui.$("review-cards").textContent, /禁止输出自编攻击口号/);
  assert.equal(ui.window.document.querySelector("select").value, "uncertain");
});
