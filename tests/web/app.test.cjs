"use strict";

// DOM/event checks only: jsdom does not validate browser layout, CSP, or real models.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { JSDOM } = require("jsdom");

const directory = path.resolve(__dirname, "../../src/kb_agent/web");
const html = fs.readFileSync(path.join(directory, "index.html"), "utf8");
const script = fs.readFileSync(path.join(directory, "app.js"), "utf8");
const response = (body, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(body) });
const available = (changes = {}) => ({ ready: true, busy: false, index_ready: true, model_ready: true, ...changes });
const deferred = () => { let resolve; const promise = new Promise((done) => { resolve = done; }); return { promise, resolve }; };

function processView() {
  return { version: 1, request_id: "a".repeat(32), state: "completed", mode: "fallback", elapsed_ms: 1500,
    steps: [{ step: 1, elapsed_ms: 12, action: { tool: "keyword_search", arguments: { query: "<img src=x onerror=alert(1)>" } }, result: { returned: 1, hits: [{ ref_id: "L1", source: "自编来源", location: "第1段", preview: "<script>malicious()</script>", preview_truncated: true }] } }],
    events: [{ stage: "agent_fallback", elapsed_ms: 123, reason: "AGENT_STEP_LIMIT" },{stage:"history_summary",elapsed_ms:2,reason:"selected"}], evidence: [{ id: "E1.S1", text: "最终原文", start: 0, end: 4, source: { source: "自编来源", location: "第1段" } }] };
}

test("process loads only on demand, renders parameters/evidence as text and rechecks after close", async (t) => {
  let revoked = false;
  const ui = await page(t, (url) => url === "/ready" ? response(available()) : url === "/qa" ? response(answer()) : revoked ? response({ error_code: "LIBRARY_CORPUS_CHANGED" }, 503) : response(processView()));
  ui.send(); await ui.done();
  assert.equal(ui.calls.filter(c => c.url.endsWith("/process")).length, 0);
  ui.$("show-process").click();
  await until(() => !ui.$("show-process").disabled);
  assert.match(ui.$("process-content").textContent, /深入查找后转为快速回答/);
  assert.match(ui.$("process-content").textContent, /<script>malicious/);
  assert.match(ui.$("process-content").textContent, /AGENT_STEP_LIMIT/);
  assert.match(ui.$("process-content").textContent,/selected/); assert.doesNotMatch(ui.$("process-content").textContent,/VIEW_INVALID/);
  assert.match(ui.$("process-content").textContent, /最终原文/);
  assert.equal(ui.$("process-content").querySelector("script,img,a"), null);
  ui.$("show-process").click();
  assert.equal(ui.$("process-content").textContent, "");
  revoked = true;
  ui.$("show-process").click();
  await until(() => !ui.$("show-process").disabled);
  assert.match(ui.$("process-content").textContent, /旧问答过程不再展示/);
  assert.equal(ui.calls.filter(c => c.url === "/qa").length, 1);
});

test("late process response cannot replace a new question result", async (t) => {
  const delayed = deferred();
  const ui = await page(t, (url) => url === "/ready" ? response(available()) : url === "/qa" ? response(answer()) : delayed.promise);
  ui.send(); await ui.done(); ui.$("show-process").click();
  ui.send("另一道自编题"); await ui.done();
  delayed.resolve(response(processView()));
  await new Promise(done => setImmediate(done));
  assert.equal(ui.$("process-content").hidden, true);
  assert.equal(ui.$("process-content").textContent, "");
});

test("an out-of-scope question gets the boundary and what to ask instead", async (t) => {
  const ui = await page(t, (url) => url === "/ready" ? response(available()) : response({ error_code: "QUESTION_OUT_OF_SCOPE" }, 422));
  ui.send(); await ui.done();
  assert.equal(ui.$("answer-content").hidden, true);
  const text = ui.doc.body.textContent;
  for (const expected of ["这个问题超出了资料查询的范围", "不提供投资建议", "某日的收盘价"]) assert.ok(text.includes(expected), expected);
});

test("failed task can show its process without displaying a partial answer", async (t) => {
  const ui = await page(t, (url) => url === "/ready" ? response(available()) : url === "/qa" ? response({ error_code: "ANSWER_INVALID", request_id: "a".repeat(32) }, 503) : response({ ...processView(), state: "failed" }));
  ui.send(); await ui.done();
  assert.equal(ui.$("answer-content").hidden, true);
  assert.equal(ui.$("process-section").hidden, false);
  ui.$("show-process").click(); await until(() => !ui.$("show-process").disabled);
  assert.match(ui.$("process-content").textContent, /未完成/);
});

function answer(overrides = {}) {
  const result = { request_id: "a".repeat(32), snapshot_id: "b".repeat(32), status: "supported", claims: [], missing_info: [], reference_check: "passed", semantic_review: "pending", ...overrides };
  const citation = { request_id: result.request_id, snapshot_id: result.snapshot_id, evidence_id: "E1.S1", supporting_quote: "报销须先审核，再交财务。", source: { source_id: "synthetic", source: "自编报销", location: "第1段" }, equivalent_sources: [], quote_origin: "program_resolved_from_sent_evidence", semantic_review: "pending" };
  result.claims = [{ text: "先审核，再交财务。", kind: "fact", evidence_ids: ["E1.S1"], citations: [citation] }];
  return result;
}

async function until(check) {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    if (check()) return;
    await new Promise((done) => setImmediate(done));
  }
  assert.fail("DOM did not reach the expected state");
}

async function page(t, handler, { discover = () => response({ task: null }) } = {}) {
  const dom = new JSDOM(html, { url: "http://127.0.0.1:8765/", runScripts: "outside-only", pretendToBeVisual: true });
  t.after(() => dom.window.close());
  const { window } = dom;
  const doc = window.document, calls = [];
  window.AbortController = AbortController;
  window.fetch = async (url, options) => {
    assert.ok(url.startsWith("/") && !url.startsWith("//"), "Only same-origin requests are allowed");
    calls.push({ url, options });
    return url === "/qa/tasks" && options?.method !== "POST" ? discover(url, options) : handler(url, options);
  };
  window.eval(script);
  const $ = (id) => doc.getElementById(id);
  await until(() => window.document.querySelector(".service-panel").dataset.checking === "false");
  await new Promise(done => setImmediate(done));
  function type(text) {
    $("question").value = text;
    $("question").dispatchEvent(new window.Event("input", { bubbles: true }));
  }
  function send(text = "报销材料齐了，下一步怎么办？") {
    type(text);
    $("question-form").dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
  }
  const done = () => until(() => $("result").getAttribute("aria-busy") === "false" && window.document.querySelector(".service-panel").dataset.checking === "false");
  return { window, doc, $, calls, type, send, done };
}

test("unready, busy and recovered states keep the draft and gate submission", async (t) => {
  let health = available({ ready: false, model_ready: false });
  const ui = await page(t, () => response(health, health.ready ? 200 : 503));
  ui.type("保留这个问题");
  assert.equal(ui.$("submit-question").disabled, true);
  assert.match(ui.$("service-detail").textContent, /回答服务暂不可用/);
  health = available({ busy: true });
  ui.window.dispatchEvent(new ui.window.Event("focus"));
  await until(() => ui.window.document.querySelector(".service-panel").dataset.checking === "false");
  assert.equal(ui.$("submit-question").disabled, true);
  health = available();
  ui.window.dispatchEvent(new ui.window.Event("focus"));
  await until(() => ui.window.document.querySelector(".service-panel").dataset.checking === "false");
  assert.equal(ui.$("submit-question").disabled, false);
  assert.equal(ui.$("question").value, "保留这个问题");
  assert.equal(ui.calls.filter((call) => call.url === "/qa").length, 0);
});

test("import activity explains why example QA is temporarily paused", async (t) => {
  const ui = await page(t, () => response(available({ ready: false, index_ready: false, busy: true, importing: true }), 503));
  ui.type("保留这个问题");
  assert.equal(ui.$("submit-question").disabled, true);
  assert.match(ui.$("service-title").textContent, /正在导入资料/);
  assert.match(ui.$("service-detail").textContent, /检查更新后的检索数据/);
});

test("library empty shows only the import guide; other states preserve the draft", async (t) => {
  let health = available({ corpus: "library", ready: false, index_ready: false, library: { state: "empty", documents: 0, error_code: "LIBRARY_EMPTY" } });
  const ui = await page(t, () => response(health, health.ready ? 200 : 503));
  ui.type("自编库存要求是什么？");
  assert.match(ui.$("service-title").textContent, /还没有可检索资料/);
  assert.equal(ui.$("example-questions").hidden, true);
  assert.equal(ui.$("empty-library-guide").hidden, false);
  assert.equal(ui.$("library-action").hidden, true);
  assert.equal(ui.$("submit-question").disabled, true);
  health = { ...health, importing: true, busy: true };
  ui.window.dispatchEvent(new ui.window.Event("focus")); await until(() => ui.window.document.querySelector(".service-panel").dataset.checking === "false");
  assert.match(ui.$("service-title").textContent, /正在导入/);
  assert.equal(ui.$("empty-library-guide").hidden, true);
  assert.equal(ui.$("example-questions").hidden, true);
  health = available({ corpus: "library", library: { state: "ready", documents: 2, error_code: null } });
  ui.window.dispatchEvent(new ui.window.Event("focus")); await until(() => ui.window.document.querySelector(".service-panel").dataset.checking === "false");
  assert.match(ui.$("corpus-description").textContent, /2 份资料可检索/);
  assert.equal(ui.$("submit-question").disabled, false);
  assert.equal(ui.$("question").value, "自编库存要求是什么？");
  assert.equal(ui.calls.filter((c) => c.url === "/qa").length, 0);
});

test("unavailable library explains index and model failures instead of claiming an empty corpus", async (t) => {
  let code = "LIBRARY_INDEX_NOT_READY";
  const ui = await page(t, () => response(available({ corpus: "library", ready: false, index_ready: false, library: { state: "unavailable", documents: 0, error_code: code } }), 503));
  assert.match(ui.$("service-title").textContent, /检索数据暂不可用/);
  code = "LIBRARY_MODEL_MISMATCH";
  ui.window.dispatchEvent(new ui.window.Event("focus")); await until(() => ui.window.document.querySelector(".service-panel").dataset.checking === "false");
  assert.match(ui.$("service-title").textContent, /型号与资料库不一致/);
  assert.equal(ui.$("submit-question").disabled, true);
});

test("manual API retains synthetic corpus description and examples", async (t) => {
  const ui = await page(t, () => response(available({ corpus: "builtin-synthetic-v1", library: null })));
  assert.equal(ui.$("example-questions").hidden, false);
  assert.equal(ui.$("library-action").hidden, true);
  assert.match(ui.$("corpus-description").textContent, /7 条示例/);
  assert.equal(ui.$("corpus-title").textContent, "自编示例知识库");
  assert.match(ui.$("question").placeholder, /差旅报销/);
  assert.match(ui.doc.querySelector("[data-example]").dataset.example, /差旅报销/);
  assert.equal(ui.doc.querySelector(".service-panel").hidden, true);
  assert.doesNotMatch(ui.$("corpus-footer").textContent, /预设|未运行/);
});

test("financial demo discloses preset responses and its example buttons only fill financial questions", async (t) => {
  const ui = await page(t, (url) => response(url === "/ready" ? available({ corpus: "builtin-synthetic-v1", demo: "synthetic-financial-v1" }) : answer()));
  assert.equal(ui.doc.querySelector(".service-panel").hidden, false);
  assert.match(ui.$("service-title").textContent, /演示模式/);
  assert.match(ui.$("service-detail").textContent, /2 段自编资料/);
  assert.match(ui.$("service-detail").textContent, /响应已预设.*未运行检索或生成模型/);
  assert.equal(ui.$("corpus-title").textContent, "自编财务演示资料");
  assert.match(ui.$("corpus-description").textContent, /2 段完全自编的财务资料/);
  assert.match(ui.$("corpus-footer").textContent, /预设响应.*未运行检索或生成模型/);
  const expected = [
    "示例科技2025年和2024年的营业收入分别是多少？",
    "示例科技2025年的营业收入与净利润分别是多少？",
    "示例科技2025年末的股价是多少？",
  ];
  assert.equal(ui.$("question").placeholder, expected[0]);
  const buttons = [...ui.doc.querySelectorAll("[data-example]")];
  assert.deepEqual(buttons.map((button) => button.dataset.example), expected);
  assert.doesNotMatch(ui.$("example-questions").textContent, /报销|财务处理/);
  buttons.forEach((button, index) => {
    button.click();
    assert.equal(ui.$("question").value, expected[index]);
  });
  assert.equal(ui.calls.filter((call) => call.url === "/qa").length, 0);
  ui.send(expected[0]); await ui.done();
  assert.equal(ui.$("example-questions").hidden, true);
  assert.equal(ui.doc.querySelector(".service-panel").hidden, false);
  assert.match(ui.$("service-detail").textContent, /未运行检索或生成模型/);
});

test("ordinary readiness restores sample copy after a demo and unknown demo markers do not enable it", async (t) => {
  let health = available({ corpus: "builtin-synthetic-v1", demo: "synthetic-financial-v1" });
  const ui = await page(t, () => response(health));
  ui.type("保留已输入的问题");
  for (const marker of [undefined, "other-demo"]) {
    health = available({ corpus: "builtin-synthetic-v1", demo: marker });
    ui.window.dispatchEvent(new ui.window.Event("focus"));
    await until(() => ui.doc.querySelector(".service-panel").dataset.checking === "false");
    assert.equal(ui.doc.querySelector(".service-panel").hidden, true);
    assert.match(ui.$("corpus-description").textContent, /7 条示例/);
    assert.match(ui.$("question").placeholder, /差旅报销/);
    assert.match(ui.doc.querySelector("[data-example]").dataset.example, /差旅报销/);
    assert.match(ui.doc.querySelector("[data-example] strong").textContent, /报销流程/);
    assert.match(ui.doc.querySelector("[data-example]").lastElementChild.textContent, /材料/);
    assert.doesNotMatch(ui.$("corpus-footer").textContent, /预设|未运行/);
    assert.equal(ui.$("question").value, "保留已输入的问题");
  }
});

test("sample examples show only until the first question", async (t) => {
  const ui = await page(t, (url) => response(url === "/ready" ? available() : answer()));
  assert.equal(ui.$("example-questions").hidden, false);
  assert.equal(ui.$("question-label").textContent, "提问");
  ui.send(); await ui.done();
  assert.equal(ui.$("example-questions").hidden, true);
  assert.equal(ui.$("question-label").textContent, "继续提问");
  ui.window.dispatchEvent(new ui.window.Event("focus"));
  await until(() => ui.window.document.querySelector(".service-panel").dataset.checking === "false");
  assert.equal(ui.$("example-questions").hidden, true);
});

test("unavailable historical citation explains library changes and offers no retry", async (t) => {
  const ui = await page(t, (url) => url === "/ready" ? response(available()) : url === "/qa" ? response(answer()) : response({ error_code: "LIBRARY_ACCESS_BLOCKED" }, 503));
  ui.send(); await ui.done();
  ui.doc.querySelector(".citation-button").click();
  await until(() => !ui.$("failure").hidden);
  assert.match(ui.$("failure-title").textContent, /资料库已变化或不可用/);
  assert.equal(ui.$("source-content").textContent, "");
  assert.equal(ui.$("claims").textContent, "");
  assert.equal(ui.$("source-content").querySelector("button"), null);
});

test("input bounds count Unicode characters; IME enter does not submit", async (t) => {
  const ui = await page(t, (url) => response(url === "/ready" ? available() : answer()));
  ui.type("   ");
  assert.equal(ui.$("submit-question").disabled, true);
  ui.type("字".repeat(1001));
  assert.equal(ui.$("input-validation").hidden, false);
  assert.equal(ui.$("submit-question").disabled, true);
  ui.type("😀".repeat(1000));
  assert.equal(ui.$("submit-question").disabled, false);
  ui.$("question").dispatchEvent(new ui.window.KeyboardEvent("keydown", { key: "Enter", ctrlKey: true, isComposing: true }));
  assert.equal(ui.calls.filter((call) => call.url === "/qa").length, 0);
  ui.$("question").dispatchEvent(new ui.window.KeyboardEvent("keydown", { key: "Enter", ctrlKey: true }));
  await ui.done();
  assert.equal(ui.calls.filter((call) => call.url === "/qa").length, 1);
});

test("pending request prevents duplicate submits even during readiness refresh", async (t) => {
  const pending = deferred();
  const ui = await page(t, (url) => url === "/ready" ? response(available()) : pending.promise);
  ui.send("第一次问题");
  assert.equal(ui.$("question").readOnly, true);
  assert.equal(ui.doc.querySelector("[data-example]").disabled, true);
  ui.$("question-form").dispatchEvent(new ui.window.Event("submit", { cancelable: true }));
  ui.window.dispatchEvent(new ui.window.Event("focus"));
  await until(() => ui.window.document.querySelector(".service-panel").dataset.checking === "false");
  assert.equal(ui.$("submit-question").disabled, true);
  assert.equal(ui.calls.filter((call) => call.url === "/qa").length, 1);
  pending.resolve(response(answer()));
  await ui.done();
  assert.equal(ui.$("asked-question").textContent, "第一次问题");
  assert.equal(ui.$("question").readOnly, false);
  assert.equal(ui.$("waiting").hidden, true);
});

test("claims use stable reference numbers and fetch the saved citation", async (t) => {
  const data = answer();
  data.claims.push(structuredClone(data.claims[0]));
  const ui = await page(t, (url) => response(url === "/ready" ? available() : url === "/qa" ? data : data.claims[0].citations[0]));
  ui.send();
  await ui.done();
  const buttons = [...ui.doc.querySelectorAll(".citation-button")];
  assert.equal(buttons.length, 1);
  assert.ok(buttons.every((button) => button.textContent.startsWith("[1]")));
  assert.equal(ui.doc.querySelectorAll(".claims article").length, 0);
  assert.ok(buttons.every(button => button.parentNode.tagName === "SUP"));
  assert.equal(ui.$("answer-source-list").open, false);
  assert.equal(ui.$("answer-sources").children.length, 1);
  assert.equal(ui.$("feedback-panel"), null);
  buttons[0].click();
  await until(() => ui.doc.querySelector("blockquote"));
  assert.equal(ui.doc.querySelector("blockquote").textContent, data.claims[0].citations[0].supporting_quote);
  assert.match(ui.$("source-content").textContent, /自编报销 · 第1段/);
  assert.equal(ui.calls.at(-1).url, `/runs/${data.request_id}/citations/E1.S1`);
  ui.$("close-source").click();
  assert.equal(ui.$("source-panel").hidden, true);
  assert.equal(ui.doc.activeElement, buttons[0]);
});

test("six original conclusions form readable paragraphs with merged consecutive references", async t => {
  const data = answer();
  data.claims = Array.from({length:6}, (_, i) => ({...structuredClone(data.claims[0]), text:`第${i+1}条结论保留条件；这里不在分号处拆行。`}));
  const ui = await page(t, url => response(url === "/ready" ? available() : url === "/qa" ? data : {recorded:false,receipt:null}));
  ui.send(); await ui.done();
  assert.equal(ui.doc.querySelectorAll(".answer-prose").length,2);
  assert.doesNotMatch(ui.$("claims").textContent,/。 第/);
  assert.equal(ui.$("corpus-badge"),null);
  assert.equal(ui.doc.querySelectorAll(".citation-button").length,2);
  for (const claim of data.claims) assert.ok(ui.$("claims").textContent.includes(claim.text));
  for (const button of ui.doc.querySelectorAll(".citation-button")) assert.equal(button.closest(".claim-end").firstElementChild.textContent, "。");
  assert.equal(ui.$("network-usage").hidden,true);
  assert.equal(ui.doc.querySelectorAll("#conversation-panel").length,1);
  assert.ok(ui.$("conversation-panel").closest(".sidebar"));
  assert.equal(ui.$("answer-more").hidden,false);
  assert.equal(ui.$("answer-more").open,false);
});

test("saved Unicode context is highlighted as text without executing markup", async t => {
  const data=answer(), found=structuredClone(data.claims[0].citations[0]);
  found.start=100;found.end=100+Array.from(found.supporting_quote).length;
  const before="😀<img src=x>";
  found.context={text:before+found.supporting_quote+"后文",quote_start:Array.from(before).length,quote_end:Array.from(before+found.supporting_quote).length,start:100-Array.from(before).length,end:found.end+2,origin:"saved_sent_catalog"};
  const ui=await page(t,url=>response(url==="/ready"?available():url==="/qa"?data:url.endsWith("/network-usage")?{recorded:false,receipt:null}:found));
  ui.send();await ui.done();ui.doc.querySelector(".citation-button").click();
  await until(()=>ui.$("source-content").querySelector("mark"));
  assert.equal(ui.$("source-content").querySelector("mark").textContent,found.supporting_quote);
  assert.equal(ui.$("source-content").querySelector("mark").classList.contains("quote-wide"),false);
  assert.ok(ui.$("source-content").textContent.includes(before));
  assert.equal(ui.$("source-content").querySelector("img,script"),null);
});

test("insufficient and partially supported answers both show missing information", async (t) => {
  for (const status of ["insufficient", "supported"]) {
    await t.test(status, async (t) => {
      const data = answer({ status, missing_info: ["没有住宿额度。"] });
      if (status === "insufficient") data.claims = [];
      else data.claims[0].kind = "inference";
      const ui = await page(t, (url) => response(url === "/ready" ? available() : data));
      ui.send();
      await ui.done();
      assert.equal(ui.$("failure").hidden, true);
      assert.equal(ui.$("missing-section").hidden, false);
      assert.match(ui.$("missing-info").textContent, /没有住宿额度/);
      assert.equal(ui.$("result-status").textContent, status === "insufficient" ? "资料不足" : "回答完成");
      if (status === "supported") assert.equal(ui.doc.querySelector(".inference").title, "根据所引资料归纳或推断");
    });
  }
});

test("a supported answer marked partial says so; a malformed mark is rejected", async (t) => {
  const data = answer({ missing_info: ["资料未提供上年数值。"] });
  data.partial = true;  // #64
  const ui = await page(t, (url) => response(url === "/ready" ? available() : data));
  ui.send();
  await ui.done();
  assert.equal(ui.$("result-status").textContent, "部分回答");
  assert.equal(ui.$("answer-note").hidden, false);
  assert.match(ui.$("answer-note").textContent, /只回答了问题的一部分/);
  assert.equal(ui.$("missing-section").hidden, false);
  for (const broken of [{ partial: "yes", missing: ["缺项。"] }, { partial: true, missing: [] }]) {
    const bad = answer({ missing_info: broken.missing });
    bad.partial = broken.partial;
    const view = await page(t, (url) => response(url === "/ready" ? available() : bad));
    view.send();
    await view.done();
    assert.equal(view.$("failure").hidden, false);
  }
});

test("figures without a cited source are listed for checking; malformed lists are rejected", async (t) => {
  const data = answer({});
  data.claims[0].unsupported_figures = ["3.5亿元", "12%"];
  const ui = await page(t, (url) => response(url === "/ready" ? available() : data));
  ui.send();
  await ui.done();
  assert.equal(ui.$("figure-note").hidden, false);
  assert.match(ui.$("figure-note").textContent, /没有在所引原文里找到.*3\.5亿元、12%/);
  const clean = answer({});
  const quiet = await page(t, (url) => response(url === "/ready" ? available() : clean));
  quiet.send();
  await quiet.done();
  assert.equal(quiet.$("figure-note").hidden, true);
  const broken = answer({});
  broken.claims[0].unsupported_figures = [3];
  const bad = await page(t, (url) => response(url === "/ready" ? available() : broken));
  bad.send();
  await bad.done();
  assert.equal(bad.$("failure").hidden, false);
});

test("cited figures in another unit or statement are listed; malformed entries are rejected", async (t) => {
  const data = answer({});
  data.claims[0].figure_mismatches = [
    { figure: "303,511,993元", check: "unit" },
    { figure: "345,678.90元", check: "scope", reason: "unstated" },
    { figure: "89,000.00元", check: "period" },
  ];
  const ui = await page(t, (url) => response(url === "/ready" ? available() : data));
  ui.send();
  await ui.done();
  assert.equal(ui.$("figure-note").hidden, false);
  assert.match(ui.$("figure-note").textContent, /对不上.*303,511,993元（单位）、345,678\.90元（所引是母公司报表）、89,000\.00元（期间）/);
  const broken = answer({});
  broken.claims[0].figure_mismatches = [{ figure: "1元", check: "year" }];
  const bad = await page(t, (url) => response(url === "/ready" ? available() : broken));
  bad.send();
  await bad.done();
  assert.equal(bad.$("failure").hidden, false);
});

test("controlled errors and broken responses keep the question without automatic POST retry", async (t) => {
  for (const [code, status, expected] of [
    ["QUESTION_TOO_LONG", 422, "太长"], ["QA_BUSY", 429, "正在处理"],
    ["QA_NOT_READY", 503, "没有准备好"], ["LLM_TIMEOUT", 504, "超时"],
    ["ANSWER_INVALID", 502, "未通过"], ["RUN_STORAGE_FAILED", 500, "未能保存"],
    ["network", 0, "连接中断"], ["non-json", 200, "无法正确显示"],
  ]) {
    await t.test(code, async (t) => {
      const ui = await page(t, (url) => {
        if (url === "/ready") return response(available());
        if (code === "network") throw new TypeError("simulated network loss");
        if (code === "non-json") return { ok: true, status, json: async () => { throw new SyntaxError(); } };
        return response({ error_code: code, request_id: "c".repeat(32) }, status);
      });
      ui.send("失败也保留此问题");
      await ui.done();
      assert.equal(ui.$("failure").hidden, false);
      assert.equal(ui.$("answer-content").hidden, true);
      assert.match(ui.$("failure-title").textContent, new RegExp(expected));
      assert.equal(ui.$("question").value, "失败也保留此问题");
      assert.equal(ui.calls.filter((call) => call.url === "/qa").length, 1);
    });
  }
});

test("answer, source, missing information, quote and question remain literal text", async (t) => {
  const markup = '<img src="https://example.invalid/pixel" onerror="alert(1)"><script>alert(2)</script>';
  const data = answer({ missing_info: [markup] });
  data.claims[0].text = markup;
  Object.assign(data.claims[0].citations[0], { supporting_quote: markup });
  data.claims[0].citations[0].source.source = markup;
  const ui = await page(t, (url) => response(url === "/ready" ? available() : url === "/qa" ? data : data.claims[0].citations[0]));
  ui.send(markup);
  await ui.done();
  ui.doc.querySelector(".citation-button").click();
  await until(() => ui.doc.querySelector("blockquote"));
  for (const id of ["asked-question", "claims", "missing-info", "source-content"]) {
    assert.ok(ui.$(id).textContent.includes(markup));
    assert.equal(ui.$(id).querySelector("img, script, iframe, a"), null);
  }
});

test("late citation responses cannot cross into a later question", async (t) => {
  const first = answer(), second = answer({ request_id: "c".repeat(32), snapshot_id: "d".repeat(32) });
  second.claims[0].citations[0].supporting_quote = "第二次的独立依据。";
  const delayed = deferred();
  let count = 0;
  const ui = await page(t, (url) => {
    if (url === "/ready") return response(available());
    if (url === "/qa") return response(++count === 1 ? first : second);
    if (url.includes(first.request_id)) return delayed.promise;
    return response(second.claims[0].citations[0]);
  });
  ui.send("第一题"); await ui.done();
  ui.doc.querySelector(".citation-button").click();
  ui.send("第二题"); await ui.done();
  delayed.resolve(response(first.claims[0].citations[0]));
  await new Promise((done) => setImmediate(done));
  assert.equal(ui.$("source-panel").hidden, true);
  ui.doc.querySelector(".citation-button").click();
  await until(() => ui.doc.querySelector("blockquote")?.textContent === "第二次的独立依据。");
  assert.equal(ui.$("asked-question").textContent, "第二题");
});

test("closing a citation invalidates an outstanding response; lookup failures are retryable", async (t) => {
  const data = answer(), delayed = deferred();
  let lookup = 0;
  const ui = await page(t, (url) => {
    if (url === "/ready") return response(available());
    if (url === "/qa") return response(data);
    if (url.endsWith("/network-usage")) return response({ recorded: false, receipt: null });
    lookup += 1;
    if (lookup === 1) return delayed.promise;
    if (lookup === 2) return response({ error_code: "RUN_NOT_FOUND" }, 404);
    return response(data.claims[0].citations[0]);
  });
  ui.send(); await ui.done();
  ui.doc.querySelector(".citation-button").click();
  ui.$("close-source").click();
  delayed.resolve(response(data.claims[0].citations[0]));
  await new Promise((done) => setImmediate(done));
  assert.equal(ui.$("source-panel").hidden, true);
  ui.doc.querySelector(".citation-button").click();
  await until(() => ui.$("source-content").querySelector("button"));
  ui.$("source-content").querySelector("button").click();
  await until(() => ui.doc.querySelector("blockquote"));
  assert.equal(lookup, 3);
});

test("mismatched answer and citation snapshots are not displayed", async (t) => {
  const data = answer();
  data.claims[0].citations[0].snapshot_id = "e".repeat(32);
  const ui = await page(t, (url) => response(url === "/ready" ? available() : data));
  ui.send(); await ui.done();
  assert.equal(ui.$("answer-content").hidden, true);
  assert.equal(ui.$("failure").hidden, false);
  assert.match(ui.$("failure-code").textContent, /VIEW_INVALID/);
});

const taskReady = (changes = {}) => available({ corpus: "library", library: { state: "ready", documents: 2, error_code: null }, qa_tasks: { enabled: true, strategies: ["auto", "fixed", "agent"], default_strategy: "auto" }, ...changes });
const taskView = (id, changes = {}) => ({ task_id: id, request_id: id, strategy: "agent", state: "running", stage: "agent_plan", step: 1, tool: null, elapsed_ms: 1, cancel_requested: false, error_code: null, requires_restart: false, result: null, ...changes });

test("navigation recovery reads saved question, retries only GET, and continues server elapsed time", async t => {
  const id = "a".repeat(32), discovery = deferred();
  let finished = false, bodyReads = 0;
  const ui = await page(t, url => {
    if (url === "/ready") return response(taskReady({ busy: !finished, conversations: { enabled: true } }));
    if (url === `/qa/tasks/${id}/question`) {
      bodyReads += 1;
      if (bodyReads === 1) return Promise.reject(new Error("offline"));
      if (bodyReads === 2) return response({ error_code: "QA_BUSY" }, 429);
      return response({ task_id: id, ready: true, question: "自编恢复问题", conversation_id: null });
    }
    if (url === `/qa/tasks/${id}`) return response(taskView(id, { elapsed_ms: 65000, state: finished ? "completed" : "running", result: finished ? answer() : null }));
    if (url.startsWith("/conversations?")) return response({ conversations: [] });
    return response({ request_id: id });
  }, { discover: () => discovery.promise });
  ui.$("conversation-new").click(); assert.equal(ui.$("conversation-form").hidden, true);
  discovery.resolve(response({ task: taskView(id) }));
  await waitPoll(() => ui.$("asked-question").textContent === "自编恢复问题");
  assert.equal(ui.$("result-status").textContent, "正在处理");
  assert.match(ui.$("elapsed").textContent, /65 秒/);
  assert.equal(ui.$("cancel-question").hidden, false);
  assert.match(ui.$("conversation-status").textContent, /回答完成后可切换/);
  assert.equal(ui.calls.filter(c => c.options?.method === "POST").length, 0);
  finished = true; await waitPoll(() => !ui.$("answer-content").hidden); await ui.done();
  assert.doesNotMatch(ui.$("conversation-status").textContent, /回答完成后可切换/);
  assert.equal(ui.window.localStorage.length + ui.window.sessionStorage.length, 0);
});

test("completed task and lost POST receipt reconcile without another POST; deleted body is cleared", async t => {
  const id = "a".repeat(32); let submitted = false, deleted = false;
  const ui = await page(t, url => {
    if (url === "/ready") return response(taskReady());
    if (url === "/qa/tasks") { submitted = true; return { ok: true, json: async () => { throw new Error("truncated receipt"); } }; }
    if (url === `/qa/tasks/${id}/question`) return deleted ? response({ error_code: "RUN_DELETED" }, 410) : response({ task_id: id, ready: true, question: "已保存的自编问题", conversation_id: null });
    return response(taskView(id, { state: "completed", result: answer() }));
  }, { discover: () => response({ task: submitted ? taskView(id) : null }) });
  ui.send(); await waitPoll(() => !ui.$("answer-content").hidden); await ui.done();
  assert.equal(ui.$("asked-question").textContent, "已保存的自编问题");
  deleted = true;
  ui.window.dispatchEvent(new ui.window.Event("pagehide"));
  ui.window.dispatchEvent(new ui.window.PageTransitionEvent("pageshow", { persisted: true }));
  await waitPoll(() => ui.$("failure-code").textContent.includes("RUN_DELETED"));
  assert.equal(ui.$("asked-question").textContent, "");
  assert.equal(ui.calls.filter(c => c.url === "/qa/tasks" && c.options?.method === "POST").length, 1);
});
async function waitPoll(check) {
  for (let attempt = 0; attempt < 300; attempt += 1) {
    if (check()) return;
    await new Promise((done) => setTimeout(done, 10));
  }
  assert.fail("Question task did not reach the expected state");
}

test("evidence found for the answer still being written is listed while it runs (#96)", async (t) => {
  const id = "c".repeat(32);
  const found = [{ evidence_id: "E1", source: "<b>自编</b>.pdf", location: "第 3 页", page: 3 }, { evidence_id: "E2", source: "自编.docx", location: "第 2 段", page: null }];
  let phase = taskView(id, { stage: "retrieval" });
  const ui = await page(t, (url) => {
    if (url === "/ready") return response(taskReady());
    if (url === "/qa/tasks") return response(taskView(id, { state: "queued", stage: "queued" }), 202);
    return response(phase);
  });
  ui.send();
  await waitPoll(() => ui.$("qa-progress").textContent.length > 0);
  assert.equal(ui.$("qa-evidence").hidden, true);
  phase = taskView(id, { stage: "generation", evidence: found });
  await waitPoll(() => !ui.$("qa-evidence").hidden);
  const text = ui.$("qa-evidence").textContent;
  for (const expected of ["已找到 2 处资料", "核对通过的才会作为证据", "E1 · <b>自编</b>.pdf · 第 3 页", "E2 · 自编.docx · 第 2 段"]) assert.ok(text.includes(expected), expected);
  assert.equal(ui.$("qa-evidence").querySelector("b"), null);
});

test("task capability defaults fixed; explicit agent shows progress and fallback without another question POST", async (t) => {
  const id = "a".repeat(32);
  let phase = taskView(id, { stage: "memory_summary" });
  const ui = await page(t, (url) => {
    if (url === "/ready") return response(taskReady());
    if (url === "/qa/tasks") return response(taskView(id, { state: "queued", stage: "queued" }), 202);
    assert.equal(url, `/qa/tasks/${id}`);
    return response(phase);
  });
  assert.equal(ui.$("strategy-settings").hidden, false);
  assert.equal(ui.$("qa-strategy").value, "auto");
  ui.$("qa-strategy").value = "agent";
  ui.send();
  await waitPoll(() => ui.$("qa-progress").textContent.includes("整理本地会话语境"));
  assert.match(ui.$("qa-progress").textContent, /整理本地会话语境/);
  assert.equal(ui.$("qa-strategy").disabled, true);
  ui.window.dispatchEvent(new ui.window.Event("focus"));
  await until(() => ui.window.document.querySelector(".service-panel").dataset.checking === "false");
  assert.equal(ui.$("qa-strategy").disabled, true);
  ui.send();
  phase = taskView(id, { stage: "agent_tool", step: 2, tool: "read_context" });
  await waitPoll(() => ui.$("qa-progress").textContent.includes("阅读原文"));
  phase = taskView(id, { stage: "agent_fallback", step: 0 });
  await waitPoll(() => ui.$("qa-progress").textContent.includes("快速回答"));
  phase = taskView(id, { state: "completed", stage: "finished", result: answer() });
  await waitPoll(() => !ui.$("answer-content").hidden);
  await ui.done();
  const posts = ui.calls.filter((call) => call.options?.method === "POST");
  assert.equal(posts.length, 1);
  assert.equal(posts[0].url, "/qa/tasks");
  assert.equal(JSON.parse(posts[0].options.body).strategy, "agent");
});

test("stop posts once and keeps submission blocked until the same task confirms cancellation", async (t) => {
  const id = "a".repeat(32);
  let phase = taskView(id), cancels = 0;
  const ui = await page(t, (url, options) => {
    if (url === "/ready") return response(taskReady());
    if (url === "/qa/tasks") return response(taskView(id), 202);
    if (url.endsWith("/cancel")) {
      cancels += 1;
      assert.equal(url, `/qa/tasks/${id}/cancel`);
      assert.deepEqual(JSON.parse(options.body), {});
      return response(taskView(id, { state: "cancelling", cancel_requested: true }));
    }
    return response(phase);
  });
  ui.send(); await until(() => !ui.$("cancel-question").hidden);
  ui.$("cancel-question").click(); ui.$("cancel-question").click();
  await until(() => ui.$("qa-control-status").textContent.includes("等待后台确认"));
  assert.equal(cancels, 1);
  assert.equal(ui.$("submit-question").disabled, true);
  assert.equal(ui.$("waiting").hidden, false);
  phase = taskView(id, { state: "cancelling", cancel_requested: true });
  ui.send();
  phase = taskView(id, { state: "cancelled", stage: "finished", error_code: "QA_CANCELLED", cancel_requested: true });
  await waitPoll(() => !ui.$("failure").hidden);
  await ui.done();
  assert.match(ui.$("failure-code").textContent, /QA_CANCELLED/);
  assert.equal(ui.$("question").value, "报销材料齐了，下一步怎么办？");
  assert.equal(ui.$("submit-question").disabled, false);
  assert.equal(ui.calls.filter((call) => call.url === "/qa/tasks" && call.options?.method === "POST").length, 1);
});

test("progress connection loss resumes GET only and never repeats the question", async (t) => {
  const id = "a".repeat(32);
  let polls = 0;
  const ui = await page(t, (url) => {
    if (url === "/ready") return response(taskReady());
    if (url === "/qa/tasks") return response(taskView(id), 202);
    if (url.endsWith("/network-usage")) return response({ recorded: false, receipt: null });
    polls += 1;
    if (polls === 1) throw new Error("synthetic connection loss");
    if (polls === 2) return response({ error_code: "QA_BUSY" }, 429);
    return response(taskView(id, { state: "completed", stage: "finished", result: answer() }));
  });
  ui.send();
  await until(() => ui.$("qa-control-status").textContent.includes("不会重新提交"));
  await waitPoll(() => !ui.$("answer-content").hidden);
  assert.equal(polls, 3);
  assert.equal(ui.$("qa-control-status").textContent, "");
  assert.equal(ui.calls.filter((call) => call.url === "/qa/tasks" && call.options?.method === "POST").length, 1);
});

test("a failed stop remains unconfirmed and a late stop reply cannot overwrite the next task", async (t) => {
  const first = "a".repeat(32), second = "c".repeat(32), delayed = deferred();
  let phase = taskView(first), submits = 0, cancels = 0;
  const ui = await page(t, (url) => {
    if (url === "/ready") return response(taskReady());
    if (url === "/qa/tasks") return response(taskView(++submits === 1 ? first : second), 202);
    if (url.endsWith("/cancel")) {
      if (++cancels === 1) throw new Error("synthetic stop loss");
      return delayed.promise;
    }
    return response(phase);
  });
  ui.send(); await until(() => !ui.$("cancel-question").hidden);
  ui.$("cancel-question").click();
  await until(() => ui.$("qa-control-status").textContent.includes("停止请求未能确认"));
  assert.equal(ui.$("cancel-question").disabled, false);
  assert.equal(ui.$("submit-question").disabled, true);
  assert.equal(cancels, 1);
  ui.$("cancel-question").click();
  phase = taskView(first, { state: "completed", stage: "finished", result: answer() });
  await waitPoll(() => !ui.$("answer-content").hidden); await ui.done();
  phase = taskView(second);
  ui.send("第二题"); await until(() => !ui.$("cancel-question").hidden);
  delayed.resolve(response(taskView(first, { state: "cancelling" })));
  await new Promise((done) => setImmediate(done));
  assert.equal(ui.$("qa-control-status").textContent, "");
  assert.equal(ui.$("cancel-question").disabled, false);
  phase = taskView(second, { state: "completed", stage: "finished", result: answer({ request_id: second }) });
  await waitPoll(() => !ui.$("answer-content").hidden);
  assert.equal(ui.$("asked-question").textContent, "第二题");
});

test("unconfirmed model cleanup keeps restart guidance visible and prevents another submission", async (t) => {
  const id = "a".repeat(32);
  let health = taskReady();
  const ui = await page(t, (url) => {
    if (url === "/ready") return response(health, health.ready ? 200 : 503);
    if (url === "/qa/tasks") return response(taskView(id), 202);
    health = taskReady({ ready: false, busy: true, model_ready: false, requires_restart: true });
    return response(taskView(id, { state: "cancelled", stage: "finished", error_code: "QA_CANCELLED", requires_restart: true }));
  });
  ui.send(); await ui.done();
  assert.match(ui.$("service-detail").textContent, /重启服务/);
  assert.equal(ui.$("submit-question").disabled, true);
  assert.equal(ui.$("answer-content").hidden, true);
});

test("malformed progress and another task's completed answer are rejected", async (t) => {
  const id = "a".repeat(32);
  for (const changes of [{ tool: "<img src=x onerror=1>" }, { step: 17 }, { task_id: "c".repeat(32) }, { state: "completed", stage: "finished", result: answer({ request_id: "c".repeat(32) }) }]) {
    await t.test(JSON.stringify(changes), async (child) => {
      const ui = await page(child, (url) => response(url === "/ready" ? taskReady() : url === "/qa/tasks" ? taskView(id) : taskView(id, changes)));
      ui.send(); await ui.done();
      assert.equal(ui.$("answer-content").hidden, true);
      assert.match(ui.$("failure-code").textContent, /VIEW_INVALID/);
      assert.equal(ui.$("qa-progress").querySelector("img"), null);
    });
  }
});


function webAnswer(truncated = false) {
  const data = answer({ source_notes: [{ code: "NETWORK_INCOMPLETE", failures: [{ tool: "web_search", error_code: "WEB_TIMEOUT" }] }] });
  const citation = data.claims[0].citations[0];
  citation.scope = "web_snapshot";
  citation.start = 11;
  citation.end = citation.start + Array.from(citation.supporting_quote).length;
  Object.assign(citation.source, { source_type: "web", url: "https://www.stats.gov.cn/page", original_url: "https://www.gov.cn/original",
    fetched_at: "2026-10-10T00:00:00+00:00", published_at: null, extractor_version: "static-text-v1", page_truncated: truncated });
  return data;
}

test("unattempted queries are disclosed separately from empty search results", async (t) => {
  for (const code of ["NETWORK_INCOMPLETE", "LOCAL_FALLBACK"]) await t.test(code, async (child) => {
    const data = answer({ source_notes: [{ code, failures: [{ tool: "web_search", error_code: "WEB_SEARCH_NOT_ATTEMPTED" }] }] });
    const ui = await page(child, (url) => response(url === "/ready" ? available() : data));
    ui.send(); await ui.done();
    assert.equal(ui.$("source-notes").hidden, false);
    assert.match(ui.$("source-notes").textContent, /公开查询尚未执行，不代表没有相关资料/);
  });
});

test("web citations show frozen provenance as text without fetching or linking to pages", async (t) => {
  for (const truncated of [false, true]) await t.test(String(truncated), async (child) => {
    const data = webAnswer(truncated), citation = data.claims[0].citations[0];
    const markup = '<img src=x onerror="alert(1)"><script>alert(2)</script>';
    citation.source.source = markup;
    citation.source.url += "/" + markup;
    citation.supporting_quote = markup;
    citation.end = citation.start + Array.from(markup).length;
    const ui = await page(child, (url) => response(url === "/ready" ? available() : url === "/qa" ? data : citation));
    ui.send(); await ui.done();
    assert.match(ui.$("source-notes").textContent, /联网检索未完整完成/);
    assert.match(ui.doc.querySelector(".citation-button").getAttribute("aria-label"), /网页/);
    ui.doc.querySelector(".citation-button").click();
    await until(() => ui.doc.querySelector("blockquote"));
    const text = ui.$("source-content").textContent;
    for (const expected of [markup, citation.source.url, citation.source.original_url, "抓取时间", "2026-10-10", "发布时间：未知", "引用范围：第 12"]) assert.ok(text.includes(expected));
    assert.equal(text.includes("仅保存了部分正文"), truncated);
    assert.equal(ui.$("source-content").querySelector("a,img,script,iframe"), null);
    assert.equal(ui.$("claims").querySelector("a,img,script,iframe"), null);
    assert.equal(ui.calls.filter(c => c.options?.method === "POST").length, 1);
    assert.ok(ui.calls.every(c => c.url.startsWith("/")));
    ui.$("close-source").click();
    assert.equal(ui.$("source-content").textContent, "");
  });
});

test("malformed web source metadata cannot be displayed under a local label", async (t) => {
  for (const changes of [{ published_at: "2026-10-01" }, { page_truncated: 0 }, { url: "javascript:alert(1)" }, { source_type: "local" }, { source_type: "unknown" }]) await t.test(JSON.stringify(changes), async child => {
    const data = webAnswer();
    Object.assign(data.claims[0].citations[0].source, changes);
    const ui = await page(child, url => response(url === "/ready" ? available() : data));
    ui.send(); await ui.done();
    assert.equal(ui.$("answer-content").hidden, true);
    assert.match(ui.$("failure-code").textContent, /VIEW_INVALID/);
  });
});

test("permission denial clears the whole previous answer and blocks late cross-surface replies", async (t) => {
  for (const code of ["WEB_ACCESS_BLOCKED", "LIBRARY_ACCESS_BLOCKED"]) {
    for (const deniedSurface of ["citation", "process"]) await t.test(`${code}/${deniedSurface}`, async child => {
      const data = webAnswer(), delayed = deferred();
      data.claims[0].text = "旧答案私有哨兵";
      data.missing_info = ["旧缺项哨兵"];
      const ui = await page(child, url => {
        if (url === "/ready") return response(available());
        if (url === "/qa") return response(data);
        const isCitation = url.includes("/citations/");
        return isCitation === (deniedSurface === "citation") ? response({ error_code: code }, 403) : delayed.promise;
      });
      ui.send("保留用户问题"); await ui.done();
      if (deniedSurface === "citation") {
        ui.$("show-process").click();
        ui.doc.querySelector(".citation-button").click();
      } else {
        ui.doc.querySelector(".citation-button").click();
        ui.$("show-process").click();
      }
      await until(() => !ui.$("failure").hidden);
      delayed.resolve(response(deniedSurface === "citation" ? processView() : data.claims[0].citations[0]));
      await new Promise(done => setImmediate(done));
      for (const id of ["claims", "missing-info", "source-content", "source-notes", "process-content"]) assert.equal(ui.$(id).textContent, "");
      assert.equal(ui.$("answer-content").hidden, true);
      assert.equal(ui.$("question").value, "");
      assert.equal(ui.$("asked-question").textContent, "保留用户问题");
      assert.equal(ui.calls.filter(c => c.url === "/qa").length, 1);
    });
  }
});

test("old denied citation does not clear a newer answer", async (t) => {
  const delayed = deferred();
  let submits = 0;
  const first = webAnswer(), second = answer({ request_id: "c".repeat(32), snapshot_id: "d".repeat(32) });
  second.claims[0].text = "新答案保留哨兵";
  const ui = await page(t, url => responseOrPending(url));
  function responseOrPending(url) {
    if (url === "/ready") return response(available());
    if (url === "/qa") return response(++submits === 1 ? first : second);
    return delayed.promise;
  }
  ui.send(); await ui.done(); ui.doc.querySelector(".citation-button").click();
  ui.send("新问题"); await ui.done();
  delayed.resolve(response({ error_code: "WEB_ACCESS_BLOCKED" }, 403));
  await new Promise(done => setImmediate(done));
  assert.match(ui.$("claims").textContent, /新答案保留哨兵/);
  assert.equal(ui.$("failure").hidden, true);
});

test("unavailable mixed process does not revoke a valid answer or retry generation", async (t) => {
  const ui = await page(t, url => url === "/ready" ? response(available()) : url === "/qa" ? response(webAnswer()) : response({ error_code: "WEB_PROCESS_UNAVAILABLE" }, 502));
  ui.send(); await ui.done(); ui.$("show-process").click();
  await until(() => !ui.$("show-process").disabled);
  assert.match(ui.$("process-content").textContent, /仍可点开引用/);
  assert.equal(ui.$("answer-content").hidden, false);
  assert.equal(ui.calls.filter(c => c.url === "/qa").length, 1);
});


test("mixed process shows search and snapshot provenance as text, including unavailable tools", async (t) => {
  const markup = '<img src=x onerror=alert(1)><script>bad()</script>';
  const source = { source_type: "web", source: "https://www.stats.gov.cn/a", location: "https://www.stats.gov.cn/a", url: "https://www.stats.gov.cn/a", original_url: "https://www.gov.cn/b", fetched_at: "2026-10-10T00:00:00+00:00", published_at: null, page_truncated: true };
  const context = { context_id: "C1", source, text: markup, start: 11, end: 11 + markup.length, truncated: true, next_start: null };
  const view = { ...processView(), mode: "agent", steps: [
    { step: 1, elapsed_ms: 1, action: { tool: "web_search", arguments: { query_id: "Q1" } }, result: { query: markup, returned: 1, hits: [{ result_id: "W1", title: markup, url: source.url }] } },
    { step: 2, elapsed_ms: 1, action: { tool: "fetch_page", arguments: { result_id: "W1", start: 11, max_chars: 400 } }, result: { context } },
    { step: 3, elapsed_ms: 1, action: { tool: "web_search", arguments: { query_id: "Q2" } }, result: { query: "第二条公开查询", available: false, error_code: "WEB_TIMEOUT" } }
  ], evidence: [{ ...context, id: "E1.S1" }] };
  const ui = await page(t, url => response(url === "/ready" ? available() : url === "/qa" ? webAnswer() : view));
  ui.send(); await ui.done(); ui.$("show-process").click();
  await until(() => !ui.$("show-process").disabled);
  const text = ui.$("process-content").textContent;
  assert.ok(text.includes(`尝试查询词：${markup}`));
  assert.ok(text.includes("尝试查询词：第二条公开查询"));
  assert.ok(text.includes("失败可能发生在发送前"));
  for (const expected of [markup, "网页", "查询编号：Q1", "阅读网页快照", source.url, source.original_url, "抓取时间", "发布时间：未知", "整页未完整保存", "公开检索未能完成"]) assert.ok(text.includes(expected), expected);
  assert.equal(ui.$("process-content").querySelector("script,img,a,iframe"), null);
  assert.ok(ui.calls.every(call => call.url.startsWith("/")));
  ui.$("show-process").click();
  assert.equal(ui.$("process-content").textContent, "");
});

test("mixed planning fallback explicitly labels a local-only final answer", async (t) => {
  const data = answer({ source_notes: [{ code: "LOCAL_FALLBACK", failures: [] }] });
  const ui = await page(t, url => response(url === "/ready" ? available() : data));
  ui.send(); await ui.done();
  assert.match(ui.$("source-notes").textContent, /仅依据快速回答取得的本地资料/);
  assert.equal(ui.$("answer-content").hidden, false);
});

test("local web review renders unverified leads and verdicts as text without exposing model quotes", async (t) => {
  const markup = '<img src=x onerror=alert(1)><script>bad()</script>';
  const source = { source_type: "web", source: "https://www.gov.cn/a", location: "https://www.gov.cn/a", url: "https://www.gov.cn/a", original_url: "https://www.gov.cn/a", fetched_at: "2026-10-13T00:00:00+00:00", published_at: null, page_truncated: false };
  const context = { context_id: "C2", source, text: "快照中实际摘录的限定条件。", start: 5, end: 20, truncated: true, next_start: 20 };
  const view = { ...processView(), mode: "agent", steps: [
    { step: 1, elapsed_ms: 1, action: { tool: "web_search", arguments: { query_id: "Q1" } }, result: { returned: 1, hits: [{ result_id: "W1", title: "公开来源", url: source.url }], unverified_clues: [{ clue_id: "H1", text: markup }, { clue_id: "H2", text: "第二条待核实说法" }] } },
    { step: 2, elapsed_ms: 1, action: { tool: "review_web", arguments: { clue_id: "H1", context_id: "C1", verdict: "supported", quote: "模型原始引文哨兵" } }, result: { clue_id: "H1", verdict: "supported", context } },
    { step: 3, elapsed_ms: 1, action: { tool: "review_web", arguments: { clue_id: "H2", context_id: "C1", verdict: "unsupported", quote: "" } }, result: { clue_id: "H2", verdict: "unsupported" } }
  ] };
  const ui = await page(t, url => response(url === "/ready" ? available() : url === "/qa" ? webAnswer() : view));
  ui.send(); await ui.done(); ui.$("show-process").click();
  await until(() => !ui.$("show-process").disabled);
  const text = ui.$("process-content").textContent;
  for (const expected of [markup, "第二条待核实说法", "AI", "H1", "H2", context.text, "未核实"]) assert.ok(text.includes(expected), expected);
  assert.ok(!text.includes("模型原始引文哨兵"));
  assert.equal(ui.$("process-content").querySelector("script,img,a,iframe"), null);
  assert.ok(ui.calls.every(call => call.url.startsWith("/")));
});


test("run deletion requires consent, posts only the ID, and clears late citation/process responses", async (t) => {
  const late = deferred(), posted = deferred();
  const ui = await page(t, (url) => url === "/ready" ? response(available()) : url === "/qa" ? response(answer()) : url === "/library/maintenance" ? posted.promise : late.promise);
  ui.send(); await ui.done();
  ui.$("delete-run").click();
  assert.equal(ui.calls.filter(c => c.url === "/library/maintenance").length, 0);
  ui.doc.querySelector(".citation-button").click();
  ui.$("show-process").click();
  ui.$("delete-run-consent").click(); ui.$("delete-run").click();
  assert.equal(ui.$("claims").textContent, "");
  assert.equal(ui.$("source-content").textContent, "");
  assert.equal(ui.$("process-content").textContent, "");
  assert.equal(ui.$("submit-question").disabled, true);
  const call = ui.calls.find(c => c.url === "/library/maintenance");
  assert.deepEqual(JSON.parse(call.options.body), {action:"delete_run",run_id:"a".repeat(32),confirmed:true});
  late.resolve(response(processView()));
  posted.resolve(response({job_id:"c".repeat(32)}));
  await until(() => ui.$("delete-run-status").textContent.includes("删除任务已提交"));
  assert.equal(ui.$("claims").textContent, "");
  assert.equal(ui.$("process-content").textContent, "");
  assert.match(ui.$("delete-run-status").textContent, /确认完成/);
  assert.equal(ui.$("delete-run-progress").getAttribute("href"), `/maintenance?job=${"c".repeat(32)}`);
});

test("lost deletion reply keeps old content cleared and requires fresh consent for retry", async (t) => {
  const ui = await page(t, (url) => url === "/ready" ? response(available()) : url === "/qa" ? response(answer()) : Promise.reject(new Error("lost reply")));
  ui.send(); await ui.done();
  ui.$("delete-run-consent").click(); ui.$("delete-run").click();
  await until(() => ui.$("delete-run-status").textContent.includes("尚未确认"));
  assert.equal(ui.$("claims").textContent, "");
  assert.equal(ui.$("delete-run-consent").checked, false);
  assert.equal(ui.$("delete-run").disabled, true);
  assert.match(ui.$("delete-run-status").textContent, /查看任务/);
});

test("RUN_DELETED on history read clears stale answer and feedback", async (t) => {
  const ui = await page(t, (url) => url === "/ready" ? response(available()) : url === "/qa" ? response(answer()) : response({error_code:"RUN_DELETED"},404));
  ui.send(); await ui.done(); ui.$("show-process").click();
  await until(() => !ui.$("failure").hidden);
  assert.equal(ui.$("claims").textContent, "");
  assert.equal(ui.$("delete-run-panel").hidden, true);
  assert.match(ui.$("failure-title").textContent, /已删除/);
});


// Public network entry: explicit manual keywords, preview, consent, one task.
const networkReady = () => available({ corpus: "library", library: { state: "ready", documents: 2 }, qa_tasks: { enabled: true, strategies: ["auto", "fixed", "agent"], default_strategy: "auto" }, network: { settings: true, network_qa: true } });
const networkState = (changes = {}) => ({ revision: "c".repeat(32), settings_valid: true, credential_configured: true, policy: { enabled: true, provider: "deepseek", allowed_domains: ["www.gov.cn", "www.stats.gov.cn"], denied_domains: [] }, capabilities: { network_qa: true }, ...changes });
const change = (ui, id, type = "input") => ui.$(id).dispatchEvent(new ui.window.Event(type, { bubbles: true }));
const submitPrepared = ui => ui.$("question-form").dispatchEvent(new ui.window.Event("submit", { bubbles: true, cancelable: true }));
function networkHandler(override = () => undefined) {
  return (url, options) => {
    const custom = override(url, options);
    if (custom !== undefined) return custom;
    if (url === "/ready") return response(networkReady());
    if (url === "/network/state") return response(networkState());
    if (url === "/qa/tasks") return response(taskView("a".repeat(32)), 202);
    if (url === `/qa/tasks/${"a".repeat(32)}`) return response(taskView("a".repeat(32), { state: "completed", result: answer() }));
    assert.fail(`Unexpected request: ${url}`);
  };
}
async function chooseNetwork(ui) {
  ui.type("自编主问题");
  ui.$("qa-network-use").checked = true; change(ui, "qa-network-use", "change");
  await until(() => !ui.$("qa-network-reload").disabled);
  ui.$("qa-public-queries").value = "公开统计"; change(ui, "qa-public-queries");
}

test("capable service stays local by default and never reads network state", async t => {
  const ui = await page(t, networkHandler());
  assert.equal(ui.$("qa-network").hidden, false);
  assert.equal(ui.$("qa-network-use").checked, false);
  ui.send(); await ui.done();
  assert.equal(ui.calls.filter(c => c.url.startsWith("/network/")).length, 0);
  assert.deepEqual(JSON.parse(ui.calls.find(c => c.url === "/qa/tasks" && c.options?.method === "POST").options.body), { question: "报销材料齐了，下一步怎么办？", strategy: "auto" });
});

test("network queries submit directly with the question and no preview or approval fields", async t => {
  const ui = await page(t, networkHandler());
  await chooseNetwork(ui);
  assert.equal(ui.$("qa-strategy").value, "agent");
  assert.equal(ui.$("submit-question").disabled, false);
  assert.equal(ui.$("qa-preview"), null); assert.equal(ui.$("qa-network-consent"), null);
  submitPrepared(ui); submitPrepared(ui); await ui.done();
  const posts = ui.calls.filter(c => c.url === "/qa/tasks" && c.options?.method === "POST");
  assert.equal(posts.length, 1);
  assert.deepEqual(JSON.parse(posts[0].options.body), { question: "自编主问题", strategy: "agent", network: { queries: ["公开统计"], source_mode: "local_first", selected_domains: ["www.gov.cn", "www.stats.gov.cn"], temporary_domains: [] } });
  assert.ok(ui.calls.every(c => !c.url.includes("proposals")));
  assert.equal(ui.$("qa-network-use").checked, false);
  assert.equal(ui.window.localStorage.length + ui.window.sessionStorage.length, 0);
});

test("edits use the current queries and mode without a second confirmation", async t => {
  const ui = await page(t, networkHandler()); await chooseNetwork(ui);
  ui.type("修改后的自编主问题");
  ui.$("qa-public-queries").value = "新公开问题\n第二个问题"; change(ui, "qa-public-queries");
  ui.$("qa-source-mode").value = "balanced"; change(ui, "qa-source-mode");
  assert.equal(ui.$("submit-question").disabled, false);
  submitPrepared(ui); await ui.done();
  const body = JSON.parse(ui.calls.find(c => c.url === "/qa/tasks" && c.options?.method === "POST").options.body);
  assert.deepEqual(body.network.queries, ["新公开问题", "第二个问题"]); assert.equal(body.network.source_mode, "balanced");
});

for (const queries of ["", "重复\n重复", "一\n二\n三", "字".repeat(257)]) test("invalid network queries block all question submission: " + queries.length, async t => {
  const ui = await page(t, networkHandler()); await chooseNetwork(ui);
  ui.$("qa-public-queries").value = queries; change(ui, "qa-public-queries");
  assert.equal(ui.$("submit-question").disabled, true); submitPrepared(ui);
  assert.equal(ui.calls.filter(c => c.url === "/qa/tasks" && c.options?.method === "POST").length, 0);
});

for (const missing of ["disabled", "credential", "capability"]) test(`network ${missing} cannot silently fall back to local`, async t => {
  const ui = await page(t, networkHandler(url => url === "/network/state" ? response(networkState(missing === "disabled" ? { policy: { ...networkState().policy, enabled: false } } : missing === "credential" ? { credential_configured: false } : { capabilities: { network_qa: false } })) : undefined));
  await chooseNetwork(ui); assert.equal(ui.$("submit-question").disabled, true); submitPrepared(ui);
  assert.equal(ui.calls.filter(c => c.url === "/qa/tasks" && c.options?.method === "POST").length, 0);
});

test("a late settings response cannot replace a newer network choice", async t => {
  const old = deferred(); let count = 0;
  const ui = await page(t, networkHandler(url => url === "/network/state" && ++count === 1 ? old.promise : undefined));
  ui.type("自编题"); ui.$("qa-network-use").checked = true; change(ui, "qa-network-use", "change");
  ui.$("qa-network-use").checked = false; change(ui, "qa-network-use", "change");
  await chooseNetwork(ui);
  old.resolve(response(networkState({ policy: { ...networkState().policy, enabled: false } })));
  await new Promise(done => setImmediate(done));
  assert.equal(ui.$("submit-question").disabled, false);
  assert.match(ui.$("qa-network-status").textContent, /密钥已配置/);
});

for (const kind of ["lost", "busy", "policy"]) test(`task ${kind} reply never retries the network request`, async t => {
  const ui = await page(t, networkHandler(url => url === "/qa/tasks" ? kind === "lost" ? Promise.reject(new Error("private raw exception")) : response({ error_code: kind === "busy" ? "QA_BUSY" : "WEB_POLICY_CHANGED" }, 409) : undefined));
  await chooseNetwork(ui); submitPrepared(ui); await ui.done();
  assert.equal(ui.calls.filter(c => c.url === "/qa/tasks" && c.options?.method === "POST").length, 1);
  assert.equal(ui.$("qa-network-use").checked, false);
  assert.equal(ui.doc.body.textContent.includes("private raw exception"), false);
  assert.ok(ui.calls.every(c => !c.url.includes("proposals")));
});

test("pagehide preserves the active task and BFCache resets the network choice", async t => {
  const pending = deferred();
  const ui = await page(t, networkHandler(url => url === "/qa/tasks" ? pending.promise : undefined));
  await chooseNetwork(ui); submitPrepared(ui);
  ui.window.dispatchEvent(new ui.window.Event("pagehide"));
  const event = new ui.window.Event("pageshow"); Object.defineProperty(event, "persisted", { value: true }); ui.window.dispatchEvent(event);
  assert.equal(ui.$("qa-network-use").checked, false);
  pending.resolve(response(taskView("a".repeat(32)), 202)); await ui.done();
  assert.equal(ui.calls.filter(c => c.url === "/qa/tasks" && c.options?.method === "POST").length, 1);
  assert.ok(ui.calls.every(c => !c.url.endsWith("/cancel")));
});

test("conversation context is never copied into the network query request", async t => {
  const id = "e".repeat(32), row = { conversation_id: id, generation: 0, revision: 0, title: "private title", project_scope: "private project", topic: "private topic", constraints: "private constraints" };
  const ui = await page(t, networkHandler(url => {
    if (url === "/ready") return response({ ...networkReady(), conversations: { enabled: true } });
    if (url.startsWith("/conversations?")) return response({ conversations: [row] });
    if (url === `/conversations/${id}`) return response({ ...row, turns: [] });
  }));
  await until(() => !ui.$("conversation-new").disabled);
  ui.$("conversation-list").querySelector(`[data-conversation="${id}"]`).click();
  await until(() => !ui.$("conversation-new").disabled);
  await chooseNetwork(ui); submitPrepared(ui); await ui.done();
  const body = JSON.parse(ui.calls.find(c => c.url === "/qa/tasks" && c.options?.method === "POST").options.body);
  assert.equal(body.conversation_id, id); assert.deepEqual(body.network.queries, ["公开统计"]);
  assert.ok(!JSON.stringify(body.network).includes("private"));
});

test("network usage is read on demand and missing counters never become zero", async (t) => {
  const receipt={recorded:true,receipt:{version:"deepseek-usage-v1",queries:[{query_id:"Q1",usage_state:"reported",usage:{input_tokens:0,server_tool_use:{web_search_requests:2}}},{query_id:"Q2",usage_state:"unknown",usage:null}]}};
  const ui=await page(t,url=>url==="/ready"?response(available()):url==="/qa"?response(answer()):response(receipt));
  ui.send();await ui.done();assert.equal(ui.calls.filter(c=>c.url.endsWith("/network-usage")).length,1);
  ui.$("network-usage").open=true;
  await until(()=>ui.$("network-usage-content").textContent.includes("服务端搜索 2"));
  assert.match(ui.$("network-usage-content").textContent,/输入 token 0/);
  assert.match(ui.$("network-usage-content").textContent,/输出 token 未返回/);
  assert.match(ui.$("network-usage-content").textContent,/Q2.*不能按零费用/);
  assert.equal(ui.calls.filter(c=>c.url==="/qa").length,1);
});

test("failed answer can show usage without granting answer or trace access", async (t) => {
  const ui=await page(t,url=>url==="/ready"?response(available()):url==="/qa"?response({error_code:"QA_CANCELLED",request_id:"a".repeat(32)},503):response({recorded:true,receipt:{version:"deepseek-usage-v1",queries:[{query_id:"Q1",usage_state:"invalid",usage:null}]}}));
  ui.send();await ui.done();ui.$("network-usage").open=true;
  await until(()=>ui.$("network-usage-content").textContent.includes("格式无效"));
  assert.equal(ui.$("answer-content").hidden,true);
  assert.equal(ui.calls.filter(c=>c.url.endsWith("/process")).length,0);
});

test("late usage cannot reappear after the next question or panel close", async(t)=>{
  const pending=deferred();const ui=await page(t,url=>url==="/ready"?response(available()):url==="/qa"?response(answer()):pending.promise);
  ui.send();await ui.done();ui.$("network-usage").open=true;await until(()=>ui.calls.some(c=>c.url.endsWith("/network-usage")));
  ui.send("新问题");await ui.done();pending.resolve(response({recorded:false,receipt:null}));
  await new Promise(done=>setImmediate(done));
  assert.equal(ui.$("network-usage").open,false);assert.equal(ui.$("network-usage-content").textContent,"");
});

for(const usage of [{input_tokens:true},{secret:"private"},{server_tool_use:{web_search_requests:-1}}]) test(`invalid usage counters are never rendered: ${JSON.stringify(usage)}`,async(t)=>{
  const ui=await page(t,url=>url==="/ready"?response(available()):url==="/qa"?response(answer()):response({recorded:true,receipt:{version:"deepseek-usage-v1",queries:[{query_id:"Q1",usage_state:"reported",usage}]}}));
  ui.send();await ui.done();ui.$("network-usage").open=true;
  await until(()=>ui.$("network-usage-content").textContent.includes("暂时无法读取"));
  assert.equal(ui.$("network-usage-content").textContent.includes("private"),false);
});


test("long full-paragraph quotation uses faint emphasis and English word boundaries keep spacing",async t=>{
  const data=answer(), found=structuredClone(data.claims[0].citations[0]);found.supporting_quote="自编长段原文；保留每一项条件与限制；".repeat(8);found.start=0;found.end=Array.from(found.supporting_quote).length;
  found.context={text:found.supporting_quote,quote_start:0,quote_end:found.end,start:0,end:found.end,origin:"saved_sent_catalog"};
  data.claims=["处理完成。","NOVA-6 approved.","Next v2"].map(text=>({...structuredClone(data.claims[0]),text}));
  const ui=await page(t,url=>response(url==="/ready"?available():url==="/qa"?data:url.endsWith("/network-usage")?{recorded:false,receipt:null}:found));
  ui.send();await ui.done();assert.match(ui.$("claims").textContent,/处理完成。NOVA-6 approved\. Next v2/);
  ui.doc.querySelector(".citation-button").click();await until(()=>ui.$("source-content").querySelector("mark"));
  const mark=ui.$("source-content").querySelector("mark");assert.equal(mark.className,"quote-wide");assert.equal(mark.textContent,found.supporting_quote);
});

test("unverified search summary offers a selectable read-only source address and never becomes a citation", async t => {
  const markup = '<img src=x onerror="alert(1)"><script>attack()</script>';
  const sourceUrl = "https://public.example/reference?q=%3Cscript%3E&next=chapter#section-2";
  let data = answer({ network_summary: [{ clue_id: "H1", text: markup, reason: "WEB_REVIEW_INCOMPLETE", sources: [{ title: markup, url: sourceUrl }] }] });
  const ui = await page(t, url => response(url === "/ready" ? available() : data));
  ui.send(); await ui.done();
  assert.equal(ui.$("web-search-summary").hidden, false);
  assert.equal(ui.$("web-search-summary-title").textContent, "网络搜索摘要（未核实，仅供参考）");
  assert.ok(ui.$("web-search-summary-items").textContent.includes(markup));
  assert.equal(ui.$("web-search-summary-items").querySelector("img,script,iframe,button"), null);
  assert.equal(ui.$("web-search-summary-items").querySelector("a"), null);
  const address = ui.$("web-search-summary-items").querySelector("input");
  assert.equal(address.type, "text"); assert.equal(address.readOnly, true); assert.equal(address.disabled, false);
  assert.equal(address.value, sourceUrl);
  assert.match(address.labels[0].textContent, /网址（可选择复制）/);
  address.focus(); address.select();
  assert.equal(ui.doc.activeElement, address);
  assert.equal(address.selectionStart, 0); assert.equal(address.selectionEnd, address.value.length);
  assert.equal(ui.$("claims").textContent.includes(markup), false);
  assert.equal(ui.$("answer-sources").textContent.includes("public.example"), false);
  assert.equal(ui.doc.querySelectorAll(".citation-button").length, 1);
  data = answer(); ui.send("新的自编问题"); await ui.done();
  assert.equal(ui.$("web-search-summary").hidden, true);
  assert.equal(ui.$("web-search-summary-items").textContent, "");
  assert.match(ui.doc.querySelector('label[for="qa-public-queries"]').textContent, /发送给 DeepSeek 搜索/);
  assert.match(ui.$("qa-public-query-help").textContent, /实际外发的搜索文字/);
});

test("history without an intact process record hides leads but keeps the answer", async t => {
  let data = answer({ network_summary: [], blocked_sources: [], network_findings_hidden: true });
  const ui = await page(t, url => response(url === "/ready" ? available() : data));
  ui.send(); await ui.done();
  assert.equal(ui.$("answer-content").hidden, false);
  assert.equal(ui.$("network-findings-hidden").hidden, false);
  assert.match(ui.$("network-findings-hidden").textContent, /过程记录已缺失或损坏/);
  assert.equal(ui.$("web-search-summary").hidden, true);
  assert.equal(ui.$("blocked-sources").hidden, true);
  assert.equal(ui.doc.querySelectorAll(".citation-button").length, 1);
  data = answer(); ui.send("新的自编问题"); await ui.done();
  assert.equal(ui.$("network-findings-hidden").hidden, true);
});

test("saved public queries render literally, clear for an old answer, and never use current input", async t => {
  const markup = '<img src=x onerror="alert(1)"><script>attack()</script>';
  let data = answer({ network_queries: [{ query_id: "Q1", query: markup }, { query_id: "Q2", query: "第二条公开查询" }] });
  const ui = await page(t, url => response(url === "/ready" ? available() : data));
  ui.send("当前主问题不会成为搜索记录"); await ui.done();
  assert.equal(ui.$("network-queries").hidden, false);
  assert.equal(ui.$("network-query-items").textContent, `Q1：${markup}Q2：第二条公开查询`);
  assert.equal(ui.$("network-query-items").querySelector("img,script,a"), null);
  assert.match(ui.$("network-queries").textContent, /失败可能发生在发送前/);
  data = answer(); ui.send("另一个当前输入"); await ui.done();
  assert.equal(ui.$("network-queries").hidden, true);
  assert.equal(ui.$("network-query-items").textContent, "");
});

for (const queries of [[{ query_id: "Q3", query: "公开" }], [{ query_id: "Q1", query: "" }], [{ query_id: "Q1", query: "公开" }, { query_id: "Q1", query: "重复" }]]) test(`malformed saved queries reject answer: ${JSON.stringify(queries)}`, async t => {
  const data = answer({ network_queries: queries });
  const ui = await page(t, url => response(url === "/ready" ? available() : data));
  ui.send(); await ui.done();
  assert.equal(ui.$("answer-content").hidden, true);
  assert.equal(ui.$("network-queries").hidden, true);
});

for (const value of ["true", 1]) test(`non-boolean hidden-findings flag rejects the answer: ${JSON.stringify(value)}`, async t => {
  const data = answer({ network_findings_hidden: value });
  const ui = await page(t, url => response(url === "/ready" ? available() : data));
  ui.send(); await ui.done();
  assert.equal(ui.$("answer-content").hidden, true);
  assert.equal(ui.$("network-findings-hidden").hidden, true);
});

test("incomplete results explain distinct causes without showing raw service errors", async t => {
  const data = answer({ source_notes: [{ code: "NETWORK_INCOMPLETE", failures: [
    { tool: "web_search", error_code: "WEB_SEARCH_INVALID" },
    { tool: "web_search", error_code: "WEB_SOURCES_BLOCKED" },
    { tool: "web_search", error_code: "WEB_ALL_SOURCES_BLOCKED" },
    { tool: "web_search", error_code: "WEB_CLUES_LIMITED" },
    { tool: "fetch_page", error_code: "WEB_TIMEOUT" },
    { tool: "web_search", error_code: "PRIVATE-REMOTE-ERROR" },
  ] }] });
  const ui = await page(t, url => response(url === "/ready" ? available() : data));
  ui.send(); await ui.done();
  const text = ui.$("source-notes").textContent;
  for (const expected of ["格式无法完整解析", "来源网站不在本次允许范围", "找到的网页都不在本次可信网站范围内，未读取原文。", "摘要超过可处理", "等待上限"]) assert.ok(text.includes(expected), expected);
  assert.equal(text.includes("PRIVATE-REMOTE-ERROR"), false);
});

for (const url of ["javascript:alert(1)", "https://user:secret@public.example/private"]) test(`unsafe summary link rejects the answer: ${url}`, async t => {
  const data = answer({ network_summary: [{ clue_id: "H1", text: "未核实说法", reason: "WEB_REVIEW_UNSUPPORTED", sources: [{ title: "自编来源", url }] }] });
  const ui = await page(t, address => response(address === "/ready" ? available() : data));
  ui.send(); await ui.done();
  assert.equal(ui.$("answer-content").hidden, true);
  assert.equal(ui.$("web-search-summary-items").querySelector("input,a"), null);
});

for (const persist of [false, true]) test(`blocked source ${persist ? "persist" : "once"} changes only the next request without silently repeating search`, async t => {
  const data = answer({ blocked_sources: [{ host: "public.example", title: "待允许来源", url: "https://public.example/page" }, { host: "public.example", title: "第二条同站来源", url: "https://public.example/other" }] });
  let current = networkState({ policy: { ...networkState().policy, include_subdomains: true } });
  const ui = await page(t, networkHandler((url, options) => {
    if (url === "/network/state") return response(current);
    if (url === "/network/settings") { current = { ...current, revision: "e".repeat(32), policy: JSON.parse(options.body).policy }; return response(current); }
    if (url === `/qa/tasks/${"a".repeat(32)}`) return response(taskView("a".repeat(32), { state: "completed", result: data }));
  }));
  ui.send(); await ui.done();
  assert.match(ui.$("blocked-sources-title").textContent, /2 条来源网页.*1 个网站/);
  assert.equal(ui.$("blocked-source-items").querySelectorAll("button").length, 2);
  assert.equal(ui.$("blocked-source-items").querySelector("a"), null);
  const addresses = [...ui.$("blocked-source-items").querySelectorAll("input")];
  assert.deepEqual(addresses.map(field => field.value), ["https://public.example/page", "https://public.example/other"]);
  for (const address of addresses) {
    assert.equal(address.readOnly, true); assert.equal(address.disabled, false);
    assert.match(address.labels[0].textContent, /网址（可选择复制）/);
    address.focus(); address.select();
    assert.equal(ui.doc.activeElement, address);
    assert.equal(address.selectionStart, 0); assert.equal(address.selectionEnd, address.value.length);
  }
  assert.equal(ui.calls.filter(call => call.url.startsWith("/network/")).length, 0);
  ui.$("blocked-source-items").querySelectorAll("button")[persist ? 1 : 0].click();
  await until(() => ui.$("blocked-source-status").textContent.includes("已加入"));
  assert.equal(ui.calls.filter(call => call.url === "/qa/tasks" && call.options?.method === "POST").length, 1);
  assert.equal(ui.calls.filter(call => call.url === "/network/proposals").length, 0);
  const writes = ui.calls.filter(call => call.url === "/network/settings");
  assert.equal(writes.length, persist ? 1 : 0);
  if (persist) assert.ok(JSON.parse(writes[0].options.body).policy.allowed_domains.includes("public.example"));
  ui.$("qa-public-queries").value = "自编公开信息"; change(ui, "qa-public-queries");
  assert.equal(ui.$("submit-question").disabled, false);
  assert.match(ui.$("qa-network-status").textContent, /含下级域名/);
  assert.match(ui.$("qa-network-fields").textContent, /不能保证搜索服务端的搜索范围/);
  submitPrepared(ui); await ui.done();
  const body = JSON.parse(ui.calls.filter(call => call.url === "/qa/tasks" && call.options?.method === "POST").at(-1).options.body).network;
  assert.deepEqual(body.temporary_domains, persist ? [] : ["public.example"]);
  assert.equal(ui.calls.filter(call => call.url === "/qa/tasks" && call.options?.method === "POST").length, 2);
  assert.equal(ui.window.localStorage.length + ui.window.sessionStorage.length, 0);
});

test("blocked source actions do not remove an existing deny rule or silently retry search", async t => {
  const data = answer({ blocked_sources: [{ host: "public.example", title: "受限来源", url: "https://public.example/page" }] });
  const ui = await page(t, networkHandler(url => {
    if (url === "/network/state") return response(networkState({ policy: { ...networkState().policy, denied_domains: ["public.example"] } }));
    if (url === `/qa/tasks/${"a".repeat(32)}`) return response(taskView("a".repeat(32), { state: "completed", result: data }));
  }));
  ui.send(); await ui.done(); ui.$("blocked-source-items").querySelector("button").click();
  await until(() => ui.$("blocked-source-status").textContent.includes("排除范围"));
  assert.equal(ui.calls.filter(call => call.url === "/network/settings" || call.url === "/network/proposals").length, 0);
  assert.equal(ui.calls.filter(call => call.url === "/qa/tasks" && call.options?.method === "POST").length, 1);
});

test("ancestor denies exclude child hosts from actions and requests even with subdomains disabled", async t => {
  const host = "sub.blocked.example";
  const data = answer({ blocked_sources: [{ host, title: "受限子域来源", url: `https://${host}/page` }] });
  const policy = { ...networkState().policy, allowed_domains: ["www.gov.cn", host], denied_domains: ["blocked.example"], include_subdomains: false };
  const ui = await page(t, networkHandler((url, options) => {
    if (url === "/network/state") return response(networkState({ policy }));
    if (url === `/qa/tasks/${"a".repeat(32)}`) return response(taskView("a".repeat(32), { state: "completed", result: data }));
  }));
  ui.send(); await ui.done(); ui.$("blocked-source-items").querySelector("button").click();
  await until(() => ui.$("blocked-source-status").textContent.includes("排除范围"));
  assert.equal(ui.$("qa-network-status").textContent.includes(host), false);
  assert.equal(ui.calls.filter(call => call.url === "/network/settings" || call.url === "/network/proposals").length, 0);
  ui.type("自编问题"); ui.$("qa-public-queries").value = "自编公开问题"; change(ui, "qa-public-queries");
  submitPrepared(ui); await ui.done();
  const body = JSON.parse(ui.calls.filter(call => call.url === "/qa/tasks" && call.options?.method === "POST").at(-1).options.body).network;
  assert.deepEqual(body.selected_domains, ["www.gov.cn"]);
  assert.deepEqual(body.temporary_domains, []);
  assert.equal(ui.calls.filter(call => call.url === "/qa/tasks" && call.options?.method === "POST").length, 2);
});

test("calculator and skill steps render as text, not as a finish (#86, #43)", async (t) => {
  const view = { ...processView(), mode: "agent", steps: [
    { step: 1, elapsed_ms: 1, action: { tool: "load_skill", arguments: { name: "finance-metrics" } }, result: { skill: "finance-metrics" } },
    { step: 2, elapsed_ms: 1, action: { tool: "calculate", arguments: { op: "yoy", inputs: [] } }, result: { calculation: { calculation_id: "K1", formula: "(55亿元 − 44亿元) ÷ 44亿元 × 100% = 25.00%" } } },
    { step: 3, elapsed_ms: 1, action: { tool: "calculate", arguments: { op: "diff", inputs: [] } }, result: { calculation: null, refused: "CALC_NOT_IN_SOURCE" } }
  ] };
  const ui = await page(t, url => response(url === "/ready" ? available() : url === "/qa" ? answer() : view));
  ui.send(); await ui.done(); ui.$("show-process").click();
  await until(() => !ui.$("show-process").disabled);
  const text = ui.$("process-content").textContent;
  for (const expected of ["读取做法说明", "finance-metrics", "不是证据", "按原文推算", "K1 · (55亿元 − 44亿元) ÷ 44亿元 × 100% = 25.00%", "未计算：CALC_NOT_IN_SOURCE"]) assert.ok(text.includes(expected), expected);
});

test("catalog steps render the listed filings or why the catalog was unavailable (#41)", async (t) => {
  const filing = { company: "自编甲股份有限公司", stock_code: "000001", stock_abbr: null, report_year: 2025, report_type: "年度报告", file_name: "<b>甲</b>_2025.pdf", positions: 3 };
  const view = { ...processView(), mode: "agent", steps: [
    { step: 1, elapsed_ms: 1, action: { tool: "list_filings", arguments: { company: "", year: 2025 } }, result: { available: true, filings: [filing], total: 1, truncated: false } },
    { step: 2, elapsed_ms: 1, action: { tool: "list_filings", arguments: { company: "", year: 0 } }, result: { available: false, error_code: "MCP_UNAVAILABLE" } }
  ] };
  const ui = await page(t, url => response(url === "/ready" ? available() : url === "/qa" ? answer() : view));
  ui.send(); await ui.done(); ui.$("show-process").click();
  await until(() => !ui.$("show-process").disabled);
  const text = ui.$("process-content").textContent;
  for (const expected of ["查看资料目录（MCP）", "目录里有 1 份", "不是证据", "自编甲股份有限公司 · 2025 · 年度报告 · <b>甲</b>_2025.pdf", "资料目录暂不可用：MCP_UNAVAILABLE"]) assert.ok(text.includes(expected), expected);
  assert.equal(ui.$("process-content").querySelector("b"), null);
});

test("relation lookups render as leads, never as evidence (#92, #95)", async (t) => {
  const relation = { subject: "自编子公司", predicate: "subsidiary_of", object: "<b>自编甲</b>", sources: [{ company: "自编甲", location: "第 3 页", quote: "自编子公司为本公司全资子公司" }] };
  const view = { ...processView(), mode: "agent", steps: [
    { step: 1, elapsed_ms: 1, action: { tool: "relation_lookup", arguments: { name: "自编甲", hops: 1 } }, result: { name: "自编甲", sections: [{ predicate: "subsidiary_of", title: "子公司", relations: [relation] }], clue_only: true } },
    { step: 2, elapsed_ms: 1, action: { tool: "relation_lookup", arguments: { name: "自编乙", hops: 2 } }, result: { refused: "GRAPH_UNAVAILABLE" } },
    { step: 3, elapsed_ms: 1, action: { tool: "relation_lookup", arguments: { name: "自编丙", hops: 2 } }, result: { name: "自编丙", relations: [relation], clue_only: true, truncated: true, shown: 1, total: 7 } }
  ] };
  const ui = await page(t, url => response(url === "/ready" ? available() : url === "/qa" ? answer() : view));
  ui.send(); await ui.done(); ui.$("show-process").click();
  await until(() => !ui.$("show-process").disabled);
  const text = ui.$("process-content").textContent;
  for (const expected of ["查询公司关系", "找到 1 条关系，只是线索、不是证据", "自编子公司 · subsidiary_of · <b>自编甲</b>", "关系库没有给出结果：GRAPH_UNAVAILABLE", "只列出 1/7 条"]) assert.ok(text.includes(expected), expected);
  assert.equal(ui.$("process-content").querySelector("b"), null);
});

test("a finish the program sent back says what the selected texts missed (#64)", async (t) => {
  const view = { ...processView(), mode: "agent", steps: [
    { step: 3, elapsed_ms: 0, action: { tool: "finish", arguments: { status: "sufficient", context_ids: ["C1"], decision: "answer_ready" } }, finish_check: { missing_years: [2024], missing_companies: ["自编乙"] } }
  ] };
  const ui = await page(t, url => response(url === "/ready" ? available() : url === "/qa" ? answer() : view));
  ui.send(); await ui.done(); ui.$("show-process").click();
  await until(() => !ui.$("show-process").disabled);
  assert.ok(ui.$("process-content").textContent.includes("程序核对：所选原文里没有出现 2024 年、自编乙，这次没有结束，退回补查。"));
});

test("the strategy starts at the default the engine reports", async t => {
  const ui = await page(t, (url) => {
    assert.equal(url, "/ready");
    return response(taskReady());
  });
  assert.equal(ui.$("strategy-settings").hidden, false);
  assert.equal(ui.$("qa-strategy").value, "auto");
});

test("a library without an agent stays on the fixed flow", async t => {
  const ui = await page(t, (url) => {
    assert.equal(url, "/ready");
    return response(taskReady({ qa_tasks: { enabled: true, strategies: ["fixed"], default_strategy: "fixed" } }));
  });
  assert.equal(ui.$("strategy-settings").hidden, true);
  assert.equal(ui.$("qa-strategy").value, "fixed");
});
