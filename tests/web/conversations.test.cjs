"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const { JSDOM } = require("jsdom");
const root = path.resolve(__dirname, "../../src/kb_agent/web");
const html = fs.readFileSync(path.join(root, "index.html"), "utf8"), script = fs.readFileSync(path.join(root, "app.js"), "utf8");
const A = "c".repeat(32), B = "d".repeat(32), R = "a".repeat(32);
const response = (body, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(body) });
const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return { promise, resolve }; };
const tick = () => new Promise(done => setImmediate(done));
async function until(check) { for (let i = 0; i < 200; i++) { if (check()) return; await tick(); } assert.fail("DOM did not settle"); }
function saved(id = A, changes = {}) { return { conversation_id: id, generation: 0, revision: 0, title: id === A ? "设备甲" : "设备乙", project_scope: "项目甲", topic: "AX-17", constraints: "只谈自编资料", ...changes }; }
function answer() { return { request_id: R, snapshot_id: "b".repeat(32), status: "supported", reference_check: "passed", semantic_review: "pending", missing_info: [], claims: [{ text: "先审核再处理。", kind: "fact", evidence_ids: ["E1.S1"], citations: [{ request_id: R, snapshot_id: "b".repeat(32), evidence_id: "E1.S1", supporting_quote: "先审核再处理。", source: { source_id: "synthetic", source: "自编流程", location: "1" }, equivalent_sources: [], quote_origin: "program_resolved_from_sent_evidence", semantic_review: "pending" }] }] }; }
function turn(changes = {}) { return { sequence: 1, run_id: R, question: "设备甲如何处理？", result: answer(), source_review_required: false, ...changes }; }
function ready(enabled = true) { return { ready: true, busy: false, index_ready: true, model_ready: true, corpus: "library", library: { state: "ready", documents: 1 }, qa_tasks: { enabled: true, strategies: ["auto", "fixed", "agent"], default_strategy: "auto" }, conversations: { enabled } }; }
function server(overrides = () => undefined) {
  const rows = new Map([[A, saved()], [B, saved(B)]]), turns = new Map([[A, [turn()]], [B, []]]);
  const handler = async (url, options) => {
    const method = options.method || "GET", body = options.body ? JSON.parse(options.body) : {};
    if (url === "/qa/tasks" && method === "GET") return response({ task: null });
    const custom = overrides(url, options, rows, turns); if (custom !== undefined) return custom;
    if (url === "/ready") return response(ready());
    if (url.startsWith("/conversations?")) return response({ conversations: [...rows.values()] });
    if (url === "/conversations" && method === "POST") { const c = saved("e".repeat(32), body); rows.set(c.conversation_id, c); turns.set(c.conversation_id, []); return response(c, 201); }
    if (url.startsWith("/conversations/")) {
      const id = url.split("/")[2].split("?")[0], row = rows.get(id);
      if (!row) return response({ error_code: "CONVERSATION_NOT_FOUND" }, 404);
      if (method === "DELETE") { rows.delete(id); return response({ deleted: true, conversation_id: id }); }
      if (method === "PATCH") { const next = { ...row, ...body, revision: row.revision + 1 }; rows.set(id, next); return response(next); }
      if (url.endsWith("/clear")) { const next = { ...row, topic: "", constraints: "", generation: row.generation + 1, revision: row.revision + 1 }; rows.set(id, next); turns.set(id, []); return response(next); }
      const before = new URL(url, "http://127.0.0.1/").searchParams.get("before");
      const history = (turns.get(id) || [])
        .filter(turn => before === null || turn.sequence < Number(before)).slice(-50);
      return response({ ...row, turns: history });
    }
    if (url === "/qa/tasks") return response({ task_id: R }, 202);
    if (url === `/qa/tasks/${R}`) return response({ task_id: R, request_id: R, strategy: "fixed", state: "completed", stage: "finished", step: 0, tool: null, elapsed_ms: 1, cancel_requested: false, error_code: null, requires_restart: false, result: answer() });
    if (url.endsWith("/trace")) return response({ request_id: R, memory_context: { available: 2, final_retained: 1, final_dropped: 1, skipped: 2 } });
    return response({ error_code: "VIEW_INVALID" }, 400);
  };
  return { handler, rows, turns };
}
async function page(t, overrides) {
  const backend = server(overrides), dom = new JSDOM(html, { url: "http://127.0.0.1:8765/", runScripts: "outside-only", pretendToBeVisual: true });
  t.after(() => dom.window.close());
  const w = dom.window, calls = [], $ = id => w.document.getElementById(id);
  w.AbortController = AbortController;
  w.fetch = async (url, options = {}) => { assert.ok(url.startsWith("/") && !url.startsWith("//")); calls.push({ url, options }); return backend.handler(url, options); };
  w.eval(script);
  await until(() => w.document.querySelector(".service-panel").dataset.checking === "false" && !$("conversation-new").disabled);
  const event = (id, type) => $(id).dispatchEvent(new w.Event(type, { bubbles: true, cancelable: true }));
  const select = async id => { $("conversation-list").querySelector(`[data-conversation="${id}"]`).click(); await until(() => !$("conversation-new").disabled); };
  return { w, $, calls, event, select, ...backend };
}
function current(ui) { return ui.$("conversation-list").querySelector('[aria-current="true"]')?.dataset.conversation || ""; }
async function openAnswer(ui) { ui.$("conversation-history").querySelector("button").click(); await until(() => !ui.$("answer-content").hidden && !ui.$("conversation-new").disabled); }

async function oldHistoryPage(t, overrides) {
  const ui = await page(t, overrides);
  const turns = Array.from({ length: 51 }, (_, i) => {
    const sequence = i + 1, run_id = sequence.toString(16).padStart(32, "0");
    const result = answer();
    result.request_id = run_id;
    result.claims[0].text = `第${sequence}轮自编答案。`;
    result.claims[0].citations[0].request_id = run_id;
    return turn({ sequence, run_id, question: `第${sequence}轮自编问题？`, result });
  });
  ui.turns.set(A, turns);
  await ui.select(A);
  assert.equal(ui.$("conversation-history").querySelectorAll("button").length, 50);
  assert.equal(ui.$("conversation-history").querySelector("button").textContent, turns[1].question);
  ui.$("conversation-older").click();
  await until(() => !ui.$("conversation-new").disabled && !ui.$("conversation-latest").hidden);
  await openAnswer(ui);
  assert.equal(ui.$("asked-question").textContent, turns[0].question);
  assert.match(ui.$("claims").textContent, /第1轮自编答案/);
  return ui;
}

for (const unavailable of [false, true]) test(`focus ${unavailable ? "clears unavailable" : "preserves available"} question and answer on the same older page`, async t => {
  const ui = await oldHistoryPage(t);
  const question = ui.$("asked-question").textContent, claims = ui.$("claims").textContent;
  if (unavailable) {
    const [{ sequence, run_id }, ...rest] = ui.turns.get(A);
    ui.turns.set(A, [
      { sequence, run_id, error_code: "CONVERSATION_HISTORY_UNAVAILABLE" },
      ...rest,
    ]);
  }
  const previousCalls = ui.calls.length;
  ui.w.dispatchEvent(new ui.w.Event("focus"));
  await until(() => !ui.$("conversation-new").disabled &&
    ui.calls.slice(previousCalls).some(call => call.url.startsWith(`/conversations/${A}`)));
  assert.equal(
    ui.calls.filter(call => call.url.startsWith(`/conversations/${A}`)).at(-1).url,
    `/conversations/${A}?before=2`,
  );
  if (unavailable) {
    assert.equal(ui.$("asked-question").textContent, "");
    assert.equal(ui.$("claims").textContent, "");
    assert.equal(ui.$("answer-content").hidden, true);
    assert.equal(ui.$("conversation-history").querySelector("button"), null);
  } else {
    assert.equal(current(ui), A);
    assert.equal(ui.$("asked-question").textContent, question);
    assert.equal(ui.$("claims").textContent, claims);
    assert.equal(ui.$("answer-content").hidden, false);
    ui.$("conversation-latest").click();
    await until(() => !ui.$("conversation-new").disabled && ui.$("conversation-latest").hidden);
    assert.equal(
      ui.calls.filter(call => call.url.startsWith(`/conversations/${A}`)).at(-1).url,
      `/conversations/${A}`,
    );
    assert.equal(ui.$("conversation-history").querySelectorAll("button").length, 50);
    assert.equal(ui.$("conversation-history").querySelector("button").textContent, "第2轮自编问题？");
    assert.equal(ui.$("asked-question").textContent, "");
    assert.equal(ui.$("claims").textContent, "");
  }
  assert.equal(ui.calls.filter(call => call.url === "/qa/tasks" && call.options.method === "POST").length, 0);
});

test("focus retries a newly selected conversation on its latest page after detail failure", async t => {
  let requests = 0;
  const ui = await oldHistoryPage(t, url => {
    if (url.startsWith(`/conversations/${B}`) && ++requests === 1) {
      return response({ error_code: "NETWORK_FAILED" }, 503);
    }
  });
  ui.turns.set(B, [turn({ question: "设备乙最新问题？" })]);
  await ui.select(B);
  assert.equal(current(ui), B);
  assert.notEqual(ui.$("conversation-status").textContent, "");
  assert.equal(ui.$("conversation-history").querySelector("button"), null);
  ui.w.dispatchEvent(new ui.w.Event("focus"));
  await until(() => requests === 2 && !ui.$("conversation-new").disabled);
  assert.deepEqual(
    ui.calls.filter(call => call.url.startsWith(`/conversations/${B}`)).map(call => call.url),
    [`/conversations/${B}`, `/conversations/${B}`],
  );
  assert.equal(ui.$("conversation-history").querySelector("button").textContent, "设备乙最新问题？");
  assert.equal(ui.$("conversation-latest").hidden, true);
  assert.equal(ui.$("asked-question").textContent, "");
  assert.equal(ui.$("claims").textContent, "");
});

test("independent is default and old capabilities make no conversation request", async t => {
  const ui = await page(t, url => url === "/ready" ? response(ready(false)) : undefined);
  assert.equal(ui.$("conversation-panel").hidden, true);
  assert.equal(ui.calls.filter(c => c.url.startsWith("/conversations")).length, 0);
  ui.$("question").value = "自编题"; ui.event("question", "input"); ui.event("question-form", "submit");
  await until(() => ui.$("result").getAttribute("aria-busy") === "false");
  assert.ok(!("conversation_id" in JSON.parse(ui.calls.find(c => c.url === "/qa/tasks" && c.options?.method === "POST").options.body)));
});

test("select reopens authorized history without generation, metadata is text only", async t => {
  const ui = await page(t); ui.rows.set(A, saved(A, { topic: "<img src=x onerror=alert(1)>" }));
  assert.equal(ui.$("conversation-select"), null);
  assert.ok(ui.$("conversation-list").closest("aside"));
  await ui.select(A); await openAnswer(ui);
  assert.match(ui.$("conversation-description").textContent, /<img/);
  assert.equal(ui.$("conversation-description").querySelector("img"), null);
  assert.match(ui.$("claims").textContent, /先审核/);
  await until(() => !ui.$("memory-note").hidden);
  assert.match(ui.$("memory-note").textContent, /容量略去 1/);
  assert.match(ui.$("memory-note").textContent, /2 轮历史未通过/);
  assert.equal(ui.calls.filter(c => c.url === "/qa/tasks" && c.options?.method === "POST").length, 0);
  assert.equal(ui.w.localStorage.length + ui.w.sessionStorage.length, 0);
});

test("new edit clear and delete carry revisions, scope immutable, consent required", async t => {
  const ui = await page(t);
  ui.$("conversation-new").click(); ui.$("conversation-title").value = "新会话"; ui.$("conversation-scope").value = "分组乙";
  ui.event("conversation-form", "submit"); await until(() => ui.$("conversation-form").hidden && !ui.$("conversation-new").disabled);
  const id = "e".repeat(32); assert.equal(current(ui), id);
  ui.$("conversation-edit").click(); assert.equal(ui.$("conversation-scope").readOnly, true);
  ui.$("conversation-topic").value = "新对象"; ui.event("conversation-form", "submit");
  await until(() => ui.$("conversation-form").hidden && !ui.$("conversation-new").disabled);
  const patch = JSON.parse(ui.calls.find(c => c.options.method === "PATCH").options.body);
  assert.equal(patch.revision, 0); assert.ok(!("project_scope" in patch));
  assert.equal(ui.$("conversation-clear").disabled, true);
  ui.$("conversation-consent").checked = true; ui.event("conversation-consent", "change"); ui.$("conversation-clear").click();
  await until(() => !ui.$("conversation-new").disabled);
  assert.equal(ui.rows.get(id).generation, 1); assert.equal(ui.$("conversation-consent").checked, false);
  ui.$("conversation-consent").checked = true; ui.event("conversation-consent", "change"); ui.$("conversation-delete").click();
  await until(() => !ui.$("conversation-new").disabled);
  assert.equal(current(ui), ""); assert.equal(ui.$("conversation-current").hidden, true);
  assert.equal(JSON.parse(ui.calls.find(c => c.options.method === "DELETE").options.body).revision, 2);
});

test("submitted task freezes conversation and locks switches until terminal result", async t => {
  const pending = deferred(); const ui = await page(t, url => url === "/qa/tasks" ? pending.promise : undefined);
  await ui.select(A); ui.$("question").value = "它呢？"; ui.event("question", "input"); ui.event("question-form", "submit");
  assert.ok([...ui.$("conversation-list").querySelectorAll("button")].every(button => button.disabled));
  assert.equal(ui.$("conversation-new").disabled, true);
  assert.equal(JSON.parse(ui.calls.find(c => c.url === "/qa/tasks" && c.options?.method === "POST").options.body).conversation_id, A);
  ui.$("conversation-list").querySelector(`[data-conversation="${B}"]`).click();
  pending.resolve(response({ task_id: R }, 202));
  await until(() => ui.$("result").getAttribute("aria-busy") === "false" && !ui.$("conversation-new").disabled);
  assert.match(ui.$("conversation-description").textContent, /设备甲/);
  assert.equal(ui.calls.filter(c => c.url === "/qa/tasks" && c.options?.method === "POST").length, 1);
});

test("late memory report and citation cannot restore previous conversation", async t => {
  const pending = deferred(); const ui = await page(t, url => url.endsWith("/trace") ? pending.promise : undefined);
  await ui.select(A); await openAnswer(ui); await ui.select(B);
  pending.resolve(response({ request_id: R, memory_context: { available: 1, final_retained: 1, final_dropped: 0, skipped: 0 } })); await tick();
  assert.equal(ui.$("memory-note").textContent, ""); assert.equal(ui.$("claims").textContent, ""); assert.equal(ui.$("result").hidden, true);
});

test("memory dependency revocation clears displayed answer and history", async t => {
  const ui = await page(t, url => url.includes("/citations/") ? response({ error_code: "CONVERSATION_CONTEXT_UNAVAILABLE" }, 503) : undefined);
  await ui.select(A); await openAnswer(ui); ui.w.document.querySelector(".citation-button").click();
  await until(() => !ui.$("failure").hidden);
  assert.equal(ui.$("claims").textContent, ""); assert.equal(ui.$("conversation-history").textContent, ""); assert.equal(ui.$("source-content").textContent, "");
});

test("unavailable history never displays hidden question or cached answer", async t => {
  const ui = await page(t); ui.turns.set(A, [turn({ error_code: "CONVERSATION_HISTORY_UNAVAILABLE", question: "must-not-show" })]);
  await ui.select(A);
  assert.equal(ui.$("conversation-history").querySelector("button"), null);
  assert.ok(!ui.w.document.body.textContent.includes("must-not-show"));
});

test("lost mutation response is not retried and leaves generation blocked until refresh", async t => {
  const ui = await page(t, (url, options) => options.method === "PATCH" ? Promise.reject(new Error("synthetic disconnect")) : undefined);
  await ui.select(A); ui.$("conversation-edit").click(); ui.event("conversation-form", "submit");
  await until(() => !ui.$("conversation-fields").disabled);
  assert.match(ui.$("conversation-status").textContent, /不会自动重复提交/);
  assert.equal(ui.calls.filter(c => c.options.method === "PATCH").length, 1);
  ui.$("conversation-cancel").click(); ui.$("question").value = "继续"; ui.event("question", "input");
  assert.equal(ui.$("submit-question").disabled, true);
  ui.w.dispatchEvent(new ui.w.Event("focus")); await until(() => !ui.$("submit-question").disabled);
  assert.equal(ui.$("submit-question").disabled, false);
});

test("BFCache rechecks history availability and ignores old detail", async t => {
  const old = deferred(); let n = 0;
  const ui = await page(t, url => url === `/conversations/${A}` && ++n === 1 ? old.promise : undefined);
  ui.$("conversation-list").querySelector(`[data-conversation="${A}"]`).click();
  const event = new ui.w.Event("pageshow"); Object.defineProperty(event, "persisted", { value: true }); ui.w.dispatchEvent(event);
  await until(() => !ui.$("conversation-new").disabled);
  old.resolve(response({ ...saved(A, { title: "stale-private-title" }), turns: [] })); await tick();
  assert.ok(!ui.w.document.body.textContent.includes("stale-private-title"));
  assert.ok(n >= 2); assert.equal(ui.calls.filter(c => c.url === "/qa/tasks" && c.options?.method === "POST").length, 0);
});

for (const missing of [false, true]) test(`post-task refresh clears answer after ${missing ? "conversation deletion" : "history revocation"}`, async t => {
  let generated = false;
  const ui = await page(t, (url) => {
    if (url === `/qa/tasks/${R}`) generated = true;
    if (url === `/conversations/${A}` && generated) return missing ? response({ error_code: "CONVERSATION_NOT_FOUND" }, 404) : response({ ...saved(), turns: [turn({ error_code: "CONVERSATION_HISTORY_UNAVAILABLE" })] });
  });
  await ui.select(A); ui.$("question").value = "继续"; ui.event("question", "input"); ui.event("question-form", "submit");
  await until(() => ui.$("result").getAttribute("aria-busy") === "false" && !ui.$("conversation-new").disabled);
  assert.equal(ui.$("claims").textContent, ""); assert.equal(ui.$("asked-question").textContent, "");
  assert.equal(ui.$("answer-content").hidden, true); assert.equal(ui.calls.filter(c => c.url === "/qa/tasks" && c.options?.method === "POST").length, 1);
});

for (const wrong of ["id", "scope", "conflict"]) test(`edit ${wrong} response cannot switch conversation or retry`, async t => {
  const ui = await page(t, (url, options) => options.method === "PATCH" ? response(saved(wrong === "id" ? B : A, { project_scope: wrong === "scope" ? "different" : "项目甲" }), wrong === "conflict" ? 409 : 200) : undefined);
  await ui.select(A); ui.$("conversation-edit").click(); ui.event("conversation-form", "submit");
  await until(() => !ui.$("conversation-fields").disabled);
  assert.equal(current(ui), A); assert.equal(ui.calls.filter(c => c.options.method === "PATCH").length, 1);
  assert.equal(ui.calls.filter(c => c.url === `/conversations/${B}`).length, 0);
});

test("wrong report run cannot be displayed on current answer", async t => {
  const ui = await page(t, url => url.endsWith("/trace") ? response({ request_id: B, memory_context: { available: 6, skipped: 0, final_retained: 6, final_dropped: 0 } }) : undefined);
  await ui.select(A); await openAnswer(ui); await until(() => !ui.$("memory-note").hidden);
  assert.match(ui.$("memory-note").textContent, /无法读取/); assert.ok(!ui.$("memory-note").textContent.includes("参考 6"));
});

for (const action of ["clear", "delete"]) test(`${action} lost reply clears discussion text without retry`, async t => {
  const ui = await page(t, (url, options) => (url.endsWith("/clear") || options.method === "DELETE") ? Promise.reject(new Error("lost receipt")) : undefined);
  await ui.select(A); ui.$("conversation-consent").checked = true; ui.event("conversation-consent", "change"); ui.$(`conversation-${action}`).click();
  await until(() => !ui.$("conversation-new").disabled);
  assert.equal(ui.$("conversation-description").textContent, "");
  assert.equal(ui.$("conversation-history").textContent, "");
  assert.equal(ui.calls.filter(c => c.url.endsWith("/clear") || c.options.method === "DELETE").length, 1);
});

test("new conversation lost reply requires GET inspection before another save", async t => {
  const ui = await page(t, (url, options) => url === "/conversations" && options.method === "POST" ? Promise.reject(new Error("lost receipt")) : undefined);
  ui.$("conversation-new").click(); ui.$("conversation-title").value = "保留草稿"; ui.event("conversation-form", "submit");
  await until(() => !ui.$("conversation-fields").disabled);
  assert.equal(ui.$("conversation-save").disabled, true); assert.equal(ui.$("conversation-title").value, "保留草稿");
  ui.event("conversation-form", "submit"); await tick();
  assert.equal(ui.calls.filter(c => c.url === "/conversations").length, 1);
  assert.match(ui.$("conversation-status").textContent, /请先取消编辑.*不会重复保存/);
  ui.$("conversation-cancel").click(); ui.w.dispatchEvent(new ui.w.Event("focus"));
  await until(() => !ui.$("conversation-new").disabled);
  assert.equal(ui.calls.filter(c => c.url === "/conversations").length, 1);
});

function restore(ui) {
  const event = new ui.w.Event("pageshow"); Object.defineProperty(event, "persisted", { value: true }); ui.w.dispatchEvent(event);
}

test("BFCache during QA clears cached discussion and preserves the single task", async t => {
  const pending = deferred(); const ui = await page(t, url => url === "/qa/tasks" ? pending.promise : undefined);
  await ui.select(A); ui.$("question").value = "它呢？"; ui.event("question", "input"); ui.event("question-form", "submit");
  restore(ui); await tick();
  assert.equal(ui.$("conversation-history").textContent, ""); assert.equal(ui.$("conversation-description").textContent, "");
  assert.equal(ui.$("conversation-new").disabled, true);
  assert.equal(ui.calls.filter(c => c.url === `/conversations/${A}`).length, 1);
  pending.resolve(response({ task_id: R }, 202));
  await until(() => ui.$("result").getAttribute("aria-busy") === "false" && !ui.$("conversation-new").disabled);
  assert.match(ui.$("claims").textContent, /先审核/); assert.match(ui.$("conversation-description").textContent, /设备甲/);
  assert.equal(ui.calls.filter(c => c.url === "/qa/tasks" && c.options?.method === "POST").length, 1);
});

for (const method of ["PATCH", "DELETE"]) test(`BFCache preserves pending ${method} lock and receipt`, async t => {
  const pending = deferred(); const ui = await page(t, (url, options) => options.method === method ? pending.promise : undefined);
  await ui.select(A);
  if (method === "PATCH") { ui.$("conversation-edit").click(); ui.$("conversation-title").value = "已改名"; ui.event("conversation-form", "submit"); }
  else { ui.$("conversation-consent").checked = true; ui.event("conversation-consent", "change"); ui.$("conversation-delete").click(); }
  restore(ui); await tick();
  assert.equal(ui.$("conversation-new").disabled, true); assert.equal(ui.$("conversation-new").disabled, true);
  assert.equal(ui.$("conversation-history").textContent, ""); assert.equal(ui.$("conversation-description").textContent, "");
  ui.event("conversation-form", "submit"); ui.$("conversation-delete").click();
  if (method === "PATCH") { ui.rows.set(A, saved(A, { title: "已改名", revision: 1 })); pending.resolve(response(ui.rows.get(A))); }
  else { ui.rows.delete(A); pending.resolve(response({ deleted: true, conversation_id: A })); }
  await until(() => !ui.$("conversation-new").disabled);
  assert.equal(ui.calls.filter(c => c.options.method === method).length, 1);
  if (method === "PATCH") { assert.equal(ui.$("conversation-form").hidden, true); assert.match(ui.$("conversation-description").textContent, /已改名/); }
  else { assert.equal(current(ui), ""); assert.equal(ui.$("conversation-current").hidden, true); }
});
