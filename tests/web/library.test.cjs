"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { JSDOM } = require("jsdom");
const directory = path.resolve(__dirname, "../../src/kb_agent/web");
const html = fs.readFileSync(path.join(directory, "library.html"), "utf8");
const script = fs.readFileSync(path.join(directory, "library.js"), "utf8");
const viewScript = fs.readFileSync(path.join(directory, "library-view.js"), "utf8");
const response = (body, status = 200) => ({ ok: status < 400, status, json: async () => structuredClone(body) });
const empty = (changes = {}) => ({ enabled: true, available: true, active: null, error_code: null, jobs: [], documents: [], total: 0, offset: 0, limit: 50, ...changes });
const job = (changes = {}) => ({ job_id: "a".repeat(32), state: "retryable_failed", total: 2, counts: { succeeded: 2, pending: 0, running: 0, skipped: 0, permanent_failed: 0, retryable_failed: 0 }, error_code: "IMPORT_INDEX_FAILED", run_error: null, can_retry: true, ...changes });
const deferred = () => { let resolve; const promise = new Promise((done) => { resolve = done; }); return { promise, resolve }; };
async function until(check) { for (let i = 0; i < 100; i++) { if (check()) return; await new Promise((done) => setImmediate(done)); } assert.fail("Library DOM did not settle"); }
async function page(t, handler, configure = () => {}) {
  const dom = new JSDOM(html, { url: "http://127.0.0.1:8765/library", runScripts: "outside-only", pretendToBeVisual: true });
  t.after(() => dom.window.close());
  const { window } = dom, calls = [];
  window.AbortController = AbortController;
  window.fetch = (url, options) => { assert.ok(url.startsWith("/") && !url.startsWith("//")); calls.push({ url, options }); return handler(url, options); };
  configure(window);
  window.eval(viewScript); window.eval(script);
  const $ = (id) => window.document.getElementById(id);
  await until(() => window.document.querySelector(".service-panel").dataset.checking === "false");
  return { window, doc: window.document, $, calls, settled: async () => { await new Promise(done => setImmediate(done)); await until(() => window.document.querySelector(".service-panel").dataset.checking === "false"); } };
}







test("sample service explains library configuration without native import controls", async (t) => {
  const ui = await page(t, () => response({ enabled: false }));
  assert.equal(ui.$("choose-files"), null);
  assert.equal(ui.$("selection-panel"), null);
  assert.equal(ui.$("drawer-relocate"), null);
  assert.match(ui.$("library-title").textContent, /未启用资料管理/);
  assert.match(ui.doc.body.textContent, /自编示例/);
  assert.equal(ui.doc.querySelector('a.nav-link').getAttribute("href"), "/");
});

test("index failure retries the existing job and permanent failures offer no retry", async (t) => {
  const existing = job(); let data = empty({ jobs: [existing] });
  const ui = await page(t, (url) => {
    if (url.startsWith("/library/state")) return response(data);
    assert.equal(url, `/library/imports/${existing.job_id}/retry`);
    data = empty({ jobs: [job({ state: "completed_with_errors", can_retry: false, error_code: null })] });
    return response({ job_id: existing.job_id });
  });
  assert.equal(ui.doc.querySelector("[data-retry]").textContent, "重试建立检索数据");
  ui.doc.querySelector("[data-retry]").click(); await ui.settled();
  assert.equal(ui.doc.querySelector("[data-retry]"), null);
  assert.match(ui.$("import-jobs").textContent, /修正后通过命令行/);
});

test("interrupted durable running state is shown as recoverable, not live", async (t) => {
  const ui = await page(t, () => response(empty({ jobs: [job({ state: "running", counts: { ...job().counts, succeeded: 1, running: 1 } })] })));
  assert.match(ui.$("import-jobs").textContent, /上次处理已中断/);
  assert.equal(ui.doc.querySelector("[data-retry]").textContent, "继续未完成部分");
});

test("files finished while indexing does not label the job complete", async (t) => {
  const data = empty({ active: { job_id: "a".repeat(32), stage: "running" }, jobs: [job({ state: "indexing", can_retry: false, error_code: null })] });
  const ui = await page(t, () => response(data));
  assert.match(ui.$("import-jobs").textContent, /正在建立检索数据/);
  assert.doesNotMatch(ui.$("import-jobs").textContent, /导入完成/);
});

test("network loss preserves last view and never automatically repeats POST", async (t) => {
  const data = empty({ jobs: [job()] });
  const ui = await page(t, (url) => {
    if (url.startsWith("/library/state")) return response(data);
    throw new Error("Private network sentinel");
  });
  ui.doc.querySelector("[data-retry]").click(); await ui.settled();
  assert.match(ui.$("library-error").textContent, /不会重复提交/);
  assert.doesNotMatch(ui.doc.body.textContent, /Private network sentinel/);
  ui.window.dispatchEvent(new ui.window.Event("focus")); await ui.settled();
  assert.equal(ui.calls.filter((c) => c.options.method === "POST").length, 1);
  assert.ok(ui.doc.querySelector("[data-retry]"));
});

test("late per-file response cannot overwrite a newer selected job", async (t) => {
  const slow = deferred(), first = job(), second = job({ job_id: "b".repeat(32) });
  const detail = (base, name) => ({ ...base, items: [{ name, state: "succeeded", stage: "done", error_code: null }] });
  const ui = await page(t, (url) => url.startsWith("/library/state") ? response(empty({ jobs: [first, second] })) : url.endsWith(first.job_id) ? slow.promise : response(detail(second, "new-result.md")));
  const buttons = [...ui.doc.querySelectorAll(".job-actions button")].filter((b) => b.textContent === "查看逐文件进度");
  buttons[0].click(); buttons[1].click(); await until(() => ui.$("job-detail").textContent.includes("new-result"));
  slow.resolve(response(detail(first, "old-result.md")));
  await new Promise((done) => setImmediate(done));
  assert.doesNotMatch(ui.$("job-detail").textContent, /old-result/);
});

test("malformed refresh keeps existing documents and renders a controlled error", async (t) => {
  let data = empty({ documents: [{ doc_id: "d".repeat(32), deleted: false, name: "safe-note.txt", processing_state: "succeeded", revision: 1 }], total: 1 });
  const ui = await page(t, () => response(data));
  data = { enabled: true, private: "raw sentinel" };
  ui.window.dispatchEvent(new ui.window.Event("focus")); await ui.settled();
  assert.match(ui.$("documents").textContent, /safe-note/);
  assert.match(ui.$("library-error").textContent, /VIEW_INVALID/);
  assert.doesNotMatch(ui.doc.body.textContent, /raw sentinel/);
});


test("a failed new job detail never relabels the previous job files", async (t) => {
  const first = job(), second = job({ job_id: "b".repeat(32) });
  const ui = await page(t, (url) => url.startsWith("/library/state") ? response(empty({ jobs: [first, second] })) : url.endsWith(first.job_id) ? response({ ...first, items: [{ name: "first-only.txt", state: "succeeded", stage: "done" }] }) : response({ error_code: "IMPORT_NOT_FOUND" }, 404));
  const buttons = [...ui.doc.querySelectorAll(".job-actions button")].filter((b) => b.textContent === "查看逐文件进度");
  buttons[0].click(); await until(() => ui.$("job-detail").textContent.includes("first-only"));
  buttons[1].click(); await until(() => !ui.$("library-error").hidden);
  assert.doesNotMatch(ui.$("job-detail").textContent, /first-only/);
  assert.match(ui.$("job-detail").textContent, /未能读取/);
  assert.match(ui.$("job-detail-title").textContent, /逐文件进度/);
});

test("failed pagination retries the same page instead of skipping a page", async (t) => {
  const ui = await page(t, (url) => url.endsWith("offset=0") ? response(empty({ total: 120 })) : Promise.reject(new Error("synthetic outage")));
  ui.$("next-documents").click(); await ui.settled();
  ui.$("next-documents").click(); await ui.settled();
  assert.deepEqual(ui.calls.map((call) => call.url), ["/library/state?offset=0", "/library/state?offset=50", "/library/state?offset=50"]);
});

test("interrupted indexing does not claim an index process is running", async (t) => {
  const ui = await page(t, () => response(empty({ jobs: [job({ state: "indexing" })] })));
  assert.match(ui.$("import-jobs").textContent, /已中断/);
  assert.doesNotMatch(ui.$("import-jobs").textContent, /正在建立/);
});

test("active import can stop once and retry only after owned work has stopped", async (t) => {
  const identifier = "a".repeat(32);
  let data = empty({ active: { job_id: identifier, stage: "running" }, jobs: [job({ state: "indexing", can_cancel: true, can_retry: false, error_code: null })] });
  const wait = deferred();
  const ui = await page(t, (url) => {
    if (url.startsWith("/library/state")) return response(data);
    assert.equal(url, `/library/imports/${identifier}/cancel`);
    return wait.promise;
  });
  assert.equal(ui.$("progress-stop").disabled, false);
  ui.doc.querySelector("[data-cancel]").click();
  ui.doc.querySelector("[data-cancel]").click();
  assert.equal(ui.calls.filter((c) => c.url.endsWith("/cancel")).length, 1);
  data = empty({ active: { job_id: identifier, stage: "cancelling" }, jobs: [job({ state: "indexing", can_cancel: false, can_retry: false, error_code: null })] });
  wait.resolve(response({ job_id: identifier })); await ui.settled();
  assert.match(ui.$("import-jobs").textContent, /正在停止/);
  data = empty({ jobs: [job({ error_code: "IMPORT_CANCELLED", can_cancel: false })] });
  ui.window.dispatchEvent(new ui.window.Event("focus")); await ui.settled();
  assert.match(ui.$("import-jobs").textContent, /已保存的内容保留/);
  assert.ok(ui.doc.querySelector("[data-retry]"));
  assert.equal(ui.doc.querySelector("[data-reselect]"), null);
});

test("file errors, failed stage and indexing totals are visible without opening detail", async (t) => {
  const ui = await page(t, () => response(empty({
    jobs: [job({ elapsed_seconds: 123, progress: { phase: "embedding", completed: 8, total: 1312, reused: 4, eta_seconds: 150 }, failures: [{ ordinal: 4, stage: "chunking", error_code: "IMPORT_CHUNK_FAILED" }] })],
    documents: [{ doc_id: "d".repeat(32), deleted: false, name: "<b>synthetic</b>.md", processing_state: "retryable_failed", revision: 1, import_job_id: "a".repeat(32), error_code: "IMPORT_CHUNK_FAILED" }], total: 1,
  })));
  assert.match(ui.$("import-jobs").textContent, /检索数据 8 \/ 1312 · 复用 4/);
  assert.match(ui.$("import-jobs").textContent, /2 分 3 秒/);
  assert.match(ui.$("import-jobs").textContent, /检索数据预计还需约 3 分钟/);
  assert.match(ui.$("import-jobs").textContent, /第 4 个文件 · 整理资料文字时未完成/);
  assert.match(ui.$("documents").textContent, /没能读取这份文件 · 重试 · 查看原因/);
  assert.doesNotMatch(ui.$("documents").textContent, /IMPORT_CHUNK_FAILED/);
  assert.equal(ui.$("documents").querySelector("b"), null);
  assert.equal(ui.$("job-detail-panel").hidden, true);
});


const metadata = project => ({project_name:project, report_type:"说明", project_stage:"现状", document_date:"", business_version:"v1"});
const documentRow = (id, name) => ({doc_id:id.repeat(32),name,deleted:false,processing_state:"succeeded",revision:1,metadata:metadata(id)});
const documentView = row => ({doc_id:row.doc_id,name:row.name,deleted:false,archive:false,metadata:row.metadata});

test("table draft stays bound to its owner while a different detail is loading", async t => {
  const a = documentRow("a","A.txt"), b = documentRow("b","B.txt"), slow = deferred();
  const ui = await page(t, url => url.startsWith("/library/state") ? response(empty({documents:[a,b],total:2})) : url.endsWith(a.doc_id) ? slow.promise : response(documentView(b)));
  ui.doc.querySelectorAll(".document-name-button")[1].click(); await until(() => !ui.$("document-drawer").hidden);
  ui.doc.querySelectorAll(".document-name-button")[0].click();
  assert.equal(ui.$("doc-project_name").disabled, true); assert.equal(ui.$("document-drawer").hidden,true);
  slow.resolve(response(documentView(a))); await until(() => !ui.$("document-drawer").hidden);
  assert.equal(ui.$("doc-project_name").value,"a");
  ui.$("doc-project_name").value="A draft"; ui.$("doc-project_name").dispatchEvent(new ui.window.Event("input",{bubbles:true}));
  ui.$("drawer-close").click(); ui.doc.querySelector('[data-status-filter="attention"]').click();
  assert.equal(ui.$("document-drawer").hidden,false); assert.equal(ui.$("doc-project_name").value,"A draft");
  assert.match(ui.$("library-error").textContent,/先保存或取消/);
  ui.$("doc-cancel").click(); ui.$("drawer-close").click(); assert.equal(ui.$("document-drawer").hidden,true);
});


test("lost removal receipt recovers exact completed task by correlation without a second POST", async t => {
  const docs=["a","b","c"].map(x=>documentRow(x,x+".txt")); let data=empty({documents:docs,total:3}), completed, posts=0;
  const ui=await page(t,(url,options)=>{
    if(url.startsWith("/library/state")) return response(data);
    if(url==="/library/maintenance" && options?.method==="POST") {
      posts++; const params=JSON.parse(options.body);
      assert.deepEqual(params.doc_ids,docs.map(d=>d.doc_id)); assert.match(params.client_action_id,/^[0-9a-f]{32}$/);
      completed={job_id:"d".repeat(32),action:"delete",state:"succeeded",doc_ids:params.doc_ids,client_action_id:params.client_action_id,result:{removed_count:3}};
      data=empty(); throw new Error("lost local receipt");
    }
    if(url==="/library/maintenance") return response({active:null,jobs:[completed]});
    assert.fail(url);
  });
  ui.$("select-documents").click(); ui.$("bulk-remove").click();
  assert.match(ui.$("remove-title").textContent,/3 份/); ui.$("remove-confirm").click(); ui.$("remove-confirm").click();
  await until(()=>ui.$("library-notice").textContent.includes("已移除 3")); assert.equal(posts,1);
  assert.equal(ui.$("documents").querySelectorAll("[data-doc-id]").length,0);
});

test("removal dialog warns that an unfinished import makes the rebuild long", async t => {
  const doc=documentRow("a","A.txt");
  for (const [jobs, expected] of [[[job()], /未完成的导入/], [[job({state:"succeeded",can_retry:false,error_code:null,elapsed_seconds:30})], /已算好的结果会复用/]]) {
    const ui=await page(t,url=>{ if(url.startsWith("/library/state")) return response(empty({documents:[doc],total:1,jobs})); assert.fail(url); });
    ui.$("select-documents").click(); ui.$("bulk-remove").click();
    assert.match(ui.$("remove-estimate").textContent,expected); assert.doesNotMatch(ui.$("remove-estimate").textContent,/分钟/);
  }
});

test("unconfirmed removal outcome remains blocked when a different receipt has the same count", async t => {
  const doc=documentRow("a","A.txt"); const ui=await page(t,(url,options)=>{
    if(url.startsWith("/library/state"))return response(empty({documents:[doc],total:1}));
    if(options?.method==="POST")throw new Error("lost");
    return response({active:null,jobs:[{job_id:"d".repeat(32),action:"delete",state:"succeeded",client_action_id:"e".repeat(32),doc_ids:[doc.doc_id],result:{removed_count:1}}]});
  });
  ui.$("select-documents").click(); ui.$("bulk-remove").click(); ui.$("remove-confirm").click();
  await until(()=>ui.$("library-notice").textContent.includes("尚未确认"));
  assert.equal(ui.$("bulk-remove").disabled,true);
  ui.window.dispatchEvent(new ui.window.Event("focus")); await ui.settled();
  assert.equal(ui.calls.filter(c=>c.options?.method==="POST").length,1);
});

test("batch edit only sends chosen project field and validates returned count", async t => {
  const docs=["a","b"].map(x=>documentRow(x,x+".txt")); let posted;
  const ui=await page(t,(url,options)=>{
    if(url.startsWith("/library/state"))return response(empty({documents:docs,total:2}));
    posted=JSON.parse(options.body); assert.equal(url,"/library/documents/metadata");return response({updated:1});
  });
  ui.$("select-documents").click();ui.$("bulk-edit").click();ui.$("apply-project_name").click();ui.$("batch-project_name").value="自编项目";
  ui.$("batch-form").dispatchEvent(new ui.window.Event("submit",{bubbles:true,cancelable:true}));await ui.settled();
  assert.deepEqual(posted,{doc_ids:docs.map(d=>d.doc_id),patch:{project_name:"自编项目"}});
  assert.match(ui.$("library-error").textContent,/VIEW_INVALID/);assert.doesNotMatch(ui.$("library-notice").textContent,/已更新/);
});

test("empty table captions change with status filters and removed audit", async t => {
  const ui=await page(t,()=>response(empty()));assert.match(ui.$("documents").textContent,/还没有资料/);
  ui.doc.querySelector('[data-status-filter="attention"]').click();await ui.settled();assert.match(ui.$("documents").textContent,/没有找到匹配/);
  ui.$("removed-records").click();await ui.settled();assert.match(ui.$("documents").textContent,/没有已移除记录/);
});

test("permanent file failure shows its reason without a native reselection action", async t => {
  const doc={...documentRow("a","修正.txt"),processing_state:"permanent_failed",error_code:"IMPORT_NO_TEXT",import_job_id:"b".repeat(32)};
  const ui=await page(t,url => url.startsWith("/library/state") ? response(empty({documents:[doc],total:1})) : response(documentView(doc)));
  assert.equal([...ui.doc.querySelectorAll(".document-failure button")].some(b=>b.textContent === "重试"), false);
  [...ui.doc.querySelectorAll(".document-failure button")].find(b=>b.textContent === "查看原因").click(); await until(()=>!ui.$("document-drawer").hidden);
  assert.match(ui.$("drawer-error-details").textContent, /没有提取到可用文字/);
  assert.equal(ui.calls.some(c=>c.options?.method === "POST"),false);
});

test("an explicit removal admission rejection releases the page for a fresh confirmation", async t => {
  const doc=documentRow("a","A.txt");const ui=await page(t,(url,options)=>url.startsWith("/library/state")?response(empty({documents:[doc],total:1})):response({error_code:"IMPORT_BUSY"},409));
  ui.$("select-documents").click();ui.$("bulk-remove").click();ui.$("remove-confirm").click();await ui.settled();
  assert.equal(ui.$("bulk-remove").disabled,false);
  assert.match(ui.$("library-error").textContent,/IMPORT_BUSY/);assert.equal(ui.calls.filter(c=>c.options?.method==="POST").length,1);
});

test("status chips, unfilled projects and the open row are visible at a glance", async t => {
  const a = documentRow("a", "A.txt");
  const b = { ...documentRow("b", "B.txt"), processing_state: "retryable_failed", error_code: "IMPORT_CHUNK_FAILED", metadata: { ...metadata(""), project_stage: "" } };
  const c = { ...documentRow("c", "C.txt"), processing_state: "running", metadata: metadata("") };
  const ui = await page(t, url => url.startsWith("/library/state") ? response(empty({ documents: [a, b, c], total: 3 })) : response(documentView(a)));
  const rows = () => [...ui.doc.querySelectorAll("#documents tr[data-document-id]")];
  assert.deepEqual(rows().map(r => [r.querySelector(".document-state").textContent, r.querySelector(".document-state").classList.item(1)]), [["可用", "state-ok"], ["需要处理", "state-attention"], ["正在导入", "state-progress"]]);
  assert.deepEqual(rows().map(r => r.querySelector(".document-project").textContent), ["a现状", "未填写", "未填项目现状"]);
  assert.doesNotMatch(ui.$("documents").textContent, /—|未填阶段/);
  ui.doc.querySelectorAll(".document-name-button")[0].click(); await until(() => !ui.$("document-drawer").hidden);
  assert.deepEqual(rows().map(r => [r.classList.contains("active"), r.getAttribute("aria-current")]), [[true, "true"], [false, null], [false, null]]);
  ui.$("drawer-close").click();
  assert.ok(rows().every(r => !r.classList.contains("active") && !r.hasAttribute("aria-current")));
});

test("detail drawer sits beside one column holding the table and secondary sections", async t => {
  const ui = await page(t, () => response(empty()));
  for (const id of ["documents", "removed-records", "import-history"]) assert.ok(ui.$(id).closest(".library-main"));
  assert.equal(ui.$("document-drawer").closest(".library-main"), null);
  assert.equal(ui.$("document-drawer").parentElement, ui.$("library-content"));
});

const removing = (identifier, doc) => ({ job_id: identifier, kind: "maintenance", action: "delete", stage: "running", doc_ids: [doc.doc_id] });

test("stop stays usable during a background read and is sent once for the same removal", async t => {
  const identifier = "f".repeat(32), doc = documentRow("a", "A.txt"), read = deferred();
  let data = empty({ documents: [doc], total: 1, active: removing(identifier, doc) }), hold = false, cancels = 0;
  const ui = await page(t, url => {
    if (url.startsWith("/library/state")) return hold ? read.promise : response(data);
    if (url === `/library/maintenance/${identifier}/cancel`) { cancels++; data = { ...data, active: { ...data.active, stage: "cancelling" } }; return response({ job_id: identifier }); }
    if (url === "/library/maintenance") return response({ active: data.active, jobs: [] });
    assert.fail(url);
  });
  assert.equal(ui.$("progress-stop").hidden, false);
  hold = true; ui.window.dispatchEvent(new ui.window.Event("focus"));
  await until(() => ui.doc.querySelector(".service-panel").dataset.checking === "true");
  assert.equal(ui.$("progress-stop").disabled, false);
  ui.$("progress-stop").click(); ui.$("progress-stop").click();
  assert.equal(cancels, 0); assert.equal(ui.$("progress-stop").disabled, true);
  hold = false; read.resolve(response(data));
  await until(() => cancels === 1); await ui.settled();
  assert.equal(cancels, 1);
  assert.match(ui.$("import-progress-title").textContent, /正在停止移除/);
  assert.equal(ui.$("progress-stop").hidden, true);
});

test("a stop queued during a read is dropped when that task already finished", async t => {
  const identifier = "f".repeat(32), doc = documentRow("a", "A.txt"), read = deferred();
  let data = empty({ documents: [doc], total: 1, active: removing(identifier, doc) }), hold = false;
  const ui = await page(t, url => {
    if (url.startsWith("/library/state")) return hold ? read.promise : response(data);
    if (url === "/library/maintenance") return response({ active: data.active, jobs: [] });
    assert.fail(url);
  });
  hold = true; ui.window.dispatchEvent(new ui.window.Event("focus"));
  await until(() => ui.doc.querySelector(".service-panel").dataset.checking === "true");
  ui.$("progress-stop").click();
  data = empty({ documents: [doc], total: 1 }); hold = false; read.resolve(response(data)); await ui.settled();
  assert.equal(ui.calls.filter(c => c.options?.method === "POST").length, 0);
  assert.equal(ui.$("import-progress").hidden, true);
});

test("a discarded queued stop keeps polling the replacement task until completion", async t => {
  const first = "e".repeat(32), replacement = "f".repeat(32), doc = documentRow("a", "A.txt");
  const read = deferred(), timers = new Map(), posts = [];
  let now = 0, nextTimer = 0, stateReads = 0;
  let data = empty({ documents: [doc], total: 1, active: removing(first, doc) });
  const advance = async milliseconds => {
    now += milliseconds;
    for (const [identifier, timer] of [...timers]) {
      if (timer.due <= now) { timers.delete(identifier); timer.callback(); }
    }
    await new Promise(done => setImmediate(done));
  };
  const ui = await page(t, (url, options) => {
    if (options?.method === "POST") { posts.push(url); return response({ job_id: replacement }); }
    if (url.startsWith("/library/state")) return ++stateReads === 2 ? read.promise : response(data);
    if (url === "/library/maintenance") return response({ active: data.active, jobs: [] });
    assert.fail(url);
  }, window => {
    window.setTimeout = (callback, delay) => {
      const identifier = ++nextTimer;
      timers.set(identifier, { callback, due: now + delay });
      return identifier;
    };
    window.clearTimeout = identifier => timers.delete(identifier);
  });
  await advance(1500); // The normal background poll is held; no focus/manual refresh.
  await until(() => stateReads === 2 && ui.doc.querySelector(".service-panel").dataset.checking === "true");
  ui.$("progress-stop").click();
  assert.equal(ui.$("progress-stop").disabled, true);
  data = empty({ documents: [doc], total: 1, active: removing(replacement, doc) });
  read.resolve(response(data)); await ui.settled();
  assert.deepEqual(posts, [], "the queued stop belongs to the old task, never its replacement");
  assert.equal(ui.$("progress-stop").disabled, false);
  const afterReplacement = stateReads;
  data = { ...data, active: { ...data.active, stage: "restoring" } };
  await advance(15000); await ui.settled();
  assert.ok(stateReads > afterReplacement, "automatic polling must resume after discarding the queued stop");
  assert.match(ui.$("import-progress-title").textContent, /正在恢复问答/);
  data = empty();
  await advance(15000); await ui.settled();
  assert.equal(ui.$("import-progress").hidden, true, "replacement completion must appear without user refresh");
  assert.deepEqual(posts, []);
});

test("select all on a multi-page list says it only covers this page", async t => {
  const docs = ["a", "b"].map(x => documentRow(x, x + ".txt"));
  const ui = await page(t, () => response(empty({ documents: docs, total: 60 })));
  assert.equal(ui.$("select-documents").title, "全选本页");
  ui.$("select-documents").click();
  assert.equal(ui.$("bulk-count").textContent, "已选择本页 2 份");
});

test("saved files with skipped content say what was left out, without codes or detail", async (t) => {
  const partial = job({ state: "succeeded", error_code: null, can_retry: false, partial: 2 });
  const items = [
    { name: "synthetic-tables.pdf", state: "succeeded", stage: "done", error_code: null, skipped: { pdf_table_pages_skipped: 3, pdf_table_pages_skipped_structure_error: 0, pdf_table_pages_skipped_parser_error: 1, pdf_table_pages_skipped_document_limit: 2, pptx_invalid_graphics: 0 } },
    { name: "synthetic-deck.pptx", state: "succeeded", stage: "done", error_code: null, skipped: { pptx_invalid_graphics: 2 } },
    { name: "synthetic.txt", state: "succeeded", stage: "done", error_code: null, skipped: { pdf_table_pages_skipped: 0, pptx_invalid_graphics: 0 } },
    { name: "older-import.txt", state: "succeeded", stage: "done", error_code: null, skipped: null },
  ];
  const ui = await page(t, (url) => url.startsWith("/library/state") ? response(empty({ jobs: [partial] })) : response({ ...partial, items }));
  assert.match(ui.$("import-jobs").textContent, /已保存的文件中有 2 份部分内容未提取/);
  [...ui.doc.querySelectorAll(".job-actions button")].find((b) => b.textContent === "查看逐文件进度").click();
  await until(() => ui.$("job-detail").textContent.includes("older-import"));
  const rows = [...ui.$("job-detail").querySelectorAll(".file-progress")].map((row) => row.textContent);
  assert.match(rows[0], /内容已保存，部分未提取/);
  assert.match(rows[0], /3 页的表格未提取（表格识别出错 1 页、全文表格达到累计上限 2 页），这些页的文字已保存/);
  assert.match(rows[1], /2 个图表或 SmartArt 结构无效，已跳过/);
  assert.doesNotMatch(rows[2] + rows[3], /未提取/);
  assert.doesNotMatch(ui.$("job-detail").textContent, /pdf_table|pptx_/);
});

test("pages whose OCR failed are listed as content left out, an OCR-off zero is not (#34)", async (t) => {
  const partial = job({ state: "succeeded", error_code: null, can_retry: false, partial: 1 });
  const items = [
    { name: "synthetic-scan.pdf", state: "succeeded", stage: "done", error_code: null, skipped: { pdf_table_pages_skipped: 0, pptx_invalid_graphics: 0, pdf_ocr_pages_failed: 2 } },
    { name: "synthetic-text.pdf", state: "succeeded", stage: "done", error_code: null, skipped: { pdf_table_pages_skipped: 0, pptx_invalid_graphics: 0, pdf_ocr_pages_failed: 0 } },
  ];
  const ui = await page(t, (url) => url.startsWith("/library/state") ? response(empty({ jobs: [partial] })) : response({ ...partial, items }));
  [...ui.doc.querySelectorAll(".job-actions button")].find((b) => b.textContent === "查看逐文件进度").click();
  await until(() => ui.$("job-detail").textContent.includes("synthetic-text"));
  const rows = [...ui.$("job-detail").querySelectorAll(".file-progress")].map((row) => row.textContent);
  assert.match(rows[0], /2 页没有文字层，文字识别（OCR）失败，这些页没有文字/);
  assert.doesNotMatch(rows[1], /未提取|OCR/);
  assert.doesNotMatch(ui.$("job-detail").textContent, /pdf_ocr/);
});

test("unknown skip reasons and partial counts above the saved files are refused", async (t) => {
  const partial = job({ state: "succeeded", error_code: null, can_retry: false, partial: 1 });
  const ui = await page(t, (url) => url.startsWith("/library/state") ? response(empty({ jobs: [partial] })) : response({ ...partial, items: [{ name: "synthetic.pdf", state: "succeeded", stage: "done", error_code: null, skipped: { raw_exception_text: 1 } }] }));
  [...ui.doc.querySelectorAll(".job-actions button")].find((b) => b.textContent === "查看逐文件进度").click();
  await until(() => !ui.$("library-error").hidden);
  assert.match(ui.$("library-error").textContent, /VIEW_INVALID/);
  assert.doesNotMatch(ui.$("job-detail").textContent, /raw_exception_text/);
  const over = await page(t, () => response(empty({ jobs: [job({ partial: 3 })] })));
  assert.match(over.$("library-error").textContent, /VIEW_INVALID/);
});

test("no remaining time is shown when the engine has no estimate", async (t) => {
  const ui = await page(t, () => response(empty({
    jobs: [job({ progress: { phase: "keyword", completed: 8, total: 8, reused: 4, eta_seconds: null } })],
  })));
  assert.match(ui.$("import-jobs").textContent, /检索数据 8 \/ 8/);
  assert.doesNotMatch(ui.$("import-jobs").textContent, /预计还需/);
});
