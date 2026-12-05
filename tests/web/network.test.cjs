"use strict";
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { JSDOM } = require("jsdom");
const root = path.resolve(__dirname, "../../src/kb_agent/web");
const html = fs.readFileSync(path.join(root, "network.html"), "utf8");
const script = fs.readFileSync(path.join(root, "network.js"), "utf8");
const response = (body, status = 200) => ({ ok: status < 400, json: async () => structuredClone(body) });
const state = (enabled = true, changes = {}) => ({ revision: "a".repeat(32), settings_valid: true, credential_configured: false, policy: { enabled, provider: "deepseek", allowed_domains: ["www.gov.cn"], denied_domains: [], sensitive_terms: [] }, ...changes });
const deferred = () => { let resolve; const promise = new Promise(done => { resolve = done; }); return { promise, resolve }; };
const tick = () => new Promise(done => setImmediate(done));
async function until(check) { for (let i = 0; i < 100; i++) { if (check()) return; await tick(); } assert.fail("DOM did not settle"); }
async function page(t, handler, wait = true) {
  const dom = new JSDOM(html, { url: "http://127.0.0.1:8765/network", runScripts: "outside-only" });
  t.after(() => dom.window.close());
  const w = dom.window, calls = [], $ = id => w.document.getElementById(id);
  w.TextEncoder = TextEncoder;
  w.fetch = async (url, options) => { calls.push({ url, options }); return handler(url, options); };
  w.eval(script);
  if (wait) await until(() => !$("settings-fields").disabled);
  return { w, $, calls, submit: id => $(id).dispatchEvent(new w.Event("submit", { bubbles: true, cancelable: true })), input: (id, value) => { $(id).value = value; $(id).dispatchEvent(new w.Event("input", { bubbles: true })); } };
}

test("settings default off, have no duplicated preview and never search", async t => {
  const ui = await page(t, url => response(url === "/network/state" ? state(false) : {}));
  assert.equal(ui.$("preview-form"), null);
  assert.equal(ui.$("network-enabled").checked, false);
  assert.match(ui.w.document.body.textContent, /回答默认使用本地资料/);
  assert.deepEqual(ui.calls.map(c => c.url), ["/network/state"]);
  assert.equal(ui.w.localStorage.length, 0);
  assert.equal(ui.w.sessionStorage.length, 0);
});

test("switch saves once with the stored policy, without starting search", async t => {
  const pending=deferred();
  const ui=await page(t,(url,options)=>options.method==="POST"?pending.promise:response(state(false)));
  assert.equal(ui.$("network-enabled").getAttribute("role"),"switch");
  ui.$("network-enabled").click();ui.$("network-enabled").click();
  await until(()=>ui.calls.some(c=>c.options?.method==="POST"));
  const posts=ui.calls.filter(c=>c.options?.method==="POST");
  assert.equal(posts.length,1);assert.equal(posts[0].url,"/network/settings");
  assert.deepEqual(JSON.parse(posts[0].options.body).policy,{...state(false).policy,enabled:true});
  assert.equal(ui.$("network-enabled").disabled,true);
  pending.resolve(response(state(true)));await until(()=>!ui.$("network-enabled").disabled);
  assert.equal(ui.calls.some(c=>/search|proposals/.test(c.url)),false);
});

test("unsaved advanced edits cannot be sent implicitly by the switch", async t => {
  const ui=await page(t,()=>response(state(false)));
  ui.input("network-sensitive","自编未保存词");
  assert.equal(ui.$("network-enabled").disabled,true);
  ui.$("network-enabled").click();assert.equal(ui.calls.length,1);
  ui.w.document.querySelector("[data-policy-reset]").click();
  assert.equal(ui.$("network-sensitive").value,"");
  assert.equal(ui.$("network-enabled").disabled,false);
  assert.equal(ui.calls.length,1);
});
test("advanced policy fields belong to settings form and stay local until saved", async t => {
  const ui = await page(t, () => response(state()));
  for (const id of ['network-allow','network-deny','network-sensitive']) {
    assert.equal(ui.$(id).form, ui.$('network-settings'));
    assert.equal(ui.$(id).disabled, false);
  }
  ui.input('network-sensitive', '自编内部词');
  assert.equal(ui.$('network-enabled').disabled, true);
  assert.equal(ui.calls.filter(c => c.options?.method === 'POST').length, 0);
});
test("external save submits one complete policy and disables fields until receipt", async t => {
  const pending = deferred();
  const ui = await page(t, (url, options) => options.method === 'POST' ? pending.promise : response(state()));
  ui.input('network-allow','www.gov.cn\nwww.stats.gov.cn');
  ui.w.document.querySelector('[data-policy-save]').click();
  await until(() => ui.calls.some(c => c.options.method === 'POST'));
  const posts = ui.calls.filter(c => c.options.method === 'POST');
  assert.equal(posts.length,1);
  assert.deepEqual(JSON.parse(posts[0].options.body).policy.allowed_domains,['www.gov.cn','www.stats.gov.cn']);
  assert.equal(ui.$('network-allow').disabled,true);
  pending.resolve(response(state())); await until(() => !ui.$('network-allow').disabled);
});

test("credentials show configuration status with no secret entry or write routes", async t => {
  const ui = await page(t, () => response(state(true, { credential_configured: true })));
  for (const id of ["network-key", "credential-form", "credential-clear", "credential-fields"]) {
    assert.equal(ui.$(id), null);
  }
  assert.match(ui.w.document.body.textContent, /服务环境配置/);
  assert.match(ui.$("credential-status").textContent, /已配置/);
  assert.deepEqual(ui.calls.map(call => call.url), ["/network/state"]);
  ui.input("network-sensitive", "内部简称");
  await tick();
  assert.equal(ui.calls.length, 1);
  assert.equal(ui.$("network-sensitive").value, "内部简称");
  assert.equal(ui.w.localStorage.length, 0);
  assert.equal(ui.w.sessionStorage.length, 0);
});

test("UTF8 body cap stops oversized Chinese settings locally", async t => {
  const ui = await page(t, () => response(state()));
  ui.input("network-sensitive", "公".repeat(2800)); ui.submit("network-settings");
  await until(() => !ui.$("settings-fields").disabled);
  assert.equal(ui.calls.length, 1);
  assert.match(ui.$("network-error").textContent, /内容过多/);
});

test("BFCache return refreshes revision and unlocks form despite late first read", async t => {
  const pending = deferred(); let count = 0;
  const ui = await page(t, () => ++count === 1 ? pending.promise : response(state(false, { revision: "c".repeat(32) })), false);
  ui.w.dispatchEvent(new ui.w.PageTransitionEvent("pagehide", { persisted: true }));
  ui.w.dispatchEvent(new ui.w.PageTransitionEvent("pageshow", { persisted: true }));
  await until(() => !ui.$("settings-fields").disabled);
  pending.resolve(response(state())); await tick();
  assert.equal(ui.$("network-enabled").checked, false);
  assert.equal(ui.$("settings-fields").disabled, false);
  assert.equal(ui.calls.length, 2);
});

test("preset groups and company import stay drafts until explicit save including subdomain scope", async t => {
  const saved = state(true, { domain_presets: [{ id: "public", label: "自编公共来源组", domains: ["www.stats.gov.cn"] }] });
  const ui = await page(t, () => response(saved));
  ui.$("network-preset").value = "public"; ui.$("network-preset-add").click();
  assert.match(ui.$("network-allow").value, /www.stats.gov.cn/);
  assert.equal(ui.calls.length, 1);
  const input = ui.$("network-import");
  Object.defineProperty(input, "files", { value: [{ size: 70, text: async () => "company.example;WWW.EXAMPLE.ORG\ncompany.example" }] });
  input.dispatchEvent(new ui.w.Event("change", { bubbles: true }));
  await until(() => ui.$("network-import-status").textContent.includes("已导入 2"));
  assert.equal(ui.calls.length, 1);
  assert.equal(ui.$("network-enabled").disabled, true);
  ui.$("network-include-subdomains").checked = true;
  ui.$("network-include-subdomains").dispatchEvent(new ui.w.Event("change", { bubbles: true }));
  ui.submit("network-settings"); await until(() => ui.calls.some(call => call.options?.method === "POST"));
  const policy = JSON.parse(ui.calls.find(call => call.options?.method === "POST").options.body).policy;
  assert.deepEqual(policy.allowed_domains, ["www.gov.cn", "www.stats.gov.cn", "company.example", "www.example.org"]);
  assert.equal(policy.include_subdomains, true);
  assert.equal(ui.calls.some(call => /search|proposals/.test(call.url)), false);
  assert.match(ui.w.document.body.textContent, /不能保证 DeepSeek 服务端只搜索这些网站/);
});

test("company import rejects URLs and oversized lists without posting or replacing the draft", async t => {
  const ui = await page(t, () => response(state()));
  const before = ui.$("network-allow").value, input = ui.$("network-import");
  Object.defineProperty(input, "files", { configurable: true, value: [{ size: 30, text: async () => "https://private.example/path" }] });
  input.dispatchEvent(new ui.w.Event("change", { bubbles: true }));
  await until(() => !ui.$("network-error").hidden);
  assert.equal(ui.$("network-allow").value, before);
  assert.equal(ui.w.document.body.textContent.includes("private.example"), false);
  Object.defineProperty(input, "files", { value: [{ size: 8193, text: async () => assert.fail("oversized file read") }] });
  input.dispatchEvent(new ui.w.Event("change", { bubbles: true })); await tick();
  assert.match(ui.$("network-error").textContent, /内容过多/);
  assert.equal(ui.calls.length, 1);
});

test("pending company import cannot overwrite a newer manual domain draft", async t => {
  const pending = deferred(), ui = await page(t, () => response(state()));
  Object.defineProperty(ui.$("network-import"), "files", { value: [{ size: 20, text: () => pending.promise }] });
  ui.$("network-import").dispatchEvent(new ui.w.Event("change", { bubbles: true }));
  ui.input("network-allow", "manual.example");
  pending.resolve("late.example"); await tick(); await tick();
  assert.equal(ui.$("network-allow").value, "manual.example");
  assert.equal(ui.calls.length, 1);
});
