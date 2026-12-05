"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const messages = {
    WEB_SETTINGS_UNAVAILABLE: "此入口暂不可用，请检查服务配置后重新打开网页搜索设置。",
    WEB_SETTINGS_STALE: "设置已在其他页面修改，已重新核对当前值；请检查后再保存。",
    WEB_POLICY_INVALID: "请检查网站地址和敏感词，网站地址不能包含网址路径。",
    WEB_STORAGE_FAILED: "设置未能保存，请检查服务数据目录权限后重试。",
    REQUEST_TOO_LARGE: "设置内容过多，请减少条目。",
    WEB_SETTINGS_TOO_LARGE: "设置内容过多，请减少条目。",
  };
  let state = null, stateEpoch = 0, dirty = false, saving = false, importEpoch = 0;
  const lines = (id) => $(id).value.split(/\r?\n/).map(v => v.trim()).filter(Boolean);
  const error = (code) => { const safe = /^[A-Z][A-Z0-9_]{0,63}$/.test(code || "") ? code : "NETWORK_FAILED", panel = $("network-error"); panel.replaceChildren(); const p=document.createElement("p"); p.textContent=messages[safe] || "操作未完成，请核对自动读取的保存状态并检查输入后再试。"; const details=document.createElement("details"), summary=document.createElement("summary"), value=document.createElement("code"); summary.textContent="技术详情"; value.textContent=safe; details.className="technical-details"; details.append(summary,value); panel.append(p,details); panel.hidden=false; };
  const clearError = () => { $("network-error").hidden = true; $("network-error").textContent = ""; };

  async function api(url, body) {
    const options = { cache: "no-store", credentials: "same-origin", redirect: "error" };
    if (body !== undefined) {
      options.method = "POST";
      options.headers = { "Content-Type": "application/json" };
      options.body = JSON.stringify(body);
      if (new TextEncoder().encode(options.body).length > 8192) throw new Error("REQUEST_TOO_LARGE");
    }
    const response = await fetch(url, options);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error_code);
    return result;
  }

  function controls() {
    $("settings-fields").disabled = saving || !state;
    for (const id of ["network-allow", "network-deny", "network-sensitive", "network-include-subdomains", "network-preset", "network-preset-add", "network-import"]) $(id).disabled = saving || !state;
    for (const button of document.querySelectorAll("[data-policy-save]")) button.disabled = saving || !state;
    $("network-enabled").disabled = saving || !state || dirty;
    for (const button of document.querySelectorAll("[data-policy-reset]")) button.disabled = saving || !state || !dirty;
  }
  function showState(value) {
    importEpoch += 1;
    state = value;
    dirty = false;
    $("network-enabled").checked = value.policy.enabled;
    $("network-include-subdomains").checked = value.policy.include_subdomains === true;
    for (const [id, key] of [["network-allow", "allowed_domains"], ["network-deny", "denied_domains"], ["network-sensitive", "sensitive_terms"]]) $(id).value = value.policy[key].join("\n");
    $("network-preset").replaceChildren();
    const prompt = document.createElement("option"); prompt.value = ""; prompt.textContent = "选择一组网站"; $("network-preset").append(prompt);
    for (const preset of value.domain_presets || []) {
      if (typeof preset?.id !== "string" || typeof preset.label !== "string" || !Array.isArray(preset.domains) || preset.domains.some(v => typeof v !== "string")) continue;
      const option = document.createElement("option"); option.value = preset.id; option.textContent = preset.label; $("network-preset").append(option);
    }
    $("credential-status").textContent = value.credential_configured ? "已配置 · 搜索时检查可用性" : "尚未配置搜索密钥，请在服务环境中配置后重新读取";
    $("network-status").textContent = !value.settings_valid ? "保存的设置无法读取，已停用。请核对并重新保存。" : value.policy.enabled && !value.capabilities?.network_qa ? "此运行模式暂不支持网页搜索问答。" : "";
    $("network-status").hidden = !$("network-status").textContent;
  }
  async function reload(preserveError = false) {
    const ticket = ++stateEpoch;
    if (!preserveError) clearError(); saving = true; controls();
    try { const value = await api("/network/state"); if (ticket === stateEpoch) showState(value); }
    catch (e) { if (ticket === stateEpoch) { state = null; error(e.message); $("network-status").textContent = "未能读取设置，正在自动核对。"; $("network-status").hidden = false; } }
    finally { if (ticket === stateEpoch) { saving = false; controls(); } }
  }
  async function mutate(url, body) {
    if (!state || saving) return;
    const ticket = ++stateEpoch;
    let reread = false;
    clearError(); saving = true; controls();
    try { const value = await api(url, { revision: state.revision, ...body }); if (ticket === stateEpoch) showState(value); }
    catch (e) {
      if (ticket === stateEpoch) {
        // A response may be lost after the write. Never automatically repeat a mutation.
        if (e.message === "REQUEST_TOO_LARGE") { error(e.message); return; }
        state = null; error(e.message); $("network-status").textContent = "正在重新核对保存结果，不会重复提交。"; $("network-status").hidden = false; reread = true;
      }
    } finally { if (ticket === stateEpoch) { saving = false; controls(); if (reread) void reload(true); } }
  }

  const changed = (event) => { if (event.target?.id === "network-enabled") return; importEpoch += 1; dirty = true; controls(); $("network-status").textContent = "下方有未保存修改，请先保存或取消后再切换开关。"; $("network-status").hidden = false; };
  $("network-settings").addEventListener("input", changed);
  for (const id of ["network-allow", "network-deny", "network-sensitive", "network-include-subdomains"]) $(id).addEventListener("input", changed);
  $("network-include-subdomains").addEventListener("change", changed);
  function appendDomains(domains) {
    const merged = [...new Set([...lines("network-allow"), ...domains])];
    if (!domains.length || merged.length > 32) { error("WEB_POLICY_INVALID"); return false; }
    $("network-allow").value = merged.join("\n"); changed({ target: $("network-allow") });
    $("network-allow").closest("details").open = true;
    return true;
  }
  $("network-preset-add").addEventListener("click", () => {
    if (!state || saving) return;
    const preset = (state.domain_presets || []).find(value => value.id === $("network-preset").value);
    if (preset && appendDomains(preset.domains)) $("network-import-status").textContent = "已加入待保存名单；请检查后点击保存修改。";
  });
  $("network-import").addEventListener("change", async () => {
    const input = $("network-import"), file = input.files?.[0], ticket = stateEpoch, imported = ++importEpoch;
    input.value = "";
    if (!file || !state || saving) return;
    if (file.size > 8192) { error("REQUEST_TOO_LARGE"); return; }
    try {
      const content = await file.text();
      if (ticket !== stateEpoch || imported !== importEpoch || saving || !state) return;
      const domains = content.replace(/^\uFEFF/, "").split(/[\r\n,;，；]+/).map(v => v.trim()).filter(Boolean);
      if (domains.some(v => v.length > 253 || !/^(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,63}$/i.test(v))) { error("WEB_POLICY_INVALID"); return; }
      if (appendDomains(domains.map(v => v.toLowerCase()))) $("network-import-status").textContent = `已导入 ${new Set(domains.map(v => v.toLowerCase())).size} 个域名到待保存名单；请检查后保存。`;
    } catch { error("WEB_POLICY_INVALID"); }
  });
  $("network-enabled").addEventListener("change", () => { if (state && !dirty && !saving) void mutate("/network/settings", { policy: { ...state.policy, enabled: $("network-enabled").checked } }); });
  for (const button of document.querySelectorAll("[data-policy-reset]")) button.addEventListener("click", () => { if (state && !saving) { showState(state); controls(); } });
  $("network-settings").addEventListener("submit", (event) => {
    event.preventDefault();
    void mutate("/network/settings", { policy: { enabled: $("network-enabled").checked, provider: "deepseek", allowed_domains: lines("network-allow"), denied_domains: lines("network-deny"), sensitive_terms: lines("network-sensitive"), include_subdomains: $("network-include-subdomains").checked } });
  });
  window.addEventListener("focus", () => { if (!saving && !dirty) void reload(); });
  window.addEventListener("pagehide", () => { stateEpoch += 1; });
  window.addEventListener("pageshow", (event) => { if (event.persisted) void reload(); });
  void reload();
  setInterval(() => { if (!document.hidden && !saving && !dirty) void reload(true); }, 15000);
})();
