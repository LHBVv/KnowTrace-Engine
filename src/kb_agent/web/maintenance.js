"use strict";
const $ = (id) => document.getElementById(id);
const m = { active: null, posting: false, ready: false, readEpoch: 0 };
const actions = { delete_run: "删除问答记录", delete: "移除并更新资料查找", rebuild: "修复检索数据", migrate: "更新检索配置", relocate: "旧版原文件关联（已停用）", duplicates: "查找重复资料", backup: "旧版备份（已停用）", restore_preview: "旧版备份校验（已停用）", restore: "旧版恢复（已停用）", diagnostics: "旧版问题报告另存（已停用）", feedback_export: "旧版反馈导出（已停用）" };
const retiredActions = new Set(["backup", "restore_preview", "restore", "diagnostics", "feedback_export", "relocate"]);
const reasons = { RUN_DELETE_FAILED: "删除清理未完成，部分内容可能仍在磁盘。请重试此操作；已生效的删除标记会保留。", DOCUMENT_HASH_MISMATCH: "文件内容与原记录不一致，请正常重新导入。", DOCUMENT_DELETED: "资料已删除，旧任务不能将其恢复。", MAINTENANCE_CANCELLED: "已停止；已生效的删除会保留，可修复检索数据完成同步。", IMPORT_BUSY: "有问答、导入或维护正在进行，请稍后重试。", INDEX_FINGERPRINT_MISMATCH: "资料与当前检索配置不同，请选择更新。", LIBRARY_DESKTOP_REQUIRED: "当前服务未启用资料管理，请检查启动配置。", MAINTENANCE_FAILED: "维护未完成，请检查磁盘空间、模型配置或文件访问权限，再重试。" };
const validId = (v) => typeof v === "string" && /^[0-9a-f]{32}$/.test(v);
function el(tag, text, cls) { const n = document.createElement(tag); n.textContent = text ?? ""; if (cls) n.className = cls; return n; }
const safeCode = code => /^[A-Z][A-Z0-9_]{0,63}$/.test(code || "") ? code : "MAINTENANCE_FAILED";
function technical(parent, code, identifier) { const details = el("details",undefined,"technical-details"); details.append(el("summary","技术详情")); if(code) details.append(el("code",safeCode(code))); if(validId(identifier)) details.append(el("code",`任务标识：${identifier}`)); parent.append(details); }
function failure(code) { const panel=$("maintenance-error"); panel.hidden=!code; panel.replaceChildren(); if(code) { const safe=safeCode(code); panel.append(el("p",reasons[safe] || "操作未完成，请检查剩余空间或文件权限后重试。")); technical(panel,safe); } }
async function api(url, body) {
  const r = await fetch(url, body === undefined ? { cache: "no-store", credentials: "same-origin" } : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), credentials: "same-origin" });
  const value = await r.json(); if (!r.ok) throw new Error(value.error_code || "MAINTENANCE_FAILED"); return value;
}
function controls() {
  for (const button of document.querySelectorAll("main button")) button.disabled = m.posting || !m.ready || !!m.active;
  for (const b of document.querySelectorAll("[data-cancel]")) b.disabled = m.posting;
}
async function mutate(url, body) { if (m.posting) return; m.posting = true; m.readEpoch += 1; controls(); failure(null); try { await api(url, body); } catch (e) { failure(e.message); } finally { m.posting = false; await refresh(); } }
function start(action, params = {}) { return mutate("/library/maintenance", { action, confirmed: true, ...params }); }
function renderJobs(data) {
  m.active = data.active; m.ready = true;
  $("maintenance-status").textContent = data.active ? "正在执行操作，问答暂时停用。" : "";
  $("maintenance-status").hidden = !data.active;
  $("operation-progress").hidden = !data.active && !data.jobs.length;
  $("maintenance-jobs").replaceChildren();
  const requestedJob = new URLSearchParams(location.search).get("job");
  if (validId(requestedJob) && !data.jobs.some(job => job.job_id === requestedJob)) { $("operation-progress").hidden = false; $("maintenance-jobs").append(el("p", "尚未找到你刚提交的操作，正在自动核对；较早记录可能已移出最近列表。", "job-warning")); }
  for (const job of data.jobs) {
    if (!validId(job.job_id) || !(job.action in actions)) continue;
    const row = el("article", undefined, "job-card"); row.append(el("strong", actions[job.action]), el("p", ({ queued: "等待处理", running: "正在处理", succeeded: "已完成", failed: "未完成" })[job.state] || "未知状态"));
    if (job.job_id === requestedJob) { row.dataset.currentJob = "true"; row.prepend(el("strong", "你刚提交的任务")); }
    if (job.error_code && !retiredActions.has(job.action)) row.append(el("p", reasons[safeCode(job.error_code)] || "这项操作未完成，请检查剩余空间或文件权限，再选择重试。", "library-hint"));
    technical(row,job.error_code,job.job_id);
    if (retiredActions.has(job.action)) row.append(el("p", "这项旧版操作已停用，仅保留历史记录。", "library-hint"));
    if (data.active?.job_id === job.job_id && !retiredActions.has(job.action)) { const b = el("button", "停止本次维护", "text-button"); b.type = "button"; b.dataset.cancel = "true"; b.addEventListener("click", () => mutate(`/library/maintenance/${job.job_id}/cancel`, {})); row.append(b); }
    if (!data.active && ["failed", "queued", "running"].includes(job.state) && !retiredActions.has(job.action)) { const b = el("button", "重试此操作", "text-button"); b.type = "button"; b.addEventListener("click", () => mutate(`/library/maintenance/${job.job_id}/retry`, { confirmed: true })); row.append(b); }
    $("maintenance-jobs").append(row);
  }
  const scan = data.jobs.find((job) => job.action === "duplicates" && job.state === "succeeded");
  $("duplicates")?.replaceChildren();
  if (scan && $("duplicates")) { for (const pair of scan.result?.pairs || []) $("duplicates").append(el("p", `${pair.left_name} ↔ ${pair.right_name}：${pair.kind === "same_text_sample" ? "抽样文字一致" : "抽样文字相似"}`)); if (!scan.result?.pairs?.length) $("duplicates").append(el("p", "没有发现达到当前阈值的重复资料提示。")); }
  controls(); for (const b of document.querySelectorAll("[data-cancel]")) b.disabled = m.posting;
}
async function refresh() {
  const ticket = ++m.readEpoch;
  try {
    const data = await api("/library/maintenance");
    if (ticket !== m.readEpoch) return;
    renderJobs(data);
  } catch (e) { if (ticket === m.readEpoch) failure(e.message); }
}
for (const button of document.querySelectorAll("[data-action]")) button.addEventListener("click", () => start(button.dataset.action));
window.addEventListener("focus", () => { if (!m.posting) void refresh(); });
$("inspect-hardware")?.addEventListener("click", async () => { try { const { hardware: h } = await api("/support/summary"); const gb = (n) => n == null ? "未知" : `${(n / 1024 ** 3).toFixed(1)} GB`; $("hardware-summary").replaceChildren(el("p", `CPU 线程 ${h.cpu_threads ?? "未知"} · 内存 ${gb(h.memory_bytes)} · 数据盘剩余 ${gb(h.disk_free_bytes)}`)); } catch (e) { failure(e.message); } });
async function poll() { if (!document.hidden && !m.posting) await refresh(); setTimeout(poll, 2000); }
controls(); refresh().then(() => setTimeout(poll, 2000));
