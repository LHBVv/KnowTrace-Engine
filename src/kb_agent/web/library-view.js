"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const validId = id => typeof id === "string" && /^[0-9a-f]{32}$/.test(id);
  const fields = [["project_name", "项目名称"], ["report_type", "报告类型"], ["project_stage", "项目阶段"], ["document_date", "日期"], ["business_version", "业务版本"]];
  const v = { data: null, selected: new Set(), query: "", status: "all", removed: false, stamp: null, detail: null, detailEpoch: 0, detailDirty: false, detailLoading: false, modalIds: [], removal: null, bridge: null };
  const node = (tag, text, cls) => { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; };
  const button = (text, action, cls = "secondary-button") => { const n = node("button", text, cls); n.type = "button"; n.addEventListener("click", action); return n; };
  const busy = () => !v.data?.available || v.bridge?.busy() || v.data?.active || v.data?.busy || v.removal;
  const chosen = () => v.data?.documents.filter(d => v.selected.has(d.doc_id) && !d.deleted) || [];
  const format = doc => (doc.name.match(/\.([a-z0-9]+)$/i)?.[1] || "文件").toUpperCase();
  const when = value => Number.isFinite(value) && value > 0 ? new Intl.DateTimeFormat("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false }).format(new Date(value * 1000)) : "未记录";
  const usable = doc => !doc.deleted && doc.processing_state === "succeeded" && doc.in_current_scope !== 0;
  function closeDialog(id) { const d = $(id); if (d.open && typeof d.close === "function") d.close(); d.removeAttribute("open"); d.hidden = true; }
  function openDialog(id) { const d = $(id); d.hidden = false; if (typeof d.showModal === "function") d.showModal(); else d.setAttribute("open", ""); }
  function notice(text) { $("library-notice").textContent = text || ""; $("library-notice").hidden = !text; }
  function clearSelection() { v.selected.clear(); selectionControls(); }
  function selectionControls() {
    const selected = chosen();
    $("bulk-actions").hidden = !selected.length;
    const paged = !!v.data && (v.data.offset > 0 || v.data.total > v.data.limit);
    $("bulk-count").textContent = `已选择${paged ? "本页 " : " "}${selected.length} 份`;
    for (const n of document.querySelectorAll("[data-doc-id]")) { n.checked = v.selected.has(n.dataset.docId); n.disabled = !!busy(); n.closest("tr")?.classList.toggle("selected", n.checked); }
    for (const tr of document.querySelectorAll("#documents tr[data-document-id]")) { const open = tr.dataset.documentId === v.detail?.doc_id; tr.classList.toggle("active", open); if (open) tr.setAttribute("aria-current", "true"); else tr.removeAttribute("aria-current"); }
    const selectable = v.data?.documents.filter(d => !d.deleted) || [];
    $("select-documents").checked = !!selectable.length && selected.length === selectable.length;
    $("select-documents").indeterminate = selected.length > 0 && selected.length < selectable.length;
    $("select-documents").disabled = !!busy() || !selectable.length || v.removed;
    for (const id of ["bulk-edit", "bulk-remove"]) $(id).disabled = !!busy() || !selected.length;
    for (const n of document.querySelectorAll("[data-document-action]")) n.disabled = !!busy();
  }
  function technical(parent, code) {
    const details = node("details", undefined, "technical-details"); details.append(node("summary", "技术详情"), node("code", /^[A-Z][A-Z0-9_]{0,63}$/.test(code || "") ? code : "VIEW_INVALID")); parent.append(details);
  }
  async function retry(doc) {
    const job = v.data.jobs.find(j => j.job_id === doc.import_job_id);
    if (job?.can_retry) { notice("继续这个导入任务的未完成文件；已成功的文件会保留。"); await v.bridge.mutate(`/library/imports/${job.job_id}/retry`, {}); }
    else notice(`请修正“${doc.name}”，再通过命令行重新导入。`);
  }
  function row(doc) {
    const tr = node("tr", undefined, "document-row"); tr.dataset.documentId = doc.doc_id;
    const select = node("input"); select.type = "checkbox"; select.dataset.docId = doc.doc_id; select.checked = v.selected.has(doc.doc_id); select.setAttribute("aria-label", `选择 ${doc.name}`); select.disabled = !!doc.deleted;
    select.addEventListener("change", () => { if (select.checked) v.selected.add(doc.doc_id); else v.selected.delete(doc.doc_id); selectionControls(); });
    const checkCell = node("td"); if (!doc.deleted) checkCell.append(select); tr.append(checkCell);
    const nameCell = node("td"), nameRow = node("div", undefined, "document-name");
    nameRow.append(node("span", format(doc), "file-type"), button(doc.name, () => void openDetail(doc.doc_id), "document-name-button")); nameCell.append(nameRow);
    if (doc.error_code && !doc.deleted) {
      const failure = node("div", undefined, "document-failure"); failure.append(node("span", "没能读取这份文件 · "));
      if (v.data.jobs.some(j => j.job_id === doc.import_job_id && j.can_retry)) { const again = button("重试", () => void retry(doc), "inline-button"); again.dataset.documentAction = "retry"; failure.append(again, node("span", " · ")); }
      failure.append(button("查看原因", () => { void openDetail(doc.doc_id, true); }, "inline-button")); nameCell.append(failure);
    }
    tr.append(nameCell);
    const removing = v.data.active?.action === "delete" && v.data.active.doc_ids?.includes(doc.doc_id) || v.removal?.ids.includes(doc.doc_id);
    const [label, tone] = removing ? ["正在移除", "progress"] : doc.deleted ? ["已移除", "removed"] : usable(doc) ? ["可用", "ok"] : ["pending", "running"].includes(doc.processing_state) ? ["正在导入", "progress"] : ["需要处理", "attention"];
    const state = node("td"); state.append(node("span", label, `document-state state-${tone}`)); tr.append(state);
    const projectName = doc.metadata?.project_name, stage = doc.metadata?.project_stage;
    const project = node("td", undefined, "document-project");
    if (!projectName && !stage) project.append(node("span", "未填写", "unfilled"));
    else { project.append(node("span", projectName || "未填项目", projectName ? undefined : "unfilled")); if (stage) project.append(node("small", stage)); }
    tr.append(project);
    tr.append(node("td", when(doc.imported_at), "document-time"));
    const menuCell = node("td"), menu = node("details", undefined, "document-menu"); const summary = node("summary", "⋯"); summary.setAttribute("aria-label", `${doc.name} 的操作`); menu.append(summary);
    const options = node("div", undefined, "document-menu-items");
    options.append(button("查看详情", () => { menu.open = false; void openDetail(doc.doc_id); }));
    if (!doc.deleted) {
      options.append(button("编辑属性", () => { menu.open = false; void openDetail(doc.doc_id, false, true); }));
      const remove = button("从知识库移除", () => { menu.open = false; removalDialog([doc.doc_id]); }, "danger-button"); remove.dataset.documentAction = "remove"; options.append(remove);
    }
    menu.append(options); menuCell.append(menu); tr.append(menuCell);
    tr.addEventListener("click", e => { if (!e.target.closest("button,input,details,summary,a")) void openDetail(doc.doc_id); });
    return tr;
  }
  function fillMetadata() { for (const [field] of fields) $("doc-" + field).value = v.detail?.metadata?.[field] || ""; v.detailDirty = false; }
  function closeDetail(force = false) {
    if (v.detailDirty && !force) { v.bridge.error("DOCUMENT_DRAFT_UNSAVED"); return false; }
    v.detailLoading = false;
    v.detailEpoch++; v.detail = null; v.detailDirty = false;
    $("document-drawer").hidden = true; $("library-content").classList.remove("has-detail");
    $("drawer-error-details").replaceChildren();
    selectionControls();
    const url = new URL(location.href); url.searchParams.delete("doc"); history.replaceState(null, "", url.pathname + url.search);
    return true;
  }
  async function openDetail(id, showReason = false, edit = false) {
    if (!validId(id)) return;
    if (v.detailDirty && id !== v.detail?.doc_id) { v.bridge.error("DOCUMENT_DRAFT_UNSAVED"); return; }
    if (id !== v.detail?.doc_id) {
      closeDetail(true); fillMetadata();
    }
    const ticket = ++v.detailEpoch; v.detailLoading = true; controls();
    try {
      const data = await v.bridge.json(`/library/documents/${id}`);
      if (ticket !== v.detailEpoch) return;
      if (data.doc_id !== id || typeof data.name !== "string" || typeof data.deleted !== "boolean" || typeof data.archive !== "boolean" || !data.metadata || fields.some(([field]) => !data.deleted && (typeof data.metadata[field] !== "string" || data.metadata[field].length > 120))) throw v.bridge.invalid();
      if (data.deleted && !v.removed) { closeDetail(true); notice("这份资料已移除，列表已更新。"); void v.bridge.refresh(); return; }
      v.detail = data; v.detailLoading = false; $("document-drawer").hidden = false; $("library-content").classList.add("has-detail");
      $("document-drawer-name").textContent = data.name; const item = v.data?.documents.find(d => d.doc_id === id);
      $("drawer-info").textContent = `${data.deleted ? "已移除" : item && usable(item) ? "可用于问答" : "需要处理"} · ${item ? format(item) : "资料"} · 最近导入 ${when(item?.imported_at)}`;
      $("drawer-metadata").hidden = data.deleted; $("drawer-remove").hidden = data.deleted;
      if (data.deleted || !v.detailDirty) fillMetadata();
      $("drawer-error-details").replaceChildren();
      if (item?.error_code) { $("drawer-error-details").append(node("p", v.bridge.explain(item.error_code))); technical($("drawer-error-details"), item.error_code); }
      const url = new URL(location.href); url.searchParams.set("doc", id); history.replaceState(null, "", url.pathname + url.search);
      controls();
      if (showReason) $("drawer-error-details").focus(); else if (edit) $("doc-project_name").focus(); else $("document-drawer-name").focus();
    } catch (e) { if (ticket === v.detailEpoch) { v.detailLoading = false; if (!v.detailDirty || ["DOCUMENT_NOT_FOUND", "DOCUMENT_DELETED"].includes(e.code)) closeDetail(true); controls(); v.bridge.error(e.code); } }
  }
  function removalDialog(ids) {
    if (busy() || !ids.length || ids.some(id => !v.data.documents.some(d => d.doc_id === id && !d.deleted))) return;
    v.modalIds = [...ids]; $("remove-title").textContent = `从知识库移除 ${ids.length} 份资料？`;
    $("remove-names").replaceChildren(...v.data.documents.filter(d => ids.includes(d.doc_id)).map(d => node("li", d.name)));
    // An unfinished import leaves processed text without vectors; the removal rebuild must compute them all.
    $("remove-estimate").textContent = v.data.jobs.some(j => j.can_retry) ? "还有未完成的导入：移除时会为已处理、尚未建好检索数据的资料一并计算，资料多时可能需要很久，期间暂停问答。建议先继续完成导入再移除。" : "会更新一次检索数据，已算好的结果会复用，通常比导入快；实际取决于资料量与电脑，期间暂停问答。";
    openDialog("remove-dialog"); $("remove-confirm").focus();
  }
  function editDialog() {
    if (busy() || !chosen().length) return;
    v.modalIds = chosen().map(d => d.doc_id); $("batch-title").textContent = `编辑 ${v.modalIds.length} 份资料的属性`;
    for (const [field] of fields) { $("apply-" + field).checked = false; $("batch-" + field).value = ""; $("batch-" + field).disabled = true; }
    openDialog("metadata-dialog"); $("apply-project_name").focus();
  }
  function controls() {
    selectionControls();
    if (v.removal) {
      for (const n of document.querySelectorAll("[data-retry]")) n.disabled = true;
    }
    for (const id of ["doc-save", "drawer-remove"]) $(id).disabled = !!busy() || v.detailLoading || !v.detail || v.detail.deleted;
    for (const [field] of fields) $("doc-" + field).disabled = !!busy() || v.detailLoading || !v.detail || v.detail.deleted;
    for (const id of ["batch-save", "remove-confirm"]) $(id).disabled = !!busy();
    const reason = v.removal && !v.removal.job ? "正在核对移除结果；请勿重复提交，可在设置与维护查看操作记录。" : v.data?.active?.action === "delete" ? "正在移除资料，完成后可以继续任务。" : v.data?.active?.kind === "maintenance" ? "正在更新知识库，完成后可以继续任务。" : v.data?.active ? "导入尚未完成，请等待或停止当前任务。" : v.data?.busy ? "有问答或操作正在进行，结束后可以继续任务。" : "";
    $("import-disabled-reason").textContent = reason; $("import-disabled-reason").hidden = !reason;
  }
  async function checkRemoval(data) {
    if (!v.removal && data.active?.action === "delete" && data.active.doc_ids?.length) v.removal = { job: data.active.job_id, ids: [...data.active.doc_ids] };
    const removal = v.removal; if (!removal || v.bridge.busy()) return;
    if (removal.client && v.bridge.removalRejected?.()) {
      v.removal = null; v.stamp = null; notice(""); render(data); v.bridge.controlsChanged(); return;
    }
    try {
      const jobs = await v.bridge.json("/library/maintenance");
      if (v.removal !== removal) return;
      const job = jobs.jobs?.find(j => removal.job ? j.job_id === removal.job : j.client_action_id === removal.client);
      if (job && !removal.job) {
        if (!Array.isArray(job.doc_ids) || job.doc_ids.length !== removal.ids.length || !job.doc_ids.every(id => removal.ids.includes(id))) throw v.bridge.invalid();
        removal.job = job.job_id;
      }
      if (!job && !removal.job) { notice("移除请求的结果尚未确认，页面会只读核对。请勿重复移除；可到设置与维护查看操作记录。"); controls(); }
      if (!job || jobs.active?.job_id === removal.job || !["succeeded", "failed"].includes(job.state)) return;
      v.removal = null; clearSelection();
      if (removal.ids.includes(v.detail?.doc_id)) closeDetail(true);
      if (job.state === "succeeded" && job.result?.removed_count === removal.ids.length) notice(`已移除 ${job.result.removed_count} 份资料，检索数据已更新一次。`);
      else v.bridge.error(job.error_code || "MAINTENANCE_FAILED");
      v.stamp = null; render(data); v.bridge.controlsChanged();
    } catch (e) { if (v.removal === removal) v.bridge.error(e.code); }
  }
  function render(data) {
    v.data = data; if (!data.enabled) return;
    const visible = new Set(data.documents.filter(d => !d.deleted).map(d => d.doc_id));
    for (const id of v.selected) if (!visible.has(id)) v.selected.delete(id);
    $("document-count").textContent = `${v.removed ? "已移除记录" : "资料"}共 ${data.total} 份${data.counts ? `，${data.counts.usable} 份可用于问答` : ""}`;
    for (const n of document.querySelectorAll("[data-status-filter]")) { const active = n.dataset.statusFilter === v.status; n.setAttribute("aria-pressed", String(active)); n.textContent = `${({all:"全部",usable:"可用",attention:"需要处理"})[n.dataset.statusFilter]}${data.counts ? ` ${data.counts[n.dataset.statusFilter]}` : ""}`; }
    $("removed-records").textContent = v.removed ? "返回当前资料" : "已移除记录"; $("removed-note").hidden = !v.removed;
    const stamp = JSON.stringify([v.query, v.status, v.removed, data.documents, data.active?.doc_ids || [], v.removal?.ids || []]);
    if (stamp !== v.stamp) { v.stamp = stamp; $("documents").replaceChildren(...data.documents.map(row)); if (!data.documents.length) { const tr = node("tr"), td = node("td", v.query || v.status !== "all" ? "没有找到匹配资料。调整搜索或筛选后再试。" : v.removed ? "没有已移除记录。" : "还没有资料，请通过命令行导入。", "empty-state"); td.colSpan = 6; tr.append(td); $("documents").append(tr); } }
    if (v.detail) {
      const item = data.documents.find(d => d.doc_id === v.detail.doc_id);
      if (!item && !v.removal?.ids.includes(v.detail.doc_id)) { if (!v.detailDirty) closeDetail(); }
      else if (item?.deleted && !v.removed && !data.active) { closeDetail(true); notice("这份资料已移除，列表已更新。"); }
    }
    controls();
  }
  function install(bridge) {
    v.bridge = bridge;
    $("select-documents").addEventListener("change", e => { v.selected = e.target.checked ? new Set(v.data.documents.filter(d => !d.deleted).map(d => d.doc_id)) : new Set(); selectionControls(); });
    $("bulk-cancel").addEventListener("click", clearSelection); $("bulk-edit").addEventListener("click", editDialog); $("bulk-remove").addEventListener("click", () => removalDialog(chosen().map(d => d.doc_id)));
    let searchTimer;
    $("document-search").addEventListener("input", e => { clearTimeout(searchTimer); if (!closeDetail()) { e.target.value = v.query; return; } v.query = e.target.value; clearSelection(); searchTimer = setTimeout(bridge.filtersChanged, 250); });
    for (const n of document.querySelectorAll("[data-status-filter]")) n.addEventListener("click", () => { if (!closeDetail()) return; v.status = n.dataset.statusFilter; clearSelection(); bridge.filtersChanged(); });
    $("removed-records").addEventListener("click", () => { if (!closeDetail()) return; v.removed = !v.removed; v.status = "all"; clearSelection(); bridge.filtersChanged(); });
    $("drawer-close").addEventListener("click", () => { closeDetail(); bridge.controlsChanged(); });
    $("drawer-metadata").addEventListener("input", () => { v.detailDirty = true; });
    $("doc-cancel").addEventListener("click", fillMetadata);
    $("drawer-metadata").addEventListener("submit", async e => { e.preventDefault(); if (busy() || v.detailLoading || !v.detail || v.detail.deleted) return; const id = v.detail.doc_id, values = Object.fromEntries(fields.map(([field]) => [field, $("doc-" + field).value])); const reply = await bridge.mutate(`/library/documents/${id}/metadata`, values); if (reply && v.detail?.doc_id === id) { v.detailDirty = false; notice("资料属性已保存。"); await openDetail(id); } });
    $("drawer-remove").addEventListener("click", () => v.detail && removalDialog([v.detail.doc_id]));
    $("remove-cancel").addEventListener("click", () => closeDialog("remove-dialog"));
    $("remove-confirm").addEventListener("click", async () => { if (busy() || !v.modalIds.length) return; const ids = [...v.modalIds]; if (ids.some(id => !v.data.documents.some(d => d.doc_id === id && !d.deleted))) { closeDialog("remove-dialog"); bridge.error("DOCUMENT_DELETED"); return; } closeDialog("remove-dialog"); if (ids.includes(v.detail?.doc_id)) closeDetail(true); const removal = {job:null,ids,client:crypto.randomUUID().replaceAll("-", "")}; v.removal = removal; v.stamp = null; render(v.data); const reply = await bridge.mutate("/library/maintenance", {action:"delete",doc_ids:ids,client_action_id:removal.client,confirmed:true}); if (v.removal === removal) { if (reply && validId(reply.job_id)) removal.job = reply.job_id; await checkRemoval(v.data); } });
    $("batch-cancel").addEventListener("click", () => closeDialog("metadata-dialog"));
    for (const [field] of fields) $("apply-" + field).addEventListener("change", e => { $("batch-" + field).disabled = !e.target.checked; });
    $("batch-form").addEventListener("submit", async e => { e.preventDefault(); if (busy()) return; const patch = Object.fromEntries(fields.filter(([field]) => $("apply-" + field).checked).map(([field]) => [field,$("batch-" + field).value])); if (!Object.keys(patch).length) { bridge.error("DOCUMENT_METADATA_INVALID"); return; } const ids = [...v.modalIds]; closeDialog("metadata-dialog"); const reply = await bridge.mutate("/library/documents/metadata", {doc_ids:ids,patch}); if (reply && reply.updated !== ids.length) { bridge.error("VIEW_INVALID"); return; } if (reply) { notice(`已更新 ${ids.length} 份资料的属性。`); if (v.detail && ids.includes(v.detail.doc_id) && !v.detailDirty) await openDetail(v.detail.doc_id); } });
    for (const id of ["remove-dialog", "metadata-dialog"]) $(id).addEventListener("cancel", () => { $(id).hidden = true; });
    document.addEventListener("keydown", e => { if (e.key === "Escape" && !$("remove-dialog").open && !$("metadata-dialog").open && v.detail) { closeDetail(); bridge.controlsChanged(); } });
  }
  window.KnowTraceLibraryView = {
    install, render, controls, checkRemoval, clearSelection, canLeave:() => closeDetail(),
    hasPendingRemoval: () => !!v.removal,
    importFinished: job => notice(job.state === "succeeded" ? `已导入 ${job.counts.succeeded} 份资料，可以用于问答。` : job.state === "completed_with_errors" ? `导入已结束，${job.counts.succeeded} 份成功；未完成的资料可在列表中重试。` : "导入已停止或未完成；已保存的内容保留，可查看导入记录。"),
    openInitial: () => { const id = new URLSearchParams(location.search).get("doc"); if (validId(id)) void openDetail(id); },
    stateUrl: offset => "/library/state?" + new URLSearchParams({offset:String(offset), ...(v.query ? {query:v.query}:{}), ...(v.status !== "all" ? {status:v.status}:{}), ...(v.removed ? {removed:"true"}:{})}),
  };
})();
