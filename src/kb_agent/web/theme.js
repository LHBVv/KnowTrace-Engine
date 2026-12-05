"use strict";
(() => {
  const root = document.documentElement;
  let preference;
  try { preference = localStorage.getItem("knowtrace-theme"); } catch (_) { /* A blocked store does not prevent using the page. */ }
  if (preference === "dark" || preference === "light") root.dataset.theme = preference;
  const dark = () => root.dataset.theme === "dark" || (!root.dataset.theme && window.matchMedia?.("(prefers-color-scheme: dark)").matches);
  const update = () => {
    for (const button of document.querySelectorAll("[data-theme-toggle]")) {
      const label = dark() ? "切换到浅色" : "切换到深色";
      button.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + (dark() ? '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5 19 19M5 19l1.5-1.5M17.5 6.5 19 5"/>' : '<path d="M20.5 14A9 9 0 0 1 10 3.5 9 9 0 1 0 20.5 14z"/>') + '</svg>';
      button.title = label; button.setAttribute("aria-label", label);
    }
  };
  document.addEventListener("DOMContentLoaded", () => {
    for (const button of document.querySelectorAll("[data-theme-toggle]")) button.addEventListener("click", () => {
      root.dataset.theme = dark() ? "light" : "dark";
      try { localStorage.setItem("knowtrace-theme", root.dataset.theme); } catch (_) { /* Appearance only; never persist question bodies. */ }
      update();
    });
    update();
    for (const button of document.querySelectorAll("[data-nav-toggle]")) button.addEventListener("click", () => {
      const open = button.getAttribute("aria-expanded") !== "true";
      button.setAttribute("aria-expanded", String(open));
      document.querySelector(".sidebar-content").classList.toggle("mobile-open", open);
    });
    window.matchMedia?.("(prefers-color-scheme: dark)").addEventListener("change", update);
  });
})();
