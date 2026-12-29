(function () {
  "use strict";

  // 1. Theme toggle (persisted in localStorage)
  var themeBtn = document.getElementById("theme-toggle");
  var themeLabel = document.getElementById("theme-label");
  function syncThemeUI() {
    var cur = document.documentElement.getAttribute("data-theme") || "light";
    if (themeLabel) themeLabel.textContent = cur === "dark" ? "Light" : "Dark";
  }
  syncThemeUI();
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var cur = document.documentElement.getAttribute("data-theme") || "light";
      var next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem("wp-theme", next); } catch (e) {}
      syncThemeUI();
    });
  }

  // 2. Top-level tab switching + URL hash support
  var tabBtns = document.querySelectorAll(".tab-btn[data-tab]");
  var tabPanels = document.querySelectorAll(".tab-panel");
  function activateTab(name) {
    tabBtns.forEach(function (b) {
      var on = b.getAttribute("data-tab") === name;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    tabPanels.forEach(function (p) {
      p.classList.toggle("active", p.id === "tab-" + name);
    });
  }
  tabBtns.forEach(function (b) {
    b.addEventListener("click", function () {
      var name = b.getAttribute("data-tab");
      activateTab(name);
      if (history.replaceState) {
        history.replaceState(null, "", "#" + name);
      }
    });
  });
  var serverTab = document.body ? document.body.getAttribute("data-active-tab") : "home";
  var hasPost = document.body ? document.body.getAttribute("data-has-post") === "1" : false;
  if (hasPost && serverTab && document.getElementById("tab-" + serverTab)) {
    activateTab(serverTab);
  } else if (window.location.hash && document.getElementById("tab-" + window.location.hash.slice(1))) {
    activateTab(window.location.hash.slice(1));
  } else if (serverTab && document.getElementById("tab-" + serverTab)) {
    activateTab(serverTab);
  }

  document.querySelectorAll("[data-jump-tab]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var target = btn.getAttribute("data-jump-tab");
      if (target && document.getElementById("tab-" + target)) {
        activateTab(target);
        if (history.replaceState) {
          history.replaceState(null, "", "#" + target);
        }
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    });
  });

  // 3. Drag-and-drop file upload + selected file display + sample loader + submit spinner
  var dropzone = document.getElementById("dropzone");
  var fileInput = document.getElementById("file-input");
  var fileSelected = document.getElementById("file-selected");
  var fileSelectedName = document.getElementById("file-selected-name");
  var fileSelectedSize = document.getElementById("file-selected-size");
  var defsInput = document.getElementById("defs-input");
  var analyseForm = document.getElementById("analyse-form");
  var analyseBtn = document.getElementById("analyse-submit");
  var analyseBtnText = document.getElementById("analyse-btn-text");

  function showSelectedFile(file) {
    if (!file || !fileSelected) return;
    fileSelectedName.textContent = file.name;
    fileSelectedSize.textContent = "(" + (file.size < 1024 ? file.size + " B" : (file.size / 1024).toFixed(1) + " KB") + ")";
    fileSelected.hidden = false;
  }

  if (fileInput) {
    fileInput.addEventListener("change", function () {
      if (fileInput.files && fileInput.files[0]) {
        showSelectedFile(fileInput.files[0]);
      }
    });
  }

  if (dropzone && fileInput) {
    ["dragenter", "dragover"].forEach(function (ev) {
      dropzone.addEventListener(ev, function (e) {
        e.preventDefault();
        dropzone.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach(function (ev) {
      dropzone.addEventListener(ev, function (e) {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
      });
    });
    dropzone.addEventListener("drop", function (e) {
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        showSelectedFile(e.dataTransfer.files[0]);
      }
    });
  }

  document.querySelectorAll(".sample-btn[data-sample]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var name = btn.getAttribute("data-sample");
      var defs = btn.getAttribute("data-defs") || "";
      if (defsInput) defsInput.value = defs;
      fetch("/sample/" + encodeURIComponent(name))
        .then(function (resp) {
          if (!resp.ok) throw new Error("Failed to load sample");
          return resp.text();
        })
        .then(function (text) {
          var dt = new DataTransfer();
          var f = new File([text], name, { type: "text/plain" });
          dt.items.add(f);
          fileInput.files = dt.files;
          showSelectedFile(f);
        })
        .catch(function () {});
    });
  });

  if (analyseForm && analyseBtn) {
    analyseForm.addEventListener("submit", function () {
      analyseBtn.classList.add("is-loading");
      analyseBtn.disabled = true;
      if (analyseBtnText) analyseBtnText.textContent = "Analysing...";
    });
  }

  // 4. Code/IR artifact tabs + Copy button
  var codeTabBtns = document.querySelectorAll(".code-tab-btn[data-code-tab]");
  var codePanes = document.querySelectorAll(".code-pane");
  var copyBtn = document.getElementById("copy-code-btn");

  codeTabBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      var id = btn.getAttribute("data-code-tab");
      codeTabBtns.forEach(function (b) { b.classList.toggle("active", b === btn); });
      codePanes.forEach(function (p) { p.classList.toggle("active", p.id === id); });
    });
  });

  if (copyBtn) {
    copyBtn.addEventListener("click", function () {
      var active = document.querySelector(".code-pane.active");
      if (!active) return;
      var text = active.getAttribute("data-raw-code") || "";
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () {
          copyBtn.textContent = "Copied!";
          setTimeout(function () { copyBtn.textContent = "Copy"; }, 1500);
        });
      }
    });
  }

  // 5. Experiments table filter & sort
  var expTable = document.getElementById("exp-table");
  var expSearch = document.getElementById("exp-search");
  var expTarget = document.getElementById("exp-target");
  var expRel = document.getElementById("exp-rel");
  var expReset = document.getElementById("exp-reset");
  var expCount = document.getElementById("exp-count");

  function filterExperiments() {
    if (!expTable) return;
    var q = (expSearch ? expSearch.value : "").trim().toLowerCase();
    var t = expTarget ? expTarget.value : "ALL";
    var r = expRel ? expRel.value : "ALL";
    var rows = expTable.querySelectorAll("tbody tr");
    var shown = 0;
    rows.forEach(function (tr) {
      var text = tr.textContent.toLowerCase();
      var rt = tr.getAttribute("data-target") || "";
      var rr = tr.getAttribute("data-rel") || "";
      var ok = (!q || text.indexOf(q) !== -1) &&
               (t === "ALL" || rt === t) &&
               (r === "ALL" || rr.indexOf(r) === 0);
      tr.style.display = ok ? "" : "none";
      if (ok) shown++;
    });
    if (expCount) expCount.textContent = shown + " row" + (shown === 1 ? "" : "s");
  }

  if (expSearch) expSearch.addEventListener("input", filterExperiments);
  if (expTarget) expTarget.addEventListener("change", filterExperiments);
  if (expRel) expRel.addEventListener("change", filterExperiments);
  if (expReset) {
    expReset.addEventListener("click", function () {
      if (expSearch) expSearch.value = "";
      if (expTarget) expTarget.value = "ALL";
      if (expRel) expRel.value = "ALL";
      filterExperiments();
    });
  }

  if (expTable) {
    var sortState = { idx: -1, asc: true };
    expTable.querySelectorAll("th.sortable").forEach(function (th, idx) {
      th.addEventListener("click", function () {
        var tbody = expTable.querySelector("tbody");
        var rows = Array.prototype.slice.call(tbody.querySelectorAll("tr"));
        var type = th.getAttribute("data-type") || "str";
        var asc = sortState.idx === idx ? !sortState.asc : true;
        sortState = { idx: idx, asc: asc };
        rows.sort(function (a, b) {
          var va = a.children[idx].getAttribute("data-val") || "";
          var vb = b.children[idx].getAttribute("data-val") || "";
          if (type === "num") {
            return asc ? (parseFloat(va) - parseFloat(vb)) : (parseFloat(vb) - parseFloat(va));
          }
          return asc ? va.localeCompare(vb) : vb.localeCompare(va);
        });
        rows.forEach(function (tr) { tbody.appendChild(tr); });
      });
    });
  }

  // 6. Benchmark (T4) e2e vs kernel toggle
  var benchBtns = document.querySelectorAll("[data-bench-mode]");
  benchBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      var mode = btn.getAttribute("data-bench-mode");
      benchBtns.forEach(function (b) { b.classList.toggle("active", b === btn); });
      document.querySelectorAll(".bench-grid-panel").forEach(function (panel) {
        panel.hidden = panel.id !== "bench-grid-" + mode;
      });
    });
  });

  // 7. Scheduling view toggle (Side-by-Side / Full / Filtered)
  var schedBtns = document.querySelectorAll("[data-sched-view]");
  var schedGrid = document.getElementById("sched-grid");
  var schedFull = document.getElementById("sched-card-full");
  var schedFiltered = document.getElementById("sched-card-filtered");

  schedBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      var view = btn.getAttribute("data-sched-view");
      schedBtns.forEach(function (b) { b.classList.toggle("active", b === btn); });
      if (schedFull) schedFull.hidden = view === "filtered";
      if (schedFiltered) schedFiltered.hidden = view === "full";
      if (schedGrid) {
        schedGrid.classList.toggle("grid-2", view === "both");
      }
    });
  });
})();
