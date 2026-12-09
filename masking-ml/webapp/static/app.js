const adminToken = document.querySelector('meta[name="masklab-token"]').content;

const state = {
  catalog: null,
  recommendations: null,
  strategyOverrides: {},
  applied: false,
  appliedVersion: null,
  published: null,
};

const STRATEGY_LABELS = {
  mask: "Маска",
  hash: "Хеширование",
  replace: "Замена",
  nullify: "Удаление (NULL)",
  generate: "Синтетические данные",
  encrypt: "Шифрование",
};

const STRATEGY_DESCRIPTIONS = {
  mask: "Скрывает часть исходного значения",
  hash: "Необратимый HMAC-хеш для сопоставления",
  replace: "Заменяет значение безопасной константой",
  nullify: "Полностью удаляет значение",
  generate: "Создаёт синтетическое значение того же формата",
  encrypt: "Шифрует значение с возможностью восстановления",
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function api(path, options = {}) {
  const method = options.method || "GET";
  const headers = { ...(options.headers || {}) };
  if (method !== "GET") {
    headers["Content-Type"] = "application/json";
    headers["X-MaskLab-Token"] = adminToken;
  }
  const response = await fetch(path, { ...options, method, headers });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || `Ошибка HTTP ${response.status}`);
  }
  return payload;
}

let toastTimer;
function toast(message, type = "info") {
  const element = $("#toast");
  element.textContent = message;
  element.className = `toast show ${type === "error" ? "error" : ""}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => element.classList.remove("show"), 4200);
}

function switchView(viewName) {
  $$(".view-tab").forEach((button) => {
    const active = button.dataset.view === viewName;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
    if (active && button.dataset.title) {
      $("#pageTitle").textContent = button.dataset.title;
    }
  });
  $$("[data-view-panel]").forEach((panel) => {
    panel.classList.toggle("active", panel.dataset.viewPanel === viewName);
  });
}

function setLoading(button, loading) {
  button.classList.toggle("loading", loading);
  button.disabled = loading;
}

function setWorkflow(stage) {
  const items = $$("#processList li");
  items.forEach((item, index) => {
    item.classList.toggle("done", index < stage - 1);
    item.classList.toggle("active", index === stage - 1);
    item.querySelector(".process-state").textContent = index < stage - 1 ? "✓" : index === stage - 1 ? "•" : "○";
  });
  $("#stepNumber").textContent = Math.min(stage, 4);
}

function currentMode() {
  return document.querySelector('input[name="mode"]:checked').value;
}

function selectedColumns() {
  return $$('#columnList input[type="checkbox"]:checked').map((input) => input.value);
}

function updateTargetPreview() {
  const schema = currentMode() === "dynamic" ? "masked" : "masked_copy";
  const target = $("#targetName").value.trim() || "new_object";
  $("#publishObjectPreview").textContent = `${schema}.${target}`;
}

async function loadStatus() {
  const statusElement = $(".system-status");
  try {
    const data = await api("/api/status");
    $("#headerStatus").textContent = `PostgreSQL ${data.postgresql}`;
    statusElement.classList.add("online");
    statusElement.classList.remove("offline");
    $("#kpiTables").textContent = data.tables ?? "—";
    $("#kpiSensitive").textContent = data.sensitive_columns ?? "—";
    $("#kpiRules").textContent = data.active_rules ?? "—";
    $("#kpiOperations").textContent = data.operations ?? "—";
  } catch (error) {
    $("#headerStatus").textContent = "Стенд недоступен";
    statusElement.classList.add("offline");
    statusElement.classList.remove("online");
    throw error;
  }
}

async function loadTables() {
  const payload = await api("/api/tables");
  const select = $("#tableSelect");
  if (!payload.tables.length) {
    select.innerHTML = '<option value="">Нет доступных таблиц</option>';
    $("#columnList").innerHTML = '<div class="empty-state">Добавьте таблицу в схему app</div>';
    return;
  }
  select.innerHTML = payload.tables.map((table) => `
    <option value="${escapeHtml(table.name)}">${escapeHtml(table.name)}</option>
  `).join("");
  const preferred = payload.tables.find((table) => table.name === "app.customers");
  if (preferred) select.value = preferred.name;
  await loadCatalog();
}

async function loadCatalog() {
  const table = $("#tableSelect").value;
  if (!table) return;
  const container = $("#columnList");
  container.className = "column-list skeleton-list";
  container.innerHTML = '<div class="skeleton-line"></div><div class="skeleton-line"></div><div class="skeleton-line"></div>';
  state.catalog = await api(`/api/catalog?table=${encodeURIComponent(table)}`);
  renderColumns(state.catalog.columns);
  state.recommendations = null;
  state.strategyOverrides = {};
  state.applied = false;
  state.appliedVersion = null;
  state.published = null;
  $("#recommendationPanel").classList.add("hidden");
  $("#recommendationEmpty").classList.remove("hidden");
  $("#publishButton").disabled = true;
  $("#approvalStatus").textContent = "Правила не утверждены";
  $("#approvalStatus").className = "status-chip neutral";
  setWorkflow(1);
  await loadRules();
}

function renderColumns(columns) {
  const container = $("#columnList");
  container.className = "column-list";
  container.innerHTML = columns.map((column) => {
    const checked = column.classified && column.sensitive;
    const tags = [
      column.key !== "none" ? `<span class="mini-tag key">${escapeHtml(column.key)}</span>` : "",
      column.unique ? '<span class="mini-tag">unique</span>' : "",
      !column.nullable ? '<span class="mini-tag">not null</span>' : "",
    ].join("");
    return `
      <label class="column-item ${checked ? "checked" : ""}">
        <input type="checkbox" value="${escapeHtml(column.name)}" ${checked ? "checked" : ""}>
        <span class="custom-check">${checked ? "✓" : ""}</span>
        <span class="column-main">
          <strong>${escapeHtml(column.name)}</strong>
          <small>${escapeHtml(column.sql_type)}${column.category ? ` · ${escapeHtml(column.category)}` : ""}</small>
        </span>
        <span class="column-tags">${tags}</span>
      </label>
    `;
  }).join("");

  $$('#columnList input[type="checkbox"]').forEach((input) => {
    input.addEventListener("change", () => {
      const item = input.closest(".column-item");
      item.classList.toggle("checked", input.checked);
      item.querySelector(".custom-check").textContent = input.checked ? "✓" : "";
    });
  });
}

async function requestRecommendations() {
  const columns = selectedColumns();
  if (!columns.length) {
    toast("Отметьте хотя бы один чувствительный столбец", "error");
    return;
  }
  const button = $("#recommendButton");
  setLoading(button, true);
  try {
    state.recommendations = await api("/api/recommendations", {
      method: "POST",
      body: JSON.stringify({
        table: $("#tableSelect").value,
        mode: currentMode(),
        recipient_role: $("#roleSelect").value,
        sensitive_columns: columns,
      }),
    });
    state.strategyOverrides = {};
    state.applied = false;
    state.appliedVersion = null;
    renderRecommendations(state.recommendations.recommendations);
    $("#recommendationEmpty").classList.add("hidden");
    $("#recommendationPanel").classList.remove("hidden");
    setWorkflow(2);
    switchView("recommendations");
    toast(`Готово: ${columns.length} рекомендаций рассчитано`);
  } catch (error) {
    toast(error.message, "error");
  } finally {
    setLoading(button, false);
  }
}

function renderRecommendations(recommendations) {
  $("#recommendationList").innerHTML = recommendations.map((item, index) => {
    const rule = item.masking_rule || {};
    const confidence = Math.round((item.confidence || 0) * 100);
    const strategies = [item.strategy, ...(item.compatible_alternatives || [])]
      .filter((strategy, strategyIndex, values) => strategy && values.indexOf(strategy) === strategyIndex);
    const options = strategies.map((strategy) => `
      <option value="${escapeHtml(strategy)}" ${strategy === item.strategy ? "selected" : ""}>
        ${escapeHtml(STRATEGY_LABELS[strategy] || strategy)}
      </option>
    `).join("");
    return `
      <div class="recommendation-row" data-recommendation-index="${index}">
        <div class="recommendation-column">
          <strong>${escapeHtml(rule.source_column || "Требуется проверка")}</strong>
          <small>${escapeHtml(rule.expected_type || item.reason)}</small>
        </div>
        <label class="strategy-control">
          <span>Тип маскирования</span>
          <select class="strategy-select" data-index="${index}" ${options ? "" : "disabled"}>
            ${options || '<option value="">Нужна ручная проверка</option>'}
          </select>
          <small class="strategy-description">${escapeHtml(STRATEGY_DESCRIPTIONS[item.strategy] || item.reason)}</small>
        </label>
        <div class="confidence-cell">
          <div class="confidence-track"><i style="width:${confidence}%"></i></div>
          <strong class="confidence-value">${confidence}%</strong>
        </div>
        <div class="top-two">
          ${(item.top_2_strategies || []).map((strategy, rank) => `<span>${rank + 1}. ${escapeHtml(STRATEGY_LABELS[strategy] || strategy)}</span>`).join("")}
          ${item.low_confidence_warning ? '<span class="warning">Нужна ручная проверка</span>' : ""}
        </div>
      </div>
    `;
  }).join("");

  $$(".strategy-select").forEach((select) => {
    select.addEventListener("change", () => {
      const index = Number(select.dataset.index);
      const item = recommendations[index];
      const column = item.masking_rule?.source_column || item.column_metadata?.column;
      const row = select.closest(".recommendation-row");
      const changed = select.value !== item.strategy;
      if (changed) state.strategyOverrides[column] = select.value;
      else delete state.strategyOverrides[column];
      row.classList.toggle("modified", changed);
      row.querySelector(".strategy-description").textContent = STRATEGY_DESCRIPTIONS[select.value] || "Ручной выбор администратора";
      const probability = item.calibrated_probabilities?.[select.value] || 0;
      const confidence = Math.round(probability * 100);
      row.querySelector(".confidence-track i").style.width = `${confidence}%`;
      row.querySelector(".confidence-value").textContent = `${confidence}%`;
    });
  });
}

async function applyRules() {
  if (!state.recommendations) return;
  const button = $("#applyButton");
  setLoading(button, true);
  try {
    const result = await api("/api/rules/apply", {
      method: "POST",
      body: JSON.stringify({
        payload: state.recommendations,
        strategy_overrides: state.strategyOverrides,
      }),
    });
    state.applied = true;
    state.appliedVersion = result.rule_version;
    $("#publishButton").disabled = false;
    $("#approvalStatus").textContent = `Утверждено: v${result.rule_version}`;
    $("#approvalStatus").className = "status-chip success";
    setWorkflow(3);
    toast(`Утверждено правил: ${result.applied_rules}`);
    await Promise.all([loadStatus(), loadRules()]);
    switchView("publication");
  } catch (error) {
    toast(error.message, "error");
  } finally {
    setLoading(button, false);
  }
}

async function publishObject() {
  if (!state.applied) return;
  const button = $("#publishButton");
  setLoading(button, true);
  try {
    state.published = await api("/api/publish", {
      method: "POST",
      body: JSON.stringify({
        source_table: $("#tableSelect").value,
        mode: currentMode(),
        target: $("#targetName").value.trim(),
        rule_version: state.appliedVersion,
      }),
    });
    $("#publishedObject").textContent = `${state.published.object} · операция ${state.published.operation_id.slice(0, 8)}`;
    $("#publishResult").classList.remove("hidden");
    setWorkflow(4);
    toast(`Опубликовано: ${state.published.object}`);
    await Promise.all([loadStatus(), loadAudit()]);
  } catch (error) {
    toast(error.message, "error");
  } finally {
    setLoading(button, false);
  }
}

async function previewPublished() {
  if (!state.published) return;
  const [schema, objectName] = state.published.object.split(".", 2);
  try {
    const payload = await api(
      `/api/preview?schema=${encodeURIComponent(schema)}&object_name=${encodeURIComponent(objectName)}&tenant_id=${encodeURIComponent($("#tenantId").value)}`
    );
    renderPreview(payload);
    $("#previewPanel").classList.remove("hidden");
    $("#previewPanel").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    toast(error.message, "error");
  }
}

function previewCellHtml(value) {
  if (value === null) {
    return '<td class="null-cell">NULL</td>';
  }
  const text = String(value);
  if (/\*{2,}/.test(text) || text === "REDACTED" || text.startsWith("encrypted:")) {
    return `<td><span class="redacted">${escapeHtml(text)}</span></td>`;
  }
  return `<td>${escapeHtml(text)}</td>`;
}

function renderPreview(payload) {
  $("#previewTitle").textContent = payload.object;
  const table = $("#previewTable");
  const header = `<thead><tr>${payload.columns.map((column) => `<th>${escapeHtml(column)}</th>`).join("")}</tr></thead>`;
  const body = payload.rows.length
    ? `<tbody>${payload.rows.map((row) => `<tr>${row.map(previewCellHtml).join("")}</tr>`).join("")}</tbody>`
    : '<tbody><tr><td>Нет строк для выбранного tenant</td></tr></tbody>';
  table.innerHTML = header + body;
}

async function loadAudit() {
  try {
    const payload = await api("/api/audit?limit=8");
    const container = $("#auditList");
    if (!payload.operations.length) {
      container.innerHTML = '<div class="empty-state">Операций пока нет</div>';
      return;
    }
    container.innerHTML = payload.operations.map((operation) => `
      <div class="audit-item">
        <span class="audit-symbol">✓</span>
        <span class="audit-main">
          <strong>${escapeHtml(operation.target)}</strong>
          <small>${escapeHtml(operation.source)} · версия ${operation.version} · ${escapeHtml(operation.mode)}</small>
        </span>
        <span class="audit-meta">
          <strong>${escapeHtml(operation.status)}</strong>
          <small>${operation.duration_ms.toFixed(1)} ms</small>
        </span>
      </div>
    `).join("");
  } catch (error) {
    $("#auditList").innerHTML = `<div class="empty-state">${escapeHtml(error.message)}</div>`;
  }
}

async function loadRules() {
  try {
    const params = new URLSearchParams({ limit: "50" });
    const table = $("#tableSelect")?.value;
    if (table) params.set("table", table);
    const mode = currentMode();
    if (mode) params.set("mode", mode);
    if (state.appliedVersion) params.set("rule_version", String(state.appliedVersion));
    const payload = await api(`/api/rules?${params.toString()}`);
    const container = $("#rulesList");
    if (!payload.rules.length) {
      container.innerHTML = '<div class="empty-state">Для текущей таблицы и режима активных правил пока нет</div>';
      return;
    }
    container.innerHTML = payload.rules.map((rule) => `
      <div class="rule-item">
        <span class="rule-main">
          <strong>${escapeHtml(rule.column)}</strong>
          <small>${escapeHtml(rule.table)} · версия ${rule.version}</small>
        </span>
        <span class="strategy-badge">${escapeHtml(STRATEGY_LABELS[rule.strategy] || rule.strategy)}</span>
        <span class="mode-badge">${escapeHtml(rule.mode)}</span>
      </div>
    `).join("");
  } catch (error) {
    $("#rulesList").innerHTML = `<div class="empty-state">${escapeHtml(error.message)}</div>`;
  }
}

async function refreshAll() {
  const button = $("#refreshButton");
  button.disabled = true;
  try {
    await Promise.all([loadStatus(), loadAudit(), loadRules()]);
    toast("Данные панели обновлены");
  } catch (error) {
    toast(error.message, "error");
  } finally {
    button.disabled = false;
  }
}

function setupEvents() {
  $$(".view-tab").forEach((button) => {
    button.addEventListener("click", () => switchView(button.dataset.view));
  });
  $$("[data-goto]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.preventDefault();
      switchView(button.dataset.goto);
    });
  });
  $("#refreshButton").addEventListener("click", refreshAll);
  $("#auditRefreshButton").addEventListener("click", loadAudit);
  $("#tableSelect").addEventListener("change", loadCatalog);
  $("#selectKnownButton").addEventListener("click", () => {
    if (!state.catalog) return;
    const known = new Set(state.catalog.columns.filter((column) => column.sensitive).map((column) => column.name));
    $$('#columnList input[type="checkbox"]').forEach((input) => {
      input.checked = known.has(input.value);
      input.dispatchEvent(new Event("change"));
    });
  });
  $("#recommendButton").addEventListener("click", requestRecommendations);
  $("#applyButton").addEventListener("click", applyRules);
  $("#publishButton").addEventListener("click", publishObject);
  $("#previewButton").addEventListener("click", previewPublished);
  $("#tenantId").addEventListener("change", () => {
    if (state.published) previewPublished();
  });
  $("#targetName").addEventListener("input", updateTargetPreview);
  $$('input[name="mode"]').forEach((input) => input.addEventListener("change", () => {
    state.applied = false;
    state.appliedVersion = null;
    state.strategyOverrides = {};
    $("#publishButton").disabled = true;
    $("#approvalStatus").textContent = "Правила не утверждены";
    $("#approvalStatus").className = "status-chip neutral";
    $("#targetName").value = currentMode() === "dynamic" ? "customers_web_view" : "customers_web_copy";
    updateTargetPreview();
    loadRules();
  }));
}

async function init() {
  setupEvents();
  switchView("setup");
  updateTargetPreview();
  try {
    await Promise.all([loadStatus(), loadTables(), loadAudit(), loadRules()]);
  } catch (error) {
    toast(error.message, "error");
  }
}

init();
