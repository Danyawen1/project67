const state = { method: "rules", examples: [] };

const hints = {
  rules: "Правила рубрики работают без ключа и объясняют маркер факта.",
  baseline: "TF-IDF + линейный SVM обучен на открытой учебной выборке. Интенсивность считается словарём эмоций.",
  gigachat: "GigaChat-4-37B-A4B вызывается с сервера. Без GIGACHAT_API_KEY будет ошибка, а не сохранённый ответ.",
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = data.detail;
    const message = typeof detail === "string" ? detail : "Запрос не выполнен";
    const error = new Error(message);
    error.payload = data;
    throw error;
  }
  return data;
}

function setStatus(id, message, isError) {
  const node = document.getElementById(id);
  node.textContent = message || "";
  node.classList.toggle("error", Boolean(isError));
}

function card(label, value) {
  const box = el("div", "metric");
  box.append(el("span", "", label), el("strong", "", value ?? "—"));
  return box;
}

function intensityBar(value) {
  const wrap = el("div", "metric");
  wrap.append(el("span", "", "Интенсивность"));
  wrap.append(el("strong", "", value === null || value === undefined ? "—" : String(value)));
  const bar = el("div", "bar");
  const fill = document.createElement("i");
  fill.style.width = `${Math.round((Number(value) || 0) * 100)}%`;
  bar.append(fill);
  wrap.append(bar);
  return wrap;
}

function renderAnalysis(target, result, title) {
  target.replaceChildren();
  const panel = el("article", "panel");
  if (title) panel.append(el("h3", "", title));
  if (result.status === "rejected") {
    panel.append(el("p", "status error", `Текст отклонён: ${result.reasons.join(", ")}`));
    panel.append(el("p", "", result.text));
    target.append(panel);
    return;
  }
  if (result.status === "error") {
    panel.append(el("p", "status error", (result.reasons || []).join(", ") || "Ошибка расчёта"));
    target.append(panel);
    return;
  }
  const grid = el("div", "outputs");
  grid.append(
    card("Тема", result.topic_label),
    card("Тональность", result.sentiment_label),
    intensityBar(result.intensity),
    card("Критичность", result.criticality_label),
  );
  panel.append(grid);
  panel.append(el("p", "marker", result.marker || ""));
  panel.append(el("p", "hint", `Модель: ${result.model}. Это новый расчёт, не сохранённый ответ.`));
  target.append(panel);
}

function renderBatch(summary) {
  const root = document.getElementById("batch-result");
  root.replaceChildren();
  const head = el("div", "cards");
  head.append(
    card("Принято", String(summary.accepted)),
    card("Отклонено", String(summary.rejected)),
    card("Средняя интенсивность", String(summary.mean_intensity)),
    card("Ошибок модели", String(summary.errors)),
  );
  root.append(head);
  const dist = el("div", "dist");
  const max = Math.max(1, ...summary.topic_distribution.map((item) => item.count));
  summary.topic_distribution.forEach((item) => {
    const row = el("div");
    row.append(el("span", "", item.label));
    const bar = el("div", "bar");
    const fill = document.createElement("i");
    fill.style.width = `${Math.round((item.count / max) * 100)}%`;
    bar.append(fill);
    row.append(bar, el("span", "", String(item.count)));
    dist.append(row);
  });
  root.append(el("h3", "", "Распределение тем"), dist);
  const top = el("ol");
  summary.top_critical_topics.forEach((item) => {
    top.append(el("li", "", `${item.label}: ${item.count} с высокой критичностью или эскалацией`));
  });
  if (!summary.top_critical_topics.length) top.append(el("li", "", "В пакете нет высокой критичности и эскалации."));
  root.append(el("h3", "", "Топ тем по высокой критичности и эскалации"), top);
  const table = document.createElement("table");
  const header = document.createElement("tr");
  ["Тема", "Тональность", "Интенсивность", "Критичность", "Маркер"].forEach((name) => {
    header.append(el("th", "", name));
  });
  table.append(header);
  summary.results.forEach((item) => {
    const row = document.createElement("tr");
    if (item.status !== "ok") {
      row.append(el("td", "", item.status), el("td", "", (item.reasons || []).join(", ")), el("td", "", ""), el("td", "", ""), el("td", "", ""));
    } else {
      [item.topic_label, item.sentiment_label, String(item.intensity), item.criticality_label, item.marker].forEach((value) => {
        row.append(el("td", "", value));
      });
    }
    table.append(row);
  });
  const scroll = el("div", "scroll");
  scroll.append(table);
  root.append(scroll);
}

function fillSelect(id, items) {
  const select = document.getElementById(id);
  select.replaceChildren();
  items.forEach((item) => {
    const option = document.createElement("option");
    option.value = item.id;
    option.textContent = item.label;
    select.append(option);
  });
}

function renderPassport(data) {
  const root = document.getElementById("passport");
  root.replaceChildren(
    card("Открытые", String(data.open.count)),
    card("Контроль", String(data.open.control)),
    card("Синтетика", String(data.synthetic.count)),
    card("Комбинации", String(data.synthetic.combinations)),
  );
  document.getElementById("passport-note").textContent = `Лицензия: ${data.open.licenses.join(", ")}. Даты: ${data.open.obtained_at.join(", ")}. Пересечение обучения и контроля: ${data.overlap_train_control}. Пересечение открытого и синтетики: ${data.overlap_open_synthetic}.`;
}

function renderMetrics(data) {
  const root = document.getElementById("metrics");
  root.replaceChildren();
  const table = document.createElement("table");
  const header = document.createElement("tr");
  ["Модель", "N", "F1 темы", "F1 тональности", "F1 критичности", "|корреляция|"].forEach((name) => {
    header.append(el("th", "", name));
  });
  table.append(header);
  [data.rules, data.baseline, data.synthetic_holdout, data.synthetic_to_open].forEach((view) => {
    const row = document.createElement("tr");
    [view.name, view.n, view.topic_macro_f1, view.sentiment_macro_f1, view.criticality_macro_f1, view.abs_correlation].forEach((value) => {
      row.append(el("td", "", String(value)));
    });
    table.append(row);
  });
  const scroll = el("div", "scroll");
  scroll.append(table);
  root.append(scroll);
  data.notes.forEach((note) => root.append(el("p", "lead", note)));
  root.append(el("p", "hint", "Ориентиры: F1 темы ≥ 0,72, F1 критичности ≥ 0,65, |корреляция| < 0,5."));
}

document.getElementById("method-switch").addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  state.method = button.dataset.method;
  document.querySelectorAll("#method-switch button").forEach((item) => {
    item.setAttribute("aria-pressed", String(item === button));
  });
  document.getElementById("method-hint").textContent = hints[state.method];
});

document.getElementById("analyze-btn").addEventListener("click", async () => {
  const text = document.getElementById("complaint").value.trim();
  const slot = document.getElementById("analyze-result");
  if (!text) {
    setStatus("analyze-status", "Вставьте текст.", true);
    slot.replaceChildren();
    return;
  }
  setStatus("analyze-status", "Считаю…");
  slot.replaceChildren();
  try {
    const result = await api("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, method: state.method }),
    });
    setStatus("analyze-status", "");
    renderAnalysis(slot, result);
  } catch (error) {
    setStatus("analyze-status", error.message, true);
    slot.replaceChildren();
  }
});

function bindExample(buttonId, exampleId) {
  document.getElementById(buttonId).addEventListener("click", () => {
    const example = state.examples.find((item) => item.id === exampleId);
    if (example) document.getElementById("complaint").value = example.text;
  });
}

document.getElementById("contrast-btn").addEventListener("click", async () => {
  const slot = document.getElementById("contrast-result");
  slot.replaceChildren(el("p", "hint", "Считаю пару…"));
  try {
    const results = await Promise.all(state.examples.map((example) => api("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: example.text, method: "rules" }),
    })));
    slot.replaceChildren();
    results.forEach((result, index) => {
      const column = el("div");
      renderAnalysis(column, result, state.examples[index].title);
      column.querySelector("article").append(el("p", "lead", state.examples[index].note));
      slot.append(column);
    });
  } catch (error) {
    slot.replaceChildren(el("p", "status error", error.message));
  }
});

async function runBatch(body) {
  setStatus("batch-status", "Считаю пакет…");
  document.getElementById("batch-result").replaceChildren();
  try {
    const summary = await api("/api/analyze/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    setStatus("batch-status", "");
    renderBatch(summary);
  } catch (error) {
    setStatus("batch-status", error.message, true);
  }
}

document.getElementById("batch-btn").addEventListener("click", () => {
  const texts = document.getElementById("batch-text").value.split("\n").map((line) => line.trim()).filter(Boolean);
  if (!texts.length) {
    setStatus("batch-status", "Добавьте хотя бы одну строку.", true);
    return;
  }
  runBatch({ texts, method: state.method });
});

document.getElementById("batch-sample").addEventListener("click", () => {
  runBatch({ split: "control", limit: 20, method: state.method });
});

document.getElementById("gen-btn").addEventListener("click", async () => {
  setStatus("gen-status", "Собираю тексты…");
  document.getElementById("gen-result").replaceChildren();
  try {
    const payload = {
      topic: document.getElementById("gen-topic").value,
      sentiment: document.getElementById("gen-sentiment").value,
      criticality: document.getElementById("gen-criticality").value,
      count: Number(document.getElementById("gen-count").value),
      method: document.getElementById("gen-method").value,
    };
    const data = await api("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const slot = document.getElementById("gen-result");
    slot.replaceChildren();
    data.items.forEach((item) => {
      const panel = el("article", "panel");
      panel.append(el("p", "", item.text));
      panel.append(el("p", "hint", `${item.topic} · ${item.sentiment} · ${item.criticality} · ${item.model} · ${item.template_id}`));
      slot.append(panel);
    });
    if (!data.items.length) setStatus("gen-status", "Новых текстов нет: дубликаты отброшены или сервис вернул пустой ответ.", true);
    else setStatus("gen-status", `Сохранено: ${data.items.length}. Источник synthetic.`);
    loadPassport();
  } catch (error) {
    setStatus("gen-status", error.message, true);
  }
});

document.getElementById("grid-btn").addEventListener("click", async () => {
  setStatus("gen-status", "Проверяю сетку…");
  try {
    const data = await api("/api/generate/grid", { method: "POST" });
    setStatus("gen-status", `Синтетика: ${data.synthetic.count}, комбинаций: ${data.synthetic.combinations}, минимум на комбинацию: ${data.synthetic.min_per_combination}.`);
    loadPassport();
  } catch (error) {
    setStatus("gen-status", error.message, true);
  }
});

document.getElementById("import-btn").addEventListener("click", async () => {
  try {
    const payload = JSON.parse(document.getElementById("import-json").value);
    const data = await api("/api/corpus/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    setStatus("import-status", `Принято: ${data.accepted.length}, отклонено: ${data.rejected.length}.`);
    loadPassport();
  } catch (error) {
    setStatus("import-status", error.message, true);
  }
});

async function loadPassport() {
  const data = await api("/api/corpus/passport");
  renderPassport(data);
}

async function init() {
  document.getElementById("method-hint").textContent = hints.rules;
  const [taxonomy, examples] = await Promise.all([
    api("/api/taxonomy"),
    api("/api/examples"),
  ]);
  state.examples = examples.items;
  fillSelect("gen-topic", taxonomy.topics);
  fillSelect("gen-sentiment", taxonomy.sentiments);
  fillSelect("gen-criticality", taxonomy.criticalities);
  bindExample("fill-calm", "calm-damage");
  bindExample("fill-emotion", "emotion-no-facts");
  await loadPassport();
  document.getElementById("metrics").append(el("p", "hint", "Считаю метрики на контроле…"));
  const report = await api("/api/report");
  renderMetrics(report.metrics);
  const limits = document.getElementById("limitations");
  report.limitations.forEach((item) => limits.append(el("li", "", item)));
}

init().catch((error) => {
  document.getElementById("analyze-status").textContent = error.message;
});
