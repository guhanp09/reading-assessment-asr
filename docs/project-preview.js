"use strict";

const output = document.getElementById("project-output");
const controls = document.getElementById("project-choices");
const data = JSON.parse(document.getElementById("project-data").textContent);
const percent = (value, digits = 1) => `${(value * 100).toFixed(digits)}%`;
const count = new Intl.NumberFormat("en-US");

function make(tag, className = "", text = "") {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text) element.textContent = text;
  return element;
}

function choices(items, selected, update) {
  const buttons = [];
  for (const [id, label] of items) {
    const button = make("button", "", label);
    button.type = "button";
    buttons.push([id, button]);
    button.addEventListener("click", () => select(id));
    controls.append(button);
  }
  function select(id) {
    for (const [key, button] of buttons) button.setAttribute("aria-pressed", String(key === id));
    output.replaceChildren();
    update(id);
  }
  select(selected);
}

function metrics(items) {
  const grid = make("dl", "experiment-metrics");
  for (const [label, value] of items) {
    const group = make("div");
    group.append(make("dt", "", label), make("dd", "", value));
    grid.append(group);
  }
  return grid;
}

function result(text, alert = false) {
  return make("span", `result-tag experiment-tag${alert ? " alert" : ""}`, text);
}

function note(text) {
  return make("p", "experiment-note", text);
}

function training({ epochs, selected, models }) {
  const peak = Math.max(...epochs.map((row) => row.validation.wer));
  choices(epochs.map(({ epoch }) => [epoch, epoch ? `Epoch ${epoch}` : "Baseline"]), selected, (epoch) => {
    const row = epochs.find((item) => item.epoch === epoch);
    const chart = make("div", "epoch-chart");
    chart.setAttribute("aria-label", "Development word error rate by epoch");
    chart.setAttribute("role", "img");
    for (const item of epochs) {
      const column = make("div", `epoch-column${item.epoch === epoch ? " selected" : ""}`);
      column.title = `Epoch ${item.epoch}: ${percent(item.validation.wer, 2)} development WER`;
      const bar = make("div", "epoch-bar");
      bar.style.setProperty("--height", percent(item.validation.wer / peak, 2));
      column.append(bar, make("span", "", String(item.epoch)));
      chart.append(column);
    }
    const loss = epoch ? row.training_ctc_loss.toFixed(2) : "Baseline";
    output.append(chart, make("p", "chart-caption", "Development WER across epochs 0–6"));
    output.append(metrics([["Development WER", percent(row.validation.wer, 2)],
                           ["Development CER", percent(row.validation.cer, 2)], ["Training CTC loss", loss]]));
    if (epoch === selected) {
      output.append(result("Selected by lowest development CER"),
                    note(`The locked test result for this checkpoint is ${percent(models.ctc_selected_wer, 2)} WER.`));
    } else if (epoch === 0) {
      output.append(note(`The pretrained baseline scored ${percent(models.ctc_baseline_wer, 2)} WER on the same held-out split.`));
    } else {
      output.append(note("Use development CER for model selection. The run reserves its held-out comparison for the baseline and selected checkpoint."));
    }
  });
}

function offline(run) {
  const entries = [
    ["Connection down", `${run.offline_flush.pending} pending`, "The client retains the recording in its local spool when the API is unavailable."],
    ["Reconnect", `${run.reconnected_flush.sent} delivered`, "The CLI sends the existing queued job and removes it from the pending spool after success."],
    ["Replay after restart", `${run.result_rows} saved result`, "The saved result is returned for the same request body after a server restart. The database still has one row."],
  ];
  choices(entries.map(([label], index) => [index, label]), 0, (index) => {
    const [label, state, detail] = entries[index];
    output.append(make("h3", "", label), metrics([["Recorded state", state], ["Opus and JSON upload", `${count.format(run.upload_bytes)} B`],
                                                 ["16 kHz mono PCM", `${count.format(run.pcm_bytes)} B`]]), note(detail));
  });
}

function reliability({ slices, decision, policy }) {
  choices(slices.map((row) => [row.id, row.label]), "overall", (id) => {
    const slice = slices.find((row) => row.id === id);
    const failed = slice.gate.status !== "pass";
    output.append(make("h3", "", slice.label), result(failed ? "Hold slice for review" : "Slice passes", failed),
                  metrics([["Miscue recall", percent(slice.recall)], ["WCPM absolute error", slice.mae.toFixed(2)],
                           [`Onsets within ${policy.onset_tolerance_seconds * 1000} ms`, percent(slice.onsets_within)]]));
    const interval = slice.mae_interval.map((bound) => bound.toFixed(2)).join("–");
    output.append(note(`${slice.clips} clips · ${slice.speakers} speakers · ${slice.matched_events}/${slice.reference_events} reference events detected. WCPM error interval ${interval}.`));
    const threshold = `Recall ≥ ${percent(policy.min_recall, 0)}, onsets ≥ ${percent(policy.min_onsets_within_tolerance, 0)}, upper WCPM error interval ≤ ${policy.max_wcpm_mae_upper}.`;
    const decisionLabel = decision === "review" ? "hold for review" : "pass";
    output.append(note(`Example thresholds: ${threshold} Overall release decision: ${decisionLabel}.`));
  });
}

function alignment({ frame_path: path, blank }) {
  choices(path.map((_, index) => [index, `Frame ${index}`]), 0, (frame) => {
    const row = make("div", "trellis");
    for (const [index, token] of path.entries()) {
      const cell = make("div", `frame${index <= frame ? " visited" : ""}`);
      cell.append(make("small", "", `Frame ${index}`), make("strong", "", index <= frame ? (token === blank ? "Blank" : token) : "·"));
      row.append(cell);
    }
    const collapsed = path.slice(0, frame + 1)
      .filter((token, index) => token !== path[index - 1] && token !== blank).join("");
    const summary = make("p", "path-summary", "Collapsed output");
    summary.append(make("strong", "", collapsed || "Empty"));
    const explanation = frame >= 3
      ? "A blank separates the two L emissions. Collapsing consecutive repeats and removing blanks leaves both letters."
      : "Advance to frame 3 to see the second L survive the CTC collapse.";
    output.append(row, summary, note(explanation));
  });
}

function captions({ observations, half_frame_ms: halfFrame }) {
  choices(observations.map((sample, index) => [index, `${sample.onset_ms.toFixed(0)} ms`]), 0, (index) => {
    const sample = observations[index];
    const timeline = make("div", "frame-timeline");
    const marker = make("span", "onset-marker");
    marker.style.setProperty("--onset", `${50 - sample.deviation_ms / (2 * halfFrame) * 100}%`);
    timeline.append(marker);
    timeline.setAttribute("aria-hidden", "true");
    output.append(timeline, make("p", "timeline-caption", "Dot: target onset. Dashed line: selected frame midpoint."),
                  metrics([["Target word onset", `${sample.onset_ms.toFixed(1)} ms`],
                           [`Frame ${sample.frame} midpoint`, `${sample.midpoint_ms.toFixed(1)} ms`],
                           ["Absolute deviation", `${Math.abs(sample.deviation_ms).toFixed(2)} ms`]]),
                  result(`Within the ${halfFrame.toFixed(2)} ms half-frame bound`));
  });
}

function casebook({ cases }) {
  choices(cases.map((item) => [item.id, item.label]), cases[0].id, (id) => {
    const item = cases.find((entry) => entry.id === id);
    output.append(make("h3", "", item.query), result(item.outcome, item.evidence.length === 0),
                  metrics([["HTTPX version", item.version], ["Evidence date cutoff", item.as_of || "Open"],
                           ["Cited sources", String(item.evidence.length)]]), note(item.note));
    if (item.evidence.length) {
      const list = make("ul", "case-evidence");
      for (const source of item.evidence) {
        const link = make("a", "", source.label);
        link.href = source.url;
        const line = make("li");
        line.append(link);
        list.append(line);
      }
      output.append(list);
    }
  });
}

const render = { "hindi-asr": training, "offline-reading": offline, "reading-reliability": reliability,
                 "narration-alignment": alignment, "caption-quality": captions, casebook };
render[document.body.dataset.project](data);
