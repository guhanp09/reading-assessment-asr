"use strict";

const element = (id) => document.getElementById(id);
const put = (id, value) => { element(id).textContent = value; };
const percentage = (value, digits = 1) => `${(100 * value).toFixed(digits)}%`;
const bytes = new Intl.NumberFormat("en-US");

function choices(id, options, active, render) {
  const box = element(id);
  const buttons = new Map();
  for (const option of options) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = option.label;
    button.addEventListener("click", () => {
      for (const [optionId, sibling] of buttons) {
        sibling.setAttribute("aria-pressed", String(optionId === option.id));
      }
      render(option.id);
    });
    button.setAttribute("aria-pressed", String(active === option.id));
    buttons.set(option.id, button);
    box.append(button);
  }
}

function transcript(id, text, highlight = []) {
  const target = element(id);
  target.replaceChildren();
  text.split(" ").forEach((word, index) => {
    if (index > 0) target.append(" ");
    if (highlight.includes(index)) {
      const mark = document.createElement("mark");
      mark.textContent = word;
      target.append(mark);
    } else {
      target.append(word);
    }
  });
}

function setupReadings(examples) {
  let example = examples[0];
  let mode = "raw";

  function render() {
    const [kind, position, expected, observed] = example.reference.events[0];
    const output = example[mode];
    const isCleaned = mode === "cleaned";
    const referenceHighlight = [];
    if (kind === "substitution") referenceHighlight.push(position);
    if (kind === "repetition") referenceHighlight.push(position, position + 1);
    const outputHighlight = isCleaned ? (kind === "repetition" ? [] : [position]) : referenceHighlight;
    transcript("passage", example.passage, [position]);
    transcript("reference", example.reference.text, referenceHighlight);
    transcript("hypothesis", output.text, outputHighlight);
    put("transcript-label", isCleaned ? "Illustrative cleanup" : "Saved ASR output");
    put("reading-score", `${output.correct}/${example.word_count}`);
    const caption = kind === "substitution" ? `${observed} for ${expected}` : expected || observed;
    put("reading-event", isCleaned ? "Reading event hidden" : `${example.label} · ${caption}`);
    element("reading-event").classList.toggle("alert", isCleaned);

    if (isCleaned) {
      const note = output.correct === example.reference.correct
        ? "The score stays the same. The repetition still disappears from the reading record."
        : `The displayed score rises from ${example.reference.correct} to ${output.correct} correct words, even though the recorded reading is unchanged.`;
      put("reading-explanation", note);
    } else {
      put("reading-explanation", `The saved output preserves the ${kind}, so it remains visible to the scorer.`);
    }
  }

  choices("reading-choices", examples, example.id, (id) => {
    example = examples.find((row) => row.id === id);
    render();
  });
  choices("mode-choices", [{ id: "raw", label: "Saved ASR" }, { id: "cleaned", label: "Cleaned transcript" }], mode, (id) => {
    mode = id;
    render();
  });
  render();
}

function setupReliability({ slices, decision, policy }) {
  function render(id) {
    const row = slices.find((entry) => entry.id === id);
    const passed = row.gate.status === "pass";
    put("slice-name", row.label);
    put("slice-n", `${row.clips} clips · ${row.speakers} speakers`);
    put("slice-gate", passed ? "Passes the slice checks" : "Hold this slice for review");
    element("slice-gate").classList.toggle("alert", !passed);
    put("recall", percentage(row.recall));
    put("recall-detail", `${row.matched_events} of ${row.reference_events} events · minimum ${percentage(policy.min_recall, 0)}`);
    put("mae", row.mae.toFixed(2));
    put("mae-detail", `95% interval ${row.mae_interval.map((value) => value.toFixed(2)).join("–")}`);
    put("onsets", percentage(row.onsets_within));
    put("onset-detail", `Minimum ${percentage(policy.min_onsets_within_tolerance, 0)}`);

    const explanation = {
      overall: "The aggregate meets the example thresholds. Open the Marathi classroom slice before deciding to release.",
      quiet: "The quiet Marathi slice meets the example thresholds. Compare the same language under classroom noise.",
      classroom: `Recall and word timing fail. The upper error interval also exceeds ${policy.max_wcpm_mae_upper} WCPM. Review this slice and collect more classroom examples.`,
    };
    put("slice-explanation", explanation[id]);
  }

  put("release-decision", decision === "review" ? "Hold for review" : "Pass");
  choices("slice-choices", slices, "overall", render);
  render("overall");
}

function setupDelivery(run) {
  const steps = [
    { id: "offline", label: "Connection down", state: `${run.offline_flush.pending} pending`, detail: "The client retains the job locally when the API is unreachable." },
    { id: "reconnected", label: "Reconnect", state: `${run.reconnected_flush.sent} delivered`, detail: `${run.reconnected_flush.pending} pending after the original upload completes.` },
    { id: "replayed", label: "Replay after restart", state: `${run.result_rows} saved result`, detail: run.replay_after_server_restart_cached ? "The retry returns the saved result for the same payload, with one persistent row." : "The retry needs review." },
  ];
  function render(id) {
    const step = steps.find((entry) => entry.id === id);
    put("queue-state", step.state);
    put("queue-detail", step.detail);
  }
  put("upload-saving", percentage(run.upload_saving_fraction, 0));
  put("upload-detail", `${bytes.format(run.upload_bytes)} bytes versus ${bytes.format(run.pcm_bytes)} bytes of mono PCM.`);
  choices("queue-choices", steps, "offline", render);
  render("offline");
}

async function start() {
  const response = await fetch("demo-data.json");
  if (!response.ok) throw new Error("Could not load prior run results");
  const { readings, reliability, delivery, models } = await response.json();
  setupReadings(readings);
  setupReliability(reliability);
  setupDelivery(delivery);
  put("ctc-result", `${percentage(models.ctc_baseline_wer, 2)} → ${percentage(models.ctc_selected_wer, 2)}`);
  put("ctc-detail", `${models.ctc_test_clips} Hindi FLEURS test clips.`);
  put("readnet-result", `${percentage(models.readnet_hindi_wer, 2)} Hindi · ${percentage(models.readnet_marathi_wer, 2)} Marathi`);
  put("readnet-detail", `Whisper large-v3-turbo on ${models.readnet_clips} public ReadNet clips.`);
}

start().catch(() => { element("load-error").hidden = false; });
