"""Render the six review pages from the public experiment receipts and timing fixtures."""

import argparse
import json
import sys
from html import escape
from pathlib import Path

from build_demo_data import delivery, load, model_results, release_review

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ROOT / "projects"
CASE_STUDIES = ROOT / "case-studies"
DESTINATION = ROOT / "docs" / "projects"
ASR_REPO = "https://github.com/guhanp09/reading-assessment-asr"
CASEBOOK = "https://github.com/guhanp09/casebook"
TREE = f"{ASR_REPO}/tree/main"

for section in ("narration-alignment", "caption-quality"):
    sys.path.insert(0, str(CASE_STUDIES / section))
from ctc_demo import fixture as alignment_fixture  # noqa: E402
from frame_demo import fixture as caption_fixture  # noqa: E402


def projects():
    models = model_results()
    ctc = load(PROJECTS / "hindi-asr" / "evidence" / "ctc.json")
    alignment = load(CASE_STUDIES / "narration-alignment" / "evidence.json")
    captions = load(CASE_STUDIES / "caption-quality" / "evidence.json")
    release = release_review()
    queue = delivery()
    casebook = load(ROOT / "docs" / "project-sources" / "casebook.json")

    return {
        "hindi-asr": {
            "name": "Hindi ASR Adaptation", "title": "Pick the checkpoint before opening the test set.",
            "intro": "A frozen wav2vec2 backbone and a small CTC head learned from Hindi speech. Use the development curve to see why epoch 1 beat later checkpoints.",
            "proof": [(f"{models['ctc_baseline_wer']:.2%} → {models['ctc_selected_wer']:.2%}", "Held-out word error rate"),
                      (str(ctc["training_clips"]), "Hindi clips used by the CTC trainer"),
                      (str(models["ctc_test_clips"]), "Separate FLEURS test clips")],
            "action": "Compare checkpoints", "prompt": "Move from epoch 1 to epoch 6. Follow the training loss and development errors together.",
            "data": {"epochs": ctc["history"], "selected": ctc["selected_epoch"], "models": models},
            "source": f"{TREE}/projects/hindi-asr",
            "links": [("Read the full run receipt", f"{ASR_REPO}/blob/main/projects/hindi-asr/evidence/ctc.json"),
                      ("Inspect the training and selection code", f"{ASR_REPO}/blob/main/projects/hindi-asr/train_ctc.py")],
        },
        "offline-reading": {
            "name": "Child-Speech ASR and Offline Delivery", "title": "One recording. One saved result.",
            "intro": "Replay a connection loss, reconnect and restart from the recorded offline test. The same project measured recognition errors on Hindi and Marathi child speech.",
            "proof": [(f"{queue['upload_saving_fraction']:.0%}", "Smaller synthetic request than mono PCM"),
                      (f"{models['readnet_clips']}", "Public ReadNet child-speech clips"),
                      (f"{models['readnet_hindi_wer']:.1%} / {models['readnet_marathi_wer']:.1%}", "Hindi / Marathi WER with large-v3-turbo")],
            "action": "Replay the delivery test", "prompt": "Try all three states. The recording and its exact payload stay the same across retries.",
            "data": queue, "source": f"{TREE}/projects/offline-reading",
            "links": [("Open the end-to-end queue test", f"{ASR_REPO}/blob/main/projects/offline-reading/verify_queue.py"),
                      ("Check ReadNet results and limitations", f"{TREE}/projects/offline-reading#results"),
                      ("Try the miscue comparison", "../../#miscues")],
        },
        "reading-reliability": {
            "name": "Reading-Score Reliability", "title": "Would you release a scorer that passes overall?",
            "intro": "A 500-clip simulation exercises a release policy for reading errors, word timing and words correct per minute. Compare quiet and classroom recordings within Marathi.",
            "proof": [(str(release["slices"][0]["clips"]), "Simulated clip records"),
                      (str(release["slices"][0]["speakers"]), "Speaker clusters used for uncertainty"),
                      (f"{release['slices'][2]['recall']:.1%}", "Marathi classroom miscue recall")],
            "action": "Compare the release decision by slice", "prompt": "Open the Marathi classroom slice. Each metric is compared with its predeclared threshold.",
            "data": release, "source": f"{TREE}/projects/reading-reliability",
            "links": [("Read the complete audit and confidence intervals", f"{ASR_REPO}/blob/main/projects/reading-reliability/evidence/report.md"),
                      ("Inspect scoring and release policy", f"{ASR_REPO}/blob/main/projects/reading-reliability/audit.py")],
        },
        "narration-alignment": {
            "name": "Narration Alignment", "title": "A blank lets CTC keep both Ls.",
            "intro": "Step through a five-frame CTC fixture, then inspect the production receipt for the word map that drove captions and animation.",
            "proof": [(str(alignment["scripted_words"]), "Scripted production words"),
                      (str(alignment["utterances"]), "Aligned utterances"),
                      (f"{alignment['reported_early_whisper_timestamp_on_one_read_ms']} ms", "Whisper timestamps early on one read, up to")],
            "action": "Step through the alignment path", "prompt": "Select a frame to reveal the collapsed path so far. This fixture uses known target text and frame probabilities.",
            "data": alignment_fixture(), "source": f"{TREE}/case-studies/narration-alignment",
            "links": [("Inspect the production alignment receipt", f"{ASR_REPO}/blob/main/case-studies/narration-alignment/evidence.json"),
                      ("Run the Viterbi fixture", f"{ASR_REPO}/blob/main/case-studies/narration-alignment/ctc_demo.py")],
        },
        "caption-quality": {
            "name": "Offline ASR and Caption QA", "title": "How close can a caption land to a word onset?",
            "intro": "Explore the nearest frame midpoint at 30 fps. The production check measured every highlight against a locked word map and verified audio preservation across the caption revision.",
            "proof": [(f"{captions['display_words']:,}", "Timed display words"),
                      (f"{captions['maximum_render_word_onset_error_ms']:.2f} ms", "Largest measured render-onset deviation"),
                      (str(captions["missed_highlights"]), "Missed highlights")],
            "action": "Select a word onset", "prompt": "Compare the target and rendered midpoint. The bound is half a frame. It describes render timing relative to the locked map.",
            "data": caption_fixture(), "source": f"{TREE}/case-studies/caption-quality",
            "links": [("Inspect the measured delivery and audio checks", f"{ASR_REPO}/blob/main/case-studies/caption-quality/evidence.json"),
                      ("Run the frame-midpoint fixture", f"{ASR_REPO}/blob/main/case-studies/caption-quality/frame_demo.py")],
        },
        "casebook": {
            "name": "Casebook", "title": "When should a support assistant stop answering?",
            "intro": "Ask the same narrow system for versioned evidence, an answer outside its corpus or a document from before its release. Each choice opens a saved investigation.",
            "proof": [("1,365", "Indexed evidence chunks"), ("78", "Authored evaluation questions"),
                      ("2", "Versioned HTTPX documentation snapshots")],
            "action": "Choose a saved investigation", "prompt": "Compare a supported TLS question with a request outside the corpus or before the version’s release.",
            "data": casebook, "source": CASEBOOK,
            "links": [("Open the original structured traces", casebook["source"]),
                      ("Inspect retrieval results and evaluation scope", f"{CASEBOOK}/blob/main/reports/analysis.md")],
        },
    }


def html(slug, project):
    name, title, intro = (escape(project[key]) for key in ("name", "title", "intro"))
    source = escape(project["source"], quote=True)
    metrics = "\n            ".join(f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>" for value, label in project["proof"])
    links = "\n          ".join(f'<a href="{escape(url, quote=True)}">{escape(label)}&nbsp;<span aria-hidden="true">↗</span></a>'
                                for label, url in project["links"])
    payload = json.dumps(project["data"], ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return f'''<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <meta name="description" content="{escape(project['intro'], quote=True)}">
    <meta name="theme-color" content="#f2f7f4">
    <title>{name} | Guhan Purushothaman</title>
    <link rel="stylesheet" href="../../demo.css">
    <link rel="stylesheet" href="../../project-preview.css">
    <script src="../../project-preview.js" defer></script>
  </head>
  <body data-project="{slug}">
    <a class="skip-link" href="#experiment">Skip to the experiment</a>
    <header class="masthead wrap">
      <a class="owner" href="https://github.com/guhanp09">Guhan Purushothaman</a>
      <nav aria-label="Project navigation">
        <a href="../../">Portfolio demo</a>
        <a href="{source}">Project on GitHub <span aria-hidden="true">↗</span></a>
      </nav>
    </header>
    <main class="wrap project-main">
      <section class="project-hero" aria-labelledby="project-title">
        <p class="subject">{name}</p>
        <h1 id="project-title">{title}</h1>
        <p class="intro">{intro}</p>
        <dl class="proof-grid">
            {metrics}
        </dl>
      </section>
      <section class="panel experiment" id="experiment" aria-labelledby="experiment-title">
        <div class="section-intro">
          <h2 id="experiment-title">{escape(project['action'])}</h2>
          <p>{escape(project['prompt'])}</p>
        </div>
        <div class="choices project-choices" id="project-choices" role="group" aria-labelledby="experiment-title"></div>
        <div id="project-output" class="project-output" role="status" aria-atomic="true"></div>
        <noscript><p class="notice">Explore the saved outputs using the evidence links below.</p></noscript>
        <div class="project-links">
          {links}
        </div>
      </section>
    </main>
    <footer class="wrap footer">
      <p>Portfolio work sample by Guhan Purushothaman. The project documentation describes the data and experiment scope.</p>
      <a href="{source}">Read the full project guide <span aria-hidden="true">↗</span></a>
    </footer>
    <script type="application/json" id="project-data">{payload}</script>
  </body>
</html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare published pages with the evidence")
    args = parser.parse_args()
    for slug, project in projects().items():
        page = DESTINATION / slug / "index.html"
        rendered = html(slug, project)
        if args.check:
            if page.read_text(encoding="utf-8") != rendered:
                raise SystemExit(f"{slug} differs from its source. Run tools/build_project_previews.py.")
        else:
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text(rendered, encoding="utf-8")
    print("All six project pages match their source evidence.")


if __name__ == "__main__":
    main()
