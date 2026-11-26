"""Generate a fixed oral-reading audit fixture without recordings or participant data."""

import random

LANGUAGES = ("hi", "mr", "ta", "te", "en")
ERRORS = ("omission", "substitution")
DISFLUENCIES = ("insertion", "repetition", "partial_word", "hesitation", "self_correction")


def observed(rng, passage_words, events, onsets, *, retention, time_jitter, timing_coverage):
    detected = [event for event in events if rng.random() < retention]
    if rng.random() < 0.18:
        false_flag = ("repetition", rng.randrange(passage_words))
        if false_flag not in detected:
            detected.append(false_flag)
    timings = {
        index: round(max(0.0, onset + rng.uniform(-time_jitter, time_jitter)), 3)
        for index, onset in onsets.items() if rng.random() < timing_coverage
    }
    return {
        "correct_words": passage_words - sum(kind in ERRORS for kind, _ in detected),
        "events": [{"type": kind, "target_index": index} for kind, index in sorted(detected)],
        "word_onsets": timings,
    }


def demo_rows(seed=26):
    rng = random.Random(seed)
    rows = []
    for language in LANGUAGES:
        for learner in range(25):
            grade = "early" if learner % 2 == 0 else "later"
            level = ("beginning", "developing", "fluent")[learner % 3]
            for attempt in range(4):
                noise = "quiet" if attempt < 2 else "classroom"
                weak = language == "mr" and noise == "classroom"
                passage_words = rng.randint(40, 55)
                duration = round(rng.uniform(45, 60), 2)
                error_count = rng.randint(6, 9) if weak else rng.randint(1, 5)
                errors = [(rng.choice(ERRORS), index) for index in rng.sample(range(passage_words), error_count)]
                events = errors + [(rng.choice(DISFLUENCIES), rng.randrange(passage_words))]
                onsets = {5: 3.4, 16: 10.4, 29: 24.1}
                rows.append({
                    "clip_id": f"{language}-{learner:02d}-{attempt}",
                    "speaker_id": f"synthetic-{language}-{learner:02d}",
                    "language": language, "age_band": grade, "reading_level": level,
                    "accent": "variant-a" if learner % 3 else "variant-b",
                    "gender": ("group-a", "group-b", "undisclosed")[learner % 3],
                    "device": "phone" if attempt % 2 == 0 else "tablet", "noise": noise,
                    "passage_words": passage_words, "scoring_seconds": duration,
                    "reference": {
                        "correct_words": passage_words - error_count,
                        "events": [{"type": kind, "target_index": index} for kind, index in sorted(events)],
                        "word_onsets": onsets,
                    },
                    "reviewer": observed(rng, passage_words, events, onsets,
                                         retention=0.96, time_jitter=0.035, timing_coverage=0.98),
                    "prediction": observed(rng, passage_words, events, onsets,
                                            retention=0.28 if weak else 0.94,
                                            time_jitter=0.23 if weak else 0.07,
                                            timing_coverage=0.70 if weak else 0.96),
                })
    return rows
