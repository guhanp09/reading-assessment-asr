"""Verify the quantization error of nearest frame-midpoint sampling."""

import json


def main():
    fps = 30
    onsets = (0.172, 0.319, 0.554, 1.002, 2.786)
    errors_ms = []
    for onset in onsets:
        frame = max(0, round(onset * fps - 0.5))
        midpoint = (frame + 0.5) / fps
        errors_ms.append(1000 * abs(midpoint - onset))
    limit_ms = 500 / fps
    assert max(errors_ms) <= limit_ms
    print(json.dumps({"fps": fps, "fixture_words": len(onsets),
                      "max_error_ms": round(max(errors_ms), 3), "half_frame_ms": round(limit_ms, 3)}, indent=2))


if __name__ == "__main__":
    main()
