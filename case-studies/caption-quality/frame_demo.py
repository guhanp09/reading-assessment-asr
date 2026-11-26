"""Verify the quantization error of nearest frame-midpoint sampling."""

import json


def fixture():
    fps = 30
    onsets = (0.172, 0.319, 0.554, 1.002, 2.786)
    observations = []
    for onset in onsets:
        frame = max(0, round(onset * fps - 0.5))
        midpoint = (frame + 0.5) / fps
        observations.append({"onset_ms": 1000 * onset, "frame": frame,
                             "midpoint_ms": 1000 * midpoint, "deviation_ms": 1000 * (midpoint - onset)})
    limit_ms = 500 / fps
    maximum = max(abs(item["deviation_ms"]) for item in observations)
    assert maximum <= limit_ms
    return {"fps": fps, "half_frame_ms": limit_ms, "max_error_ms": maximum, "observations": observations}


def main():
    print(json.dumps(fixture(), indent=2))


if __name__ == "__main__":
    main()
