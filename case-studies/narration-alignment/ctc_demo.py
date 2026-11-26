"""Show token boundaries from a small CTC forced-alignment trellis."""

import json
from math import inf, log


def viterbi(probabilities, labels, blank="_"):
    states = [blank]
    for label in labels:
        states.extend((label, blank))
    scores = [-inf] * len(states)
    scores[0] = 0.0
    backtrack = []
    for frame in probabilities:
        next_scores, moves = [], []
        for state, label in enumerate(states):
            sources = [state]
            if state > 0:
                sources.append(state - 1)
            if state > 1 and label != blank and label != states[state - 2]:
                sources.append(state - 2)
            previous = max(sources, key=scores.__getitem__)
            next_scores.append(scores[previous] + log(frame[label]))
            moves.append(previous)
        backtrack.append(moves)
        scores = next_scores

    state = max((len(states) - 2, len(states) - 1), key=scores.__getitem__)
    if scores[state] == -inf:
        raise ValueError("no path can produce the given labels")
    path = []
    for moves in reversed(backtrack):
        path.append(states[state])
        state = moves[state]
    return path[::-1]


def fixture():
    target = ["L", "L"]
    frames = [{"_": 1 - prob, "L": prob} for prob in (0.15, 0.91, 0.07, 0.89, 0.12)]
    path = viterbi(frames, target)
    assert path == ["_", "L", "_", "L", "_"]
    return {"target": target, "frame_path": path, "blank": "_", "probabilities": frames}


def main():
    print(json.dumps(fixture(), indent=2))


if __name__ == "__main__":
    main()
