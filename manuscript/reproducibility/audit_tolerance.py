"""Enumerate every final eligibility change in the original 42 banks."""
from pathlib import Path
import json
from replay_decisions import choose

def main():
    banks = json.loads(Path(__file__).with_name("candidate_overlap.json").read_bytes())["TCGA and AMP-AD"]
    assert len(banks) == 42 and all(len(b["score"]) == 5 for b in banks)
    def decisions(delta):
        return tuple(choose(b, range(5), delta=delta) for b in banks)

    # Each gap starts a left-closed interval on which all eligible sets are fixed.
    cuts = sorted({max(b["score"]) - score for b in banks for score in b["score"]})
    match = [decisions(d) == decisions(.01) for d in cuts]
    i = max(j for j, d in enumerate(cuts) if d <= .01)
    assert match[i]
    first = last = i
    while first and match[first-1]:
        first -= 1
    while last + 1 < len(cuts) and match[last+1]:
        last += 1
    lo, hi = cuts[first], cuts[last+1]
    print(f"42 bank decisions unchanged on [{lo!r}, {hi!r}) at fixed scores.")
    assert round(lo, 10) == .0096432203 and round(hi, 10) == .0112825907
    assert lo <= .00965 < .01 < .01128 < hi
    assert decisions(.00965) == decisions(.01128) == decisions(.01)

if __name__ == "__main__":
    main()

