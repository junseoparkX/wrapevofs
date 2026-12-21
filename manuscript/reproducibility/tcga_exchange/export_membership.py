"""For authorised archive holders. Read two sealed training archives locally.

No network, no fitted models and no participants enter the export. The private
codebook lives in this process only. Use a fresh output path in a private area.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import SystemRandom

from check_membership import HERE, RULES, key, read, verify


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def sealed_files(single, double):
    protocol = double / "protocol.json"
    dlock = double / "decision_lock.json"
    slock = single / "control_lock.json"
    assert read(protocol)["clock"] == sha(slock)
    assert read(dlock)["inputs"] == sha(protocol)
    files = {p: sha(p) for p in (protocol, dlock, slock)}
    for lock, folder, stem in ((slock, single / "control_private", "c"),
                               (dlock, double / "private", "train")):
        entries = read(lock)["files"]
        assert set(entries) == {f"{stem}{i}.json" for i in range(30)}
        for filename, signature in entries.items():
            files[folder / filename] = signature
    assert all(sha(p) == digest for p, digest in files.items())
    return files


def retrieve(single, double, banks):
    index = {key(bank): bank for bank in banks}
    out = {}
    for i in range(30):
        old = read(single / "control_private" / f"c{i}.json")
        new = read(double / "private" / f"train{i}.json")
        assert old["key"] == new["key"]
        assert len(old["rows"]) == len(new["rows"]) == 21
        assert old["rows"][0]["first"] == new["rows"][0]["first"] == 42
        # The first schedule (42 through 46) checks the earlier implementation.
        for a, b in zip(old["rows"][1:], new["rows"][1:]):
            assert a["first"] == b["first"]
            for op, row, choice in (("single", a, b["single"]), ("double", b, b["selection"])):
                k = (op, *new["key"], row["first"])
                bank = index[k]
                assert k not in out and row["scores"] == bank["scores"]
                panels = list(map(set, row["masks"]))
                for rule in RULES[:-1]:
                    assert panels.index(set(choice[rule])) == bank["selection"][rule]
                out[k] = {"start": choice["start"], "masks": row["masks"]}
    assert set(out) == set(index)
    return [out[key(bank)] for bank in banks]


def encode(banks, private):
    def scope(bank):
        return bank["repeat"], bank["screen"]

    features = defaultdict(set)
    for b, p in zip(banks, private):
        for row in [p["start"], *p["masks"]]:
            features[scope(b)].update(row)
    codebooks = {}
    for domain, names in features.items():
        shuffled = list(names)
        SystemRandom().shuffle(shuffled)
        codebooks[domain] = {v: i for i, v in enumerate(shuffled, start=1)}
    records = []
    for b, p in zip(banks, private):
        codes = codebooks[scope(b)]
        records.append({"start": sorted(codes[v] for v in p["start"]),
                        "masks": [sorted(codes[v] for v in row) for row in p["masks"]]})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--single", "--double", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    paths = parser.parse_args()
    if paths.out.exists():
        parser.error("Choose an unused path for the coded output.")
    locked = sealed_files(paths.single, paths.double)
    banks = read(HERE / "banks.json")
    private = retrieve(paths.single, paths.double, banks)
    verify(private, coded=False)
    records = encode(banks, private)
    verify(records)
    assert locked == sealed_files(paths.single, paths.double)
    with paths.out.open("x", encoding="utf-8") as stream:
        json.dump(records, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    assert read(paths.out) == records
    print("Checked both training locks before and after verification. Exported coded membership.")


if __name__ == "__main__":
    main()

