"""Prepare unranked TRANSBIG expression data for a local analysis.

Run with Python 3.12 and NumPy. The first run downloads the public GEO Series
Matrix and its data dictionary from NCBI by HTTPS. Individual expression
profiles, labels and hospital assignments must stay in the analysis directory.
The JSON audit contains aggregate counts and checksums only.
"""
from collections import Counter
import argparse
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

import numpy as np

BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE7nnn/GSE7390/"
MATRIX = "matrix/GSE7390_series_matrix.txt.gz"
DICTIONARY = "suppl/GSE7390_transbig2006affy_README.txt"
CENTRES = ("GUY", "IGR", "JRH", "KAR", "RH")
FILE_HASH = {
    MATRIX: "950cde4ba15f919d11cd446657798600776b1f9c84db180ff8e7c1af727780cc",
    DICTIONARY: "cc93c6ee10b490e6077baf705e02eb2fdd118d9a663cd2f07ccc049e99997056",
}


def source(root, key):
    path = root / Path(key).name
    if not path.is_file():
        # Pin the exact archive and fail on an updated GEO record.
        with urlopen(BASE + key, timeout=180) as request, path.open("xb") as out:
            shutil.copyfileobj(request, out)
    if sha256(path.read_bytes()).hexdigest() != FILE_HASH[key]:
        raise ValueError(f"{path.name} differs from the prespecified GEO source")
    return path


def prepare(root):
    dictionary = source(root, DICTIONARY)
    text = " ".join(dictionary.read_text(encoding="latin1").split())
    if "er Estrogen receptors 0 = negative 1 = positive" not in text:
        raise ValueError("Check ER coding against the GEO data dictionary")
    matrix = source(root, MATRIX)
    attrs = {}
    accessions = platforms = None
    names, rows = [], []
    with gzip.open(matrix, "rt", encoding="utf8", newline="") as stream:
        records = csv.reader(stream, delimiter="\t")
        for line in records:
            if not line:
                continue
            if line[0] == "!series_matrix_table_begin":
                break
            if line[0] == "!Sample_geo_accession":
                accessions = line[1:]
            if line[0] == "!Sample_platform_id":
                platforms = line[1:]
            if line[0] == "!Sample_characteristics_ch1":
                key = line[1].partition(":")[0]
                if key in {"er", "hospital", "id", "samplename"}:
                    if key in attrs or not all(s.startswith(key + ":") for s in line[1:]):
                        raise ValueError(f"Ambiguous sample field {key}")
                    attrs[key] = [s.partition(":")[2].strip() for s in line[1:]]
        header = next(records)
        if header[0] != "ID_REF" or header[1:] != accessions:
            raise ValueError("Sample annotation and matrix order do not match")
        if platforms != ["GPL96"] * len(accessions):
            raise ValueError("Unexpected platform")
        for line in records:
            if not line:
                continue
            if line[0] == "!series_matrix_table_end":
                break
            if len(line) != len(header):
                raise ValueError("Ragged expression matrix")
            names.append(line[0])
            rows.append(np.asarray(line[1:], dtype=np.float64))
    raw = np.asarray(rows, dtype=np.float64).T
    n, p = raw.shape
    if (n, p) != (198, 22283) or len(set(names)) != p:
        raise ValueError("Unexpected input shape or repeated probe names")
    if not all(len(attrs[key]) == n for key in ("er", "hospital", "id", "samplename")):
        raise ValueError("Incomplete clinical data")
    # In the study dictionary institutional IDs are local to a hospital.
    patients = list(zip(attrs["hospital"], attrs["id"]))
    unique = np.ones(n, dtype=bool)
    for values in (accessions, attrs["samplename"], patients):
        counts = Counter(values)
        unique &= np.asarray([counts[value] == 1 for value in values])
    definite = np.asarray([x in ("0", "1") for x in attrs["er"]])
    finite = np.isfinite(raw).all(axis=1)
    complete = np.asarray([site in CENTRES and pid not in {"", "NA"} for site, pid in patients])
    keep = unique & definite & finite & complete
    X = np.ascontiguousarray(raw[keep])
    y = np.asarray([int(s) for s, ok in zip(attrs["er"], keep) if ok], dtype=np.int64)
    centre = np.asarray([CENTRES.index(site) for site, ok in zip(attrs["hospital"], keep) if ok],
                        dtype=np.int64)
    array_names = np.asarray(names, dtype=np.str_)
    profiles = len({sha256(row.tobytes()).digest() for row in X})
    if len(X) != profiles or len(X) != 198 or y.sum() != 134:
        raise ValueError("Unexpected cohort or duplicate expression profile")
    audit = dict(series="GSE7390", PMID=17545524, platform="GPL96",
                 expression="GEO Series Matrix, MAS5 target 600, unchanged",
                 matrix=BASE+MATRIX, dictionary=BASE+DICTIONARY,
                 sha256=FILE_HASH, source_samples=n, source_probes=p,
                 unique_accessions=len(set(accessions)), unique_probes=len(set(names)),
                 unique_sample_names=len(set(attrs["samplename"])),
                 unique_institutional_identifiers=len(set(attrs["id"])),
                 unique_hospital_patient_pairs=len(set(patients)),
                 ambiguous_ER=int((~definite).sum()), repeated_observations=int((~unique).sum()),
                 nonfinite_entries=int((~np.isfinite(raw)).sum()), unique_profiles=profiles,
                 retained=int(keep.sum()), ER_positive=int(y.sum()), ER_negative=int(len(y)-y.sum()),
                 retained_by_hospital={site:{"ER_positive":int(y[centre==i].sum()),
                                             "ER_negative":int((y[centre==i]==0).sum())}
                                       for i,site in enumerate(CENTRES)},
                 input_sha256_float64=sha256(X.astype("<f8").tobytes()).hexdigest(),
                 label_sha256_int64=sha256(y.astype("<i8").tobytes()).hexdigest(),
                 centre_sha256_int64=sha256(centre.astype("<i8").tobytes()).hexdigest(),
                 probe_order_sha256=sha256("\n".join(names).encode()).hexdigest())
    arrays = dict(X=X, y=y, names=array_names, centre=centre)
    dest = root / "input.npz"
    if not dest.exists():
        with dest.open("xb") as stream:
            np.savez(stream, **arrays)
    with np.load(dest, allow_pickle=False) as data:
        if set(data.files) != set(arrays) or not all(
                np.array_equal(data[k], a) for k, a in arrays.items()):
            raise ValueError("Existing input.npz does not match the public source")
    summary = root / "cohort_audit.json"
    serialized = json.dumps(audit, indent=2, sort_keys=True) + "\n"
    if summary.exists() and summary.read_text(encoding="utf8") != serialized:
        raise ValueError("Existing cohort audit does not match the public source")
    if not summary.exists():
        summary.write_text(serialized, encoding="utf8")
    print(f"{dest}: {len(X)} profiles, {p} probes, {int(y.sum())} ER positive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("cohort_data"))
    root = parser.parse_args().out
    root.mkdir(parents=True, exist_ok=True)
    prepare(root)

