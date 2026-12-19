#!/usr/bin/env python3
"""Compare `det_vectors.py probe` results of two or more hosts.

usage: det_compare.py <label>=<probe.json> <label>=<probe.json> ...

For each arithmetic (0 = library reductions, the default; 1 = the sealed fixed order): whether every thread
count of every host gives the same outer step bytes, the same published content ids, state digests, record
bytes and checkpoints; where they differ, how many versions differ.
"""
import json
import sys


def main(argv):
    docs = {a.split("=", 1)[0]: json.load(open(a.split("=", 1)[1])) for a in argv}
    for label, d in docs.items():
        print(f"{label}: {d['machine']} torch {d['torch']} numpy {d['numpy']} runs {sorted(d['runs'])}")
    bad_fixed = 0
    for arithmetic in ("a0", "a1"):
        rows = {(label, k): v for label, d in docs.items() for k, v in d["runs"].items() if k.startswith(arithmetic + "_")}
        name = "library reductions (default)" if arithmetic == "a0" else "fixed order (outer_arithmetic = 1)"
        print(f"== arithmetic {arithmetic[1]}: {name}; {len(rows)} runs")
        for n in sorted(next(iter(rows.values()))["outer_step"], key=int):
            distinct = {json.dumps(v["outer_step"][n], sort_keys=True) for v in rows.values()}
            s = {(k[0], k[1]): v["outer_step"][n]["step0"]["stats"]["s_stale"] for k, v in rows.items()}
            print(f"   outer step, {n} elements: {len(distinct)} distinct result(s) over all hosts and thread counts;"
                  f" distinct s_stale: {len(set(s.values()))}")
            for label in docs:
                own = {json.dumps(v["outer_step"][n], sort_keys=True) for k, v in rows.items() if k[0] == label}
                print(f"      {label} alone over its thread counts: {len(own)} distinct")
            if arithmetic == "a1" and len(distinct) != 1:
                bad_fixed += 1
        ref_key = sorted(rows)[0]
        ref = rows[ref_key]["home"]
        print(f"   home on the large-debt offers: versions {ref['summary']['versions']}, the stale cap binds in "
              f"{sorted({v['home']['versions_where_stale_cap_binds'] for v in rows.values()})} versions; problems "
              f"{sorted({str(v['home']['problem']) for v in rows.values()})}")
        for field in ("blob_cids", "digests", "record_hashes"):
            worst = 0
            for k, v in rows.items():
                worst = max(worst, sum(1 for a, b in zip(ref[field], v["home"][field]) if a != b))
            distinct = {json.dumps(v["home"][field]) for v in rows.values()}
            print(f"      {field}: {len(distinct)} distinct list(s); most versions differing from {ref_key[0]} {ref_key[1]}: {worst}")
            if arithmetic == "a1" and len(distinct) != 1:
                bad_fixed += 1
        for field in ("final_pub_sha256", "checkpoints_sha256"):
            distinct = {v["home"]["summary"][field] for v in rows.values()}
            print(f"      {field}: {len(distinct)} distinct")
            if arithmetic == "a1" and len(distinct) != 1:
                bad_fixed += 1
    print("FIXED ORDER IDENTICAL EVERYWHERE" if bad_fixed == 0 else f"FIXED ORDER DIFFERS in {bad_fixed} comparisons")
    return 1 if bad_fixed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
