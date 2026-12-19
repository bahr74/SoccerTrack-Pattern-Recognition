"""Member 3 demonstration: summarise a saved tracking run and re-verify its artifacts (no experiments run).

  python demos/phase3/member3.py --run outputs/phase3/member3/<run_id>

Reads results.json / manifest.json, recomputes the SHA-256 of every saved Track table, re-checks the
canonical Track contract and prints the comparison table and the pre-registered selection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="a run directory written by scripts/phase3/run_tracking.py")
    args = p.parse_args(argv)
    import pandas as pd
    from soccertrack import contracts
    from soccertrack.phase3.tracking import sha256_file

    run = Path(args.run)
    results = json.loads((run / "results.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for rid, r in results.items():
        path = run / r["tracks_csv"]
        ok_hash = sha256_file(path) == r["tracks_sha256"]
        contracts.read_table(path, "tracks")  # raises if the canonical contract is violated
        m = r["metrics"]
        rows.append({"run": rid, "HOTA": round(m["hota"], 4), "AssA": round(m["assa"], 4), "IDF1": round(m["idf1"], 4),
                     "MOTA": round(m["mota"], 4), "IDSW": m["idsw"], "Frag": m["frag"], "IDs": m["pred_ids"],
                     "hash_ok": ok_hash})
    print(pd.DataFrame(rows).to_string(index=False))
    print("selection:", json.dumps(manifest["selection"], indent=1))
    print("frames:", manifest["frame_indices"][0], "..", manifest["frame_indices"][-1],
          f"({len(manifest['frame_indices'])} consecutive updates per run)")
    if not all(r["hash_ok"] for r in rows):
        print("WARNING: at least one Track table changed since the run")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
