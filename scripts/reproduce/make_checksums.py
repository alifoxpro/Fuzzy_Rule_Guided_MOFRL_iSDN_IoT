"""Write experiments/CHECKSUMS.sha256: SHA-256 of every result, split and
model file under experiments/ (json, npz, pt), so that a reader can confirm
that the files behind the manuscript are the released ones.

    python scripts/reproduce/make_checksums.py            # write
    python scripts/reproduce/make_checksums.py --check    # verify
"""
import hashlib, sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2] / "experiments"
OUT = EXP / "CHECKSUMS.sha256"
EXT = {".json", ".npz", ".pt"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def files():
    return sorted(p for p in EXP.rglob("*") if p.is_file() and p.suffix in EXT and "_smoke" not in str(p))


if "--check" in sys.argv:
    bad = 0
    for line in OUT.read_text(encoding="utf-8").splitlines():
        h, rel = line.split("  ", 1)
        p = EXP / rel
        if not p.exists() or sha(p) != h:
            print("MISMATCH", rel); bad += 1
    print("all files match" if not bad else f"{bad} file(s) differ"); sys.exit(1 if bad else 0)
lines = [f"{sha(p)}  {p.relative_to(EXP).as_posix()}" for p in files()]
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {len(lines)} checksums to {OUT}")
