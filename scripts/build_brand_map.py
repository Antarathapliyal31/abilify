"""Regenerate data/brand_names.json from RxNorm (National Library of Medicine).

Run once on a machine with internet access:
    python scripts/build_brand_map.py

For every generic drug named in the Abilify label interaction table and FDA's
CYP class table, it asks RxNorm for the drug's brand names (term type BN) and
merges them with the existing hand-curated seed list (nothing is removed).
RxNav API docs: https://lhncbc.nlm.nih.gov/RxNav/APIs/
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
API = "https://rxnav.nlm.nih.gov/REST"


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=20) as r:
        return json.load(r)


def rxcui_for(generic: str) -> str | None:
    data = _get(f"{API}/rxcui.json?name={urllib.parse.quote(generic)}&search=2")
    ids = (data.get("idGroup") or {}).get("rxnormId") or []
    return ids[0] if ids else None


def brands_for(rxcui: str) -> list[str]:
    data = _get(f"{API}/rxcui/{rxcui}/related.json?tty=BN")
    group = data.get("relatedGroup") or (data.get("rxnormdata") or {}).get("relatedGroup") or {}
    names = []
    for cg in group.get("conceptGroup") or []:
        for c in cg.get("conceptProperties") or []:
            names.append(c["name"].lower())
    return sorted(set(names))


def generics_from_tables() -> list[str]:
    label = json.loads((DATA / "abilify_label_interactions.json").read_text())
    fda = json.loads((DATA / "fda_cyp_classes.json").read_text())
    names = set()
    for row in label["dose_table"]["rows"]:
        names.update(row["named_drugs"])
    for key in ("no_abilify_adjustment", "no_adjustment_of_other_drug"):
        names.update(label[key]["drugs"])
    for item in label["other_interactions"]:
        names.update(item["drugs"])
    for drugs in fda["classes"].values():
        names.update(d for d in drugs if " and " not in d and "(" not in d)  # skip combination products
    return sorted(names)


def main() -> int:
    path = DATA / "brand_names.json"
    current = json.loads(path.read_text())
    mapping = current["generic_to_brands"]
    for generic in generics_from_tables():
        try:
            rxcui = rxcui_for(generic)
            found = brands_for(rxcui) if rxcui else []
        except Exception as e:  # keep going; report at the end
            print(f"  ! {generic}: {e}", file=sys.stderr)
            continue
        merged = sorted(set(mapping.get(generic, [])) | set(found))
        if merged:
            mapping[generic] = merged
        print(f"{generic:<22} rxcui={rxcui or '-':<8} brands={', '.join(found) or '-'}")
        time.sleep(0.1)  # be polite to the public API
    current["source"] = ("RxNorm brand names (term type BN) via RxNav, merged with a hand-curated seed list; "
                         "regenerate with: python scripts/build_brand_map.py")
    path.write_text(json.dumps(current, indent=2) + "\n")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
