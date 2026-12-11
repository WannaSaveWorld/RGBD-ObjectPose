"""Replay a gated YOLO fallback on independently scored LM-O target predictions."""
import argparse
import json
from pathlib import Path

from .compare_bop import target_key, file_hash


def replay(primary, fallback):
    if (primary["target_manifest_sha256"] != fallback["target_manifest_sha256"] or
            primary["registration_method"] != fallback["registration_method"]):
        raise ValueError("fallback comparison needs the same target manifest and pose registrar")
    primary_rows = {target_key(row): row for row in primary["frames"]}
    fallback_rows = {target_key(row): row for row in fallback["frames"]}
    if set(primary_rows) != set(fallback_rows):
        raise ValueError("fallback frame keys differ from primary frame keys")
    rows = []
    for key, primary_row in primary_rows.items():
        selection = primary_row
        source = "primary"
        if "reranked_gated" not in primary_row["poses"] and "reranked_gated" in fallback_rows[key]["poses"]:
            selection = fallback_rows[key]
            source = "yolo_fallback"
        rows.append({**selection, "source": source if "reranked_gated" in selection["poses"] else None})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("fallback", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    primary = json.loads(args.primary.read_text(encoding="utf-8"))
    fallback = json.loads(args.fallback.read_text(encoding="utf-8"))
    rows = replay(primary, fallback)
    source_counts = {}
    for row in rows:
        source = row["source"]
        if source is not None:
            summary = source_counts.setdefault(source, {"returned": 0, "successful": 0})
            summary["returned"] += 1
            summary["successful"] += row["poses"]["reranked_gated"]["success_at_0.1d"]
    result = {"protocol": "replay of fixed top-class predictions using gated fallback",
              "primary_sha256": file_hash(args.primary), "fallback_sha256": file_hash(args.fallback),
              "target_manifest_sha256": primary["target_manifest_sha256"],
              "registration_method": primary["registration_method"],
              "primary_depth_threshold": primary["minimum_depth_support"],
              "fallback_depth_threshold": fallback["minimum_depth_support"],
              "sources": source_counts, "frames": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(source_counts)


if __name__ == "__main__":
    main()
