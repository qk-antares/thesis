#!/usr/bin/env python3
"""Read back the five standard datasets and check them against the pre-conversion audit."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from download import DATA


# Papers, earlier edges, same-year non-self edges, later edges, self-loops.
BASELINES = {
    "ogbn-arxiv": (169343, 1016324, 129016, 20903, 0),
    "citeomatic-dblp": (50227, 202039, 8858, 978, 149),
    "citeomatic-pubmed": (47347, 938314, 34875, 2278, 17),
    "hatten-fulltextpeerread": (4837, 10605, 1995, 96, 0),
    "hatten-acl-200": (19776, 40403, 1839, 26, 19),
}
POSITIONS = {"hatten-acl-200": ("ACL-200", 63768), "hatten-fulltextpeerread": ("FullTextPeerRead", 16669)}


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root, folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    dataset = folder.name
    stats = manifest["stats"]
    n, earlier, same, later, loops = BASELINES[dataset]
    require(manifest["dataset_id"] == dataset and manifest["schema_version"] == "1.0", "Wrong dataset/version")
    years = {}
    quality = Counter()
    labels = set()
    previous = None
    for row in rows(folder / "papers.jsonl"):
        pid, year = row["paper_id"], row["year"]
        key = (year, pid)
        require(type(year) is int and isinstance(pid, str) and pid not in years and
                (previous is None or previous < key), f"Invalid or unordered paper: {key}")
        require(isinstance(row["title"], str) and isinstance(row["abstract"], str), f"Invalid text: {pid}")
        status = row["text_status"]
        require(status in {"suspect", "unchecked", "verified", "repaired"}, f"Invalid status: {pid}")
        if status == "verified":
            require(row.get("text_checked_fields") == ["title", "abstract"], f"Incomplete verification: {pid}")
        if status in {"suspect", "repaired"}:
            require(row.get("text_note"), f"Missing text note: {pid}")
        years[pid] = year
        previous = key
        quality[status] += 1
        labels.add(row["topic_id"])
    require(len(years) == n == stats["papers"] and quality == stats["text_status"], "Node totals mismatch")
    require(labels == (set(map(str, range(40))) if dataset == "ogbn-arxiv" else {None}), "Invalid topics")

    links = defaultdict(set)
    counts = Counter()
    previous = None
    for row in rows(folder / "citations.jsonl"):
        a, b, year = row["citing_id"], row["cited_id"], row["year"]
        key = year, a, b
        require(a != b and years[b] <= year == years[a] and (previous is None or previous < key),
                f"Invalid, duplicate, or unordered edge: {key}")
        previous = key
        counts["same" if years[b] == year else "earlier"] += 1
        links[a].add(b)
    expected = dict(earlier=earlier, same=same, later=later, self=loops)
    require(counts["earlier"] == earlier and counts["same"] == same and stats["edges_by_time"] == expected
            and stats["citations"] == earlier + same and len(links) == stats["citing_papers"], "Edge totals mismatch")
    if dataset not in POSITIONS:
        require(not (folder / "contexts.jsonl").exists() and not (folder / "global_queries.jsonl").exists(),
                "Unexpected recommendation tables")
        return

    subset, total = POSITIONS[dataset]
    original_path = root / "hatten" / subset / "contexts.json"
    original = json.loads(original_path.read_text(encoding="utf-8"))
    require(len(original) == total == stats["raw_contexts"], "Wrong original position count")
    previous = None
    targets = defaultdict(set)
    positions = 0
    for row in rows(folder / "contexts.jsonl"):
        cid, a = row["context_id"], row["citing_id"]
        src = original.pop(cid)
        b = src["refid"]
        key = years[a], a, cid
        require(row["target_ids"] == [b] and a == src["citing_id"] and b in links[a] and
                (previous is None or previous < key), f"Wrong context endpoints/order: {cid}")
        previous = key
        expected_text = src["masked_text"].replace("TARGETCIT", "[ref]").replace("OTHERCIT", "[other_ref]")
        require(row["masked_text"] == expected_text and row["raw_text"] == src.get("citation_context"),
                f"Wrong context text: {cid}")
        targets[a].add(b)
        positions += 1
    require(positions == stats["contexts"] and targets == links, "Position to edge mismatch")
    for row in original.values():
        a, b = row["citing_id"], row["refid"]
        require(a == b or years[b] > years[a], f"Missing eligible position: {a} -> {b}")

    queries = rows(folder / "global_queries.jsonl")
    for pid, query in zip(sorted(links, key=lambda p: (years[p], p)), queries, strict=True):
        require(query == dict(citing_id=pid, target_ids=sorted(links[pid])), f"Wrong global targets: {pid}")
    require(len(links) == stats["global_queries"], "Wrong global query count")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    output = args.output_root or args.data_root / "standard/v1"
    for dataset in BASELINES:
        verify(args.data_root, output / dataset)
        print(f"{dataset}: OK", flush=True)
