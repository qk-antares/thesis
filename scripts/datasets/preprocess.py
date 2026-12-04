#!/usr/bin/env python3
"""Build the standard thesis datasets from the original downloads (Python 3.11+)."""
import argparse
import filecmp
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

from citation_sources import citeomatic, hatten, ogb
from download import DATA


DATASETS = ("ogbn-arxiv", "citeomatic-dblp", "citeomatic-pubmed", "hatten-fulltextpeerread", "hatten-acl-200")
HATTEN = {"hatten-fulltextpeerread": "FullTextPeerRead", "hatten-acl-200": "ACL-200"}


def write_rows(path, records):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relation(papers, source, target):
    if source not in papers or target not in papers:
        raise ValueError(f"Unresolved citation endpoint: {source} -> {target}")
    if source == target:
        return "self"
    a, b = papers[source]["year"], papers[target]["year"]
    if b == a:
        return "same"
    return "earlier" if b < a else "later"


def build(dataset, root, out):
    if dataset == "ogbn-arxiv":
        data = ogb(root)
    elif dataset in HATTEN:
        data = hatten(root, HATTEN[dataset])
    else:
        data = citeomatic(root, dataset.removeprefix("citeomatic-"))

    papers = data.papers
    ids = sorted(papers, key=lambda pid: (papers[pid]["year"], pid))
    write_rows(out / "papers.jsonl", (papers[pid] for pid in ids))
    counts = dict.fromkeys(("earlier", "same", "later", "self"), 0)
    raw_sources = len(data.references)
    # Count distinct raw pairs first, then discard the same pairs from all task tables.
    for source, targets in data.references.items():
        for target in tuple(targets):
            kind = relation(papers, source, target)
            counts[kind] += 1
            if kind in ("later", "self"):
                targets.remove(target)
    sources = [pid for pid in ids if data.references.get(pid)]
    write_rows(out / "citations.jsonl",
               (dict(citing_id=pid, cited_id=t, year=papers[pid]["year"])
                for pid in sources for t in sorted(data.references[pid])))
    year_counts = Counter(p["year"] for p in papers.values())
    stats = dict(papers=len(papers), papers_with_year=sum(year_counts.values()),
                 papers_by_year=dict(sorted(year_counts.items())), unresolved_endpoints=0,
                 raw_reference_records=data.raw_references, raw_unique_edges=sum(counts.values()),
                 raw_citing_papers=raw_sources, edges_by_time=counts,
                 citations=counts["earlier"] + counts["same"], citing_papers=len(sources),
                 text_status=dict(sorted(Counter(p["text_status"] for p in papers.values()).items())),
                 contexts=0, global_queries=0, **data.audit)
    tasks = ["link_prediction"]
    if data.labels:
        tasks.append("topic_classification")
    if data.contexts is not None:
        tasks.extend(["local_recommendation", "global_recommendation"])
        positions = []
        by_time = dict.fromkeys(counts, 0)
        for row in data.contexts.values():
            source = row["citing_id"]
            target, = row["target_ids"]  # Both HAtten sources resolve one target per position.
            kind = relation(papers, source, target)
            by_time[kind] += 1
            if target in data.references[source]:
                positions.append(row)
        positions.sort(key=lambda r: (papers[r["citing_id"]]["year"], r["citing_id"], r["context_id"]))
        write_rows(out / "contexts.jsonl", positions)
        write_rows(out / "global_queries.jsonl",
                   (dict(citing_id=pid, target_ids=sorted(data.references[pid])) for pid in sources))
        stats.update(raw_contexts=len(data.contexts), contexts_by_time=by_time,
                     contexts=len(positions), global_queries=len(sources))
    manifest = dict(schema_version="1.0", dataset_id=dataset, tasks=tasks, time_unit="year",
                    time_source=data.time_source, query_scope="all_contexts" if data.contexts is not None else None,
                    topic_labels=data.labels, target_scope="resolved_in_corpus_citations" if data.contexts is not None else None,
                    inputs=[dict(path=str(p.relative_to(root)), sha256=sha256(p)) for p in data.inputs],
                    stats=stats)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def publish(stage, destination):
    # Rename only complete, nonempty directories. A concurrent identical publisher is harmless.
    try:
        stage.rename(destination)
    except OSError:
        if not destination.is_dir():
            raise
        names = {p.name for p in stage.iterdir()}
        if names != {p.name for p in destination.iterdir()} or not all(
                filecmp.cmp(stage / name, destination / name, shallow=False) for name in names):
            raise FileExistsError(f"Different output already exists: {destination}; choose a fresh --output-root")
        return "identical"
    return "created"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--output-root", type=Path, help="Default: DATA_ROOT/standard/v1")
    parser.add_argument("--dataset", choices=DATASETS, action="append", help="Repeatable; default: all five")
    args = parser.parse_args()
    root = args.data_root.resolve()
    output = args.output_root or root / "standard/v1"
    output.mkdir(parents=True, exist_ok=True)
    for dataset in dict.fromkeys(args.dataset or DATASETS):
        with tempfile.TemporaryDirectory(dir=output, prefix=f".{dataset}-") as temp:
            stage = Path(temp) / dataset
            stage.mkdir()
            stats = build(dataset, root, stage)
            status = publish(stage, output / dataset)
            print(f"{dataset} ({status}): {stats['papers']:,} papers, {stats['citations']:,} edges, "
                  f"{stats['contexts']:,} positions, {stats['global_queries']:,} global queries", flush=True)


if __name__ == "__main__":
    main()
