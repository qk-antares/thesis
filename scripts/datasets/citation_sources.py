"""Readers for the five downloaded citation corpora. All IDs remain strings."""
import csv
import gzip
import io
import json
import re
import tarfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath


@dataclass
class Corpus:
    time_source: str
    inputs: list = field(default_factory=list)
    papers: dict = field(default_factory=dict)
    references: dict = field(default_factory=lambda: defaultdict(set))
    raw_references: int = 0
    contexts: dict | None = None
    labels: dict = field(default_factory=dict)
    audit: dict = field(default_factory=dict)

    def add_paper(self, pid, title, abstract, year, topic=None):
        if not isinstance(pid, str) or not pid or pid in self.papers:
            raise ValueError(f"Invalid or duplicate paper ID: {pid!r}")
        if not re.fullmatch(r"(?:19|20)\d{2}(?:\.0+)?", str(year)):
            raise ValueError(f"Invalid year for {pid}: {year!r}")
        if not all(isinstance(s, str) for s in (title, abstract)):
            raise ValueError(f"Expected text for {pid}")
        paper = dict(paper_id=pid, title=title, abstract=abstract, year=int(float(year)),
                     topic_id=topic, text_status="unchecked")
        mark_text_problems(paper)
        self.papers[pid] = paper

    def cite(self, source, target):
        self.raw_references += 1
        self.references[source].add(target)


def mark_text_problems(paper):
    problems = []
    for key in ("title", "abstract"):
        value = paper[key].strip()
        if not any(ch.isalpha() for ch in value):
            problems.append(f"{key}: empty or without letters")
        elif key == "abstract" and ("@" in value and len(value.split()) < 8):
            problems.append("abstract: possible contact information")
        elif key == "abstract" and len(value.split()) < 5:
            problems.append("abstract: fewer than five words")
    if problems:
        paper.update(text_status="suspect", text_note="; ".join(problems))


def load_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def citeomatic(root, subset):
    path = root / "citeomatic" / subset / "corpus.json"
    data = Corpus("corpus.json: year", [path])
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            pid = row["id"]
            data.add_paper(pid, row["title_raw"], row["abstract_raw"], row["year"])
            for target in row["out_citations"]:
                data.cite(pid, target)
    return data


def csv_rows(archive, name):
    with archive.open("arxiv/" + name + ".csv.gz") as member:
        with gzip.open(member, "rt", encoding="utf-8", newline="") as stream:
            yield from csv.reader(stream)


def ogb(root):
    folder = root / "ogbn-arxiv"
    graph, texts = folder / "arxiv.zip", folder / "titleabs.tsv.gz"
    data = Corpus("arxiv.zip: raw/node_year.csv.gz", [graph, texts])
    with zipfile.ZipFile(graph) as archive:
        mapping = csv_rows(archive, "mapping/nodeidx2paperid")
        next(mapping)
        ids = []
        for index, pid in mapping:
            if int(index) != len(ids):
                raise ValueError(f"Unexpected OGB node index: {index}")
            ids.append(pid)
        topics = csv_rows(archive, "mapping/labelidx2arxivcategeory")
        next(topics)
        data.labels = dict(topics)
        years = csv_rows(archive, "raw/node_year")
        labels = csv_rows(archive, "raw/node-label")
        nodes = {}
        for pid, (year,), (label,) in zip(ids, years, labels, strict=True):
            if pid in nodes or label not in data.labels:
                raise ValueError(f"Duplicate MAG ID or unknown topic: {pid}, {label}")
            nodes[pid] = year, label
        with tarfile.open(texts, "r:gz") as bundle:
            with io.TextIOWrapper(bundle.extractfile("titleabs.tsv"), encoding="utf-8") as stream:
                for line in stream:
                    pid, title, abstract = line.rstrip("\r\n").split("\t", 2)
                    if pid in nodes:
                        data.add_paper(pid, title, abstract, *nodes[pid])
        if data.papers.keys() != nodes.keys():
            raise ValueError("Incomplete OGB title/abstract join")
        for source, target in csv_rows(archive, "raw/edge"):
            a, b = int(source), int(target)
            if min(a, b) < 0:
                raise ValueError(f"Negative OGB index: {a}, {b}")
            data.cite(ids[a], ids[b])
    return data


def acl_year(pid):
    match = re.fullmatch(r"[A-Z](\d{2})-[\d-]+", pid)
    if not match:
        raise ValueError(f"Unknown legacy ACL ID: {pid}")
    yy = int(match[1])
    return (1900 if yy >= 70 else 2000) + yy


def acl_articles(bundle, prefixes):
    """Yield legacy Anthology IDs and XML records from the relevant collections."""
    for member in bundle:
        path = PurePosixPath(member.name)
        if path.parts[-3:-1] != ("data", "xml") or path.suffix != ".xml" or path.stem not in prefixes:
            continue
        root = ET.parse(bundle.extractfile(member)).getroot()
        collection = root.attrib["id"]
        for volume in root.findall("volume"):
            v = int(volume.attrib["id"])
            # Width conventions from acl_anthology.utils.ids.build_id for pre-2020 IDs.
            short_numbers = collection.startswith("W") or collection == "C69" or (collection == "D19" and v >= 5)
            for article in volume.findall("paper"):
                i = int(article.attrib["id"])
                suffix = f"{v:02d}{i:02d}" if short_numbers else f"{v}{i:03d}"
                yield f"{collection}-{suffix}", article


def check_acl_metadata(data, archive):
    data.inputs.append(archive)
    prefixes = {pid[:3] for pid in data.papers}
    matched = set()
    counts = Counter()
    changes = Counter()
    with tarfile.open(archive, "r|gz") as bundle:
        revision = bundle.pax_headers.get("comment")
        for pid, article in acl_articles(bundle, prefixes):
            if pid not in data.papers:
                continue
            if pid in matched:
                raise ValueError(f"Duplicate official record: {pid}")
            matched.add(pid)
            paper = data.papers[pid]
            checked, changed = [], []
            for key in ("title", "abstract"):
                node = article.find(key)
                value = " ".join("".join(node.itertext()).split()) if node is not None else ""
                if value:
                    checked.append(key)
                    if value != " ".join(paper[key].split()):
                        paper[key] = value
                        changed.append(key)
            if not checked:
                continue
            paper["text_checked_fields"] = checked
            counts["both_fields" if len(checked) == 2 else "one_field"] += 1
            paper.pop("text_note", None)
            paper["text_status"] = "verified" if len(checked) == 2 else "unchecked"
            if changed:
                changes["+".join(changed)] += 1
                paper["text_status"] = "repaired"
            mark_text_problems(paper)
            if changed:
                notes = [paper["text_note"]] if "text_note" in paper else []
                notes.append(f"Updated {', '.join(changed)} from https://aclanthology.org/{pid}/")
                paper["text_note"] = "; ".join(notes)
    data.audit["acl_metadata"] = dict(revision=revision, matched_ids=len(matched),
                                      unmatched_ids=len(data.papers) - len(matched),
                                      papers_with_edits=sum(changes.values()), edits_by_fields=dict(changes), **counts)


def hatten(root, subset):
    folder = root / "hatten" / subset
    papers, contexts = folder / "papers.json", folder / "contexts.json"
    acl = subset == "ACL-200"
    data = Corpus("ACL Anthology ID: year" if acl else "papers.json: year", [papers, contexts])
    for pid, row in load_json(papers).items():
        if row.get("id", pid) != pid:
            raise ValueError(f"Conflicting paper ID: {pid}")
        year = acl_year(pid) if acl else row["year"]
        data.add_paper(pid, row["title"], row["abstract"], year)
    if acl:
        archive = root / "metadata/acl-anthology/anthology.tar.gz"
        if archive.is_file():
            check_acl_metadata(data, archive)
    data.contexts = {}
    for cid, row in load_json(contexts).items():
        source, target, masked = row["citing_id"], row["refid"], row["masked_text"]
        if row.get("context_id", cid) != cid or masked.count("TARGETCIT") != 1:
            raise ValueError(f"Invalid context or marker: {cid}")
        raw = row["citation_context"] if acl else None
        data.contexts[cid] = dict(context_id=cid, citing_id=source, target_ids=[target],
                                  masked_text=masked.replace("TARGETCIT", "[ref]").replace("OTHERCIT", "[other_ref]"),
                                  raw_text=raw)
        data.cite(source, target)
    split_paths = [folder / (name + ".json") for name in ("train", "val", "test")]
    if all(path.is_file() for path in split_paths):
        covered = set()
        sizes = {}
        for path in split_paths:
            keys = {row["context_id"] for row in load_json(path)}
            if not keys <= data.contexts.keys():
                raise ValueError(f"Unknown position in {path}")
            covered.update(keys)
            sizes[path.stem] = len(keys)
        data.audit["official_positions"] = dict(by_split=sizes, union=len(covered),
                                                outside=len(data.contexts) - len(covered))
        data.inputs.extend(split_paths)
    return data
