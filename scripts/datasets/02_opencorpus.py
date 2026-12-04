#!/usr/bin/env python3
from download import CITEOMATIC, run


if __name__ == "__main__":
    run([
        ("citeomatic/OpenCorpus/corpus.json", 25_781_226_435, f"{CITEOMATIC}/open_corpus/corpus.json"),
    ])
