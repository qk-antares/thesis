#!/usr/bin/env python3
from download import run

# The authors distribute the Zenodo archive as three byte ranges on Hugging Face.
REVISION = "721d5e66edd3989850a24e5fbc94f5440e8387a1"
BASE = f"https://huggingface.co/datasets/ines-besrour/unarxive_2024/resolve/{REVISION}"
PARTS = [
    (f"{BASE}/unarXive_2024.tar.gz.part_aa", 39_845_888_000),
    (f"{BASE}/unarXive_2024.tar.gz.part_ab", 39_845_888_000),
    (f"{BASE}/unarXive_2024.tar.gz.part_ac", 25_174_606_152),
]

if __name__ == "__main__":
    # Published checksum: https://zenodo.org/records/17431595
    run([
        ("unarXive-2024/unarXive_2024.tar.gz", 104_866_382_152, PARTS,
         "md5:e77c26b6e1ab378526cb1644c77a3573"),
    ])
