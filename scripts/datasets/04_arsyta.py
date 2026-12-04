#!/usr/bin/env python3
from download import run

REVISION = "f105e66a49ee9e2a81c04dc903a20063d6e52afc"
BASE = f"https://huggingface.co/datasets/goyalkaraniit/ArSyTa/resolve/{REVISION}"

if __name__ == "__main__":
    run([
        ("ArSyTa/papers.json", 1_267_199_563, f"{BASE}/papers.json",
         "sha256:6264efa215502e3a697449fa7edda81ed72f92860cd53af9b6efd462238a3bf1"),
        ("ArSyTa/contexts.json", 18_500_309_751, f"{BASE}/contexts.json",
         "sha256:0c2c4b81fc7590b4f73d32fcefe8ca723ce4bbb489738aa88d3bb76080545693"),
        ("ArSyTa/train.json", 808_368_281, f"{BASE}/train.json",
         "sha256:1ed6599dab9a6e3aeeb5829f9d91a5105884ac657f0e18556ce4df0f47026855"),
        ("ArSyTa/val.json", 12_534_710, f"{BASE}/val.json",
         "sha256:8638347c1dfda6a2505332278abf7bfa32218d5a095f38b8dd19961abc717d53"),
        ("ArSyTa/test.json", 12_531_748, f"{BASE}/test.json",
         "sha256:c8aef91a0a7b5f2c0695deb3783c200bfbe6f74c07c369ede509b559e6c5c604"),
    ])
