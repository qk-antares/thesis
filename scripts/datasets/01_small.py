#!/usr/bin/env python3
from download import CITEOMATIC, drive, run


if __name__ == "__main__":
    run([
        ("ogbn-arxiv/arxiv.zip", 83_058_288, "https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"),
        ("ogbn-arxiv/titleabs.tsv.gz", 70_213_527, "https://snap.stanford.edu/ogb/data/misc/ogbn_arxiv/titleabs.tsv.gz"),
        ("citeomatic/dblp/corpus.json", 135_773_340, f"{CITEOMATIC}/comparison/dblp/corpus.json"),
        ("citeomatic/pubmed/corpus.json", 167_815_814, f"{CITEOMATIC}/comparison/pubmed/corpus.json"),
        ("hatten/FullTextPeerRead/papers.json", 5_717_118, drive("1uHBTkB-sm7BI_EaOl4nGKqQW9P1ifOD6")),
        ("hatten/FullTextPeerRead/contexts.json", 8_667_690, drive("16P2syKz_8E_QxLuRZN1OXtURZxoZGZ0C")),
        ("hatten/FullTextPeerRead/train.json", 746_173, drive("1acviNPVvcMYzLCMzd9NnJViUCUf3XC8Y")),
        ("hatten/FullTextPeerRead/val.json", 39_186, drive("1wKadG1ngfAJ3_C08dkapmKax7boo-aIH")),
        ("hatten/FullTextPeerRead/test.json", 547_534, drive("159fu6NF-ZCsIBRcIMcZv_JkSmV-fhCCA")),
        ("hatten/ACL-200/papers.json", 48_321_073, drive("1wd0MZIwb2KEFexHsp3DYbJG8Ie8gaPir")),
        ("hatten/ACL-200/contexts.json", 147_600_030, drive("1z-MV96EI-UaHwmvj9U2rTpUe73oXBkuG")),
        ("hatten/ACL-200/train.json", 2_096_914, drive("10lwyBAodwsEYFeY72-tYlEfyBqaIgV1l")),
        ("hatten/ACL-200/val.json", 647_289, drive("1_hywO8rDCthQrTCLikmbyn0ITKFguKwj")),
        ("hatten/ACL-200/test.json", 661_365, drive("15_F6yr0k9MVrngbZQBDA0YHT2VjjAn1C")),
    ])
