"""FlagEmbedding's BRIGHT evaluation on a fixed revision of xlangai/BRIGHT.

BRIGHT's relevance labels were revised on the Hub in November 2026 (biology, earth_science, robotics and stackoverflow).
Every number in the Reason2Vec paper uses revision 3066d29 (March 2025), the last revision before these changes, which this
wrapper loads by default. Set BRIGHT_REVISION=main to evaluate on the latest labels instead.

Usage: python run_bright_eval.py <FlagEmbedding.evaluation.bright arguments>   (see scripts/eval_bright.sh)
"""
import os
import runpy
import sys

import datasets

PAPER_REVISION = "3066d29c9651a576c8aba4832d249807b181ecae"
REVISION = os.environ.get("BRIGHT_REVISION") or PAPER_REVISION

_load_dataset = datasets.load_dataset


def load_dataset(path, *args, **kwargs):
    if str(path).lower() == "xlangai/bright":
        kwargs.setdefault("revision", REVISION)
    return _load_dataset(path, *args, **kwargs)


datasets.load_dataset = load_dataset

if __name__ == "__main__":
    print(f"[run_bright_eval] xlangai/BRIGHT revision: {REVISION}", flush=True)
    sys.argv[0] = "FlagEmbedding.evaluation.bright"
    runpy.run_module("FlagEmbedding.evaluation.bright", run_name="__main__", alter_sys=True)
