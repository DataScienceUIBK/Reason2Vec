#!/usr/bin/env python
"""Download and assemble the exact Reason2Vec training data.

Sources
  * ReasonEmbed's released training data (hanhainebula/reason-embed-data, folder reason-embed-data-0928, 12 files),
    used as released.
  * Our new rows (DataScience-UIBK/Reason2Vec-train): cleaned ReasonRank questions, StackExchange questions with the Wikipedia
    pages cited by their accepted answers, LeetCode "similar questions" pairs, NuminaMath technique pairs.
  * The graded-positives map (DataScience-UIBK/Reason2Vec-graded-positives).

Output (under --out, default ./data)
  reason2vec_4b/          29 training files of Reason2Vec-4B (the LeetCode file appears three times: leetcode_relfull_{a,b,c})
  reason2vec_teacher_8b/  21 training files of the Reason2Vec-8B teacher
  reason2vec_4b.files, reason2vec_teacher_8b.files
                          the files in the exact order the paper's runs loaded them (FlagEmbedding reads a folder with
                          os.listdir, whose order depends on the file system; the training scripts pass this list instead,
                          so batches are identical everywhere)
  posgrade_map.jsonl
Every file is checked against the SHA-256 of the file used in the paper's runs.

Usage: python scripts/prepare_data.py --out ./data   (HF_TOKEN is used if it is set)
"""
import argparse
import hashlib
import os
import sys

from huggingface_hub import hf_hub_download

RE_REPO, RE_REV, RE_DIR = "hanhainebula/reason-embed-data", "8dada2e649a21913df303510980ebb8ed1de541e", "reason-embed-data-0928"
REASON2VEC_REPO = "DataScience-UIBK/Reason2Vec-train"
GRADES_REPO = "DataScience-UIBK/Reason2Vec-graded-positives"

# name -> (sha256, source, path inside the source repository)
FILES = {
    # ReasonEmbed, as released (81,659 rows)
    "aops-formatted.jsonl": ("30859e1aa28ae12bd3e99a55c1806f1184d17ebc82a5e2d37f9bdf0e312f14a6", "re", None),
    "biology-formatted.jsonl": ("107770a640b872b4272c20dab6a7492d7dac2a51ea3519cbfcd9fd1242eb0da3", "re", None),
    "earth_science-formatted.jsonl": ("6eccd02473e0cf0b138c2b97ea6212622808a48374e7feffce2784971352ba99", "re", None),
    "economics-formatted.jsonl": ("65986df4853c5d8dae164c2c58568c882752937b5a221c314189d9161b0396a5", "re", None),
    "leetcode-formatted.jsonl": ("55c12e8f57ef31e29d5b21e26fa378f657aea3d17528ec28d008a28db79051af", "re", None),
    "pony-formatted.jsonl": ("f3e03b869041c112fd82a1f6995cb4de9cf269a178de2eab2bc34818e5a22548", "re", None),
    "psychology-formatted.jsonl": ("2669bc88b80811e0b8d7cac191ae069280a430b295b944496174e0261895f46e", "re", None),
    "robotics-formatted.jsonl": ("e248793590de55583292837dfb530ce814bcf8af85ef702041c38f9512cfb71b", "re", None),
    "stackoverflow-formatted.jsonl": ("bfb4e09ee3221571ecdd4274a11ef9815108afd755368a5a768e8c4076fbd085", "re", None),
    "sustainable_living-formatted.jsonl": ("d5007b103d3619886a26b058b16f6ecd2bbd1bb76ae11d5f8d69f1d5ebcd8035", "re", None),
    "theoremqa_questions-formatted.jsonl": ("f291375bc67d1eb4e6ec7f8100c4ddfbd7134016fb5ecef7ea6aea0ef6d3d71a", "re", None),
    "theoremqa_theorems-formatted.jsonl": ("8c071134125afe61f76f468ff8a190f2aa9acff986d37d613405241bade460f3", "re", None),
    # Reason2Vec-train: cleaned ReasonRank questions (4,008 rows)
    "biology_rr-formatted.jsonl": ("a2e1f81cb1d0ea0d8031e862acd806717785d4773eb39f4e531d6def284684c6", "reason2vec", "reasonrank/biology_rr-formatted.jsonl"),
    "earth_science_rr-formatted.jsonl": ("0f8c6b46fbaf2716a6f50b55d3a012a6637ff116a5c98665af9e291495fe7ee2", "reason2vec", "reasonrank/earth_science_rr-formatted.jsonl"),
    "economics_rr-formatted.jsonl": ("e610a36643151350dddef1ee53a95e06300ddc40f269e060a5e65240a12eb6d0", "reason2vec", "reasonrank/economics_rr-formatted.jsonl"),
    "robotics_rr-formatted.jsonl": ("a2de2f4247cc4bfe798798e63bfce79315bea397187b9d4171f40901e20729d6", "reason2vec", "reasonrank/robotics_rr-formatted.jsonl"),
    "stackoverflow_rr-formatted.jsonl": ("b87447845ee0333cf3feccd72109ff7cc6b4dc76fa581c26636ed879cf07aee4", "reason2vec", "reasonrank/stackoverflow_rr-formatted.jsonl"),
    "sustainable_living_rr-formatted.jsonl": ("9f304ddda828b63daaabce593a201b11b2a5de52eb1438c02b1c1dd59621369a", "reason2vec", "reasonrank/sustainable_living_rr-formatted.jsonl"),
    "theoremqa_questions_rr-formatted.jsonl": ("7d235008c5548ec03d00426fa393644ff66485f20f1995aaadbf78b21fa56efc", "reason2vec", "reasonrank/theoremqa_questions_rr-formatted.jsonl"),
    "theoremqa_theorems_rr-formatted.jsonl": ("935776ca8f756e0d3d1fb4331e2cd193248516c6534e3caea090ad6af5d823d6", "reason2vec", "reasonrank/theoremqa_theorems_rr-formatted.jsonl"),
    # Reason2Vec-train: StackExchange questions + Wikipedia pages cited by the accepted answer (2,430 rows)
    "biology_se-formatted.jsonl": ("fa838ea537bbeee40ec88c0a6ba9560ef09cf15a614edbcd466ff9d95f8c23c2", "reason2vec", "stackexchange/biology_se-formatted.jsonl"),
    "earth_science_se-formatted.jsonl": ("7ed660e46f8708c521bf29d5e1537b437536ed82c7fe27a6636abbcd30862141", "reason2vec", "stackexchange/earth_science_se-formatted.jsonl"),
    "economics_se-formatted.jsonl": ("3cc39f3eac5a2f88f1b9f65b40ea2c086ef4ccf3e3d580ebafa9e08bcf84101e", "reason2vec", "stackexchange/economics_se-formatted.jsonl"),
    "psychology_se-formatted.jsonl": ("4bf283afffa5ce7c0d34e878e0f6b47bc1718e8724e15ba45761ad9d12c5b663", "reason2vec", "stackexchange/psychology_se-formatted.jsonl"),
    "robotics_se-formatted.jsonl": ("fc2c76a33b6b407cd50bffeca00704a41089b3e91d16496dd11e7ce45e3e4a25", "reason2vec", "stackexchange/robotics_se-formatted.jsonl"),
    # Reason2Vec-train: LeetCode "similar questions" pairs (927 rows, used three times per epoch)
    "leetcode_relfull-formatted.jsonl": ("c087a808018ac34340aa7de4297d07caf6e12ffd0cf104179d772137c6631bcb", "reason2vec", "leetcode/leetcode_relfull-formatted.jsonl"),
    # Reason2Vec-train: NuminaMath problems solved with the same technique (160 rows)
    "aops_numina2-formatted.jsonl": ("a10a69f7de2d8f1c7caa0312b8e0787c3f2f2990b60ac6e9a8c16b29fe3171d0", "reason2vec", "numinamath/aops_numina2-formatted.jsonl"),
}
POSGRADE = ("posgrade_map.jsonl", "e028133cecd2ae25c4191bfaec8f98c2da731e59a9e969e35d80ed3a727f0613")

# the order in which the paper's runs loaded the files (FlagEmbedding's os.listdir order on our file system)
ORDER_4B = [
    "leetcode_relfull_a", "stackoverflow", "aops", "leetcode_relfull_c", "leetcode", "economics_rr", "biology_rr", "robotics",
    "robotics_rr", "economics", "biology_se", "aops_numina2", "earth_science", "theoremqa_theorems", "earth_science_rr",
    "sustainable_living_rr", "theoremqa_questions", "theoremqa_questions_rr", "psychology_se", "psychology",
    "sustainable_living", "stackoverflow_rr", "economics_se", "robotics_se", "biology", "theoremqa_theorems_rr",
    "leetcode_relfull_b", "earth_science_se", "pony",
]
ORDER_8B = [
    "stackoverflow", "aops", "leetcode", "economics_rr", "biology_rr", "robotics", "robotics_rr", "economics", "aops_numina2",
    "earth_science", "theoremqa_theorems", "earth_science_rr", "sustainable_living_rr", "theoremqa_questions",
    "theoremqa_questions_rr", "psychology", "sustainable_living", "stackoverflow_rr", "biology", "theoremqa_theorems_rr", "pony",
]


def sha256(path, buf=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def source_name(stem):
    """leetcode_relfull_a / _b / _c are three copies of leetcode_relfull."""
    if stem.startswith("leetcode_relfull_"):
        return "leetcode_relfull-formatted.jsonl"
    return f"{stem}-formatted.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./data")
    ap.add_argument("--skip-verify", action="store_true", help="skip the SHA-256 checks")
    ap.add_argument("--no-count", action="store_true", help="do not count the rows (reads every file once)")
    ap.add_argument("--reasonembed-dir", default=None,
                    help="an existing local copy of reason-embed-data-0928 (checked by SHA-256) instead of downloading it")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    raw = os.path.join(out, "raw")
    os.makedirs(raw, exist_ok=True)
    token = os.environ.get("HF_TOKEN")

    local = {}
    for name, (digest, src, path) in FILES.items():
        if src == "re" and args.reasonembed_dir:
            p = os.path.join(os.path.abspath(args.reasonembed_dir), name)
        elif src == "re":
            p = hf_hub_download(RE_REPO, f"{RE_DIR}/{name}", repo_type="dataset", revision=RE_REV, local_dir=raw, token=token)
        else:
            p = hf_hub_download(REASON2VEC_REPO, path, repo_type="dataset", local_dir=raw, token=token)
        if not args.skip_verify:
            got = sha256(p)
            if got != digest:
                sys.exit(f"SHA-256 mismatch for {name}: {got} != {digest}")
        local[name] = p
        print(f"ok  {name}", flush=True)
    pg = hf_hub_download(GRADES_REPO, POSGRADE[0], repo_type="dataset", local_dir=out, token=token)
    if not args.skip_verify and sha256(pg) != POSGRADE[1]:
        sys.exit("SHA-256 mismatch for posgrade_map.jsonl")
    print(f"ok  {POSGRADE[0]}", flush=True)

    for mix, order in (("reason2vec_4b", ORDER_4B), ("reason2vec_teacher_8b", ORDER_8B)):
        d = os.path.join(out, mix)
        os.makedirs(d, exist_ok=True)
        paths = []
        for stem in order:
            link = os.path.join(d, f"{stem}-formatted.jsonl")
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(local[source_name(stem)], link)
            paths.append(link)
        with open(os.path.join(out, f"{mix}.files"), "w") as fh:
            fh.write("\n".join(paths) + "\n")
        n = "?" if args.no_count else f"{sum(sum(1 for _ in open(p)) for p in paths):,}"
        print(f"{mix}: {len(paths)} files, {n} rows -> {d}", flush=True)


if __name__ == "__main__":
    main()
