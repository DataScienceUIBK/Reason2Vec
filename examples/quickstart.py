"""Encode a query and documents with Reason2Vec-4B (plain transformers; one vector per text, cosine score).

Queries take an instruction: 'Instruct: {task}\nQuery: {query}'. Documents are encoded as they are.
The vector is the L2-normalised hidden state of the last token (the tokenizer appends <|endoftext|>), left padding.
"""
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MODEL = "DataScience-UIBK/Reason2Vec-4B"
tok = AutoTokenizer.from_pretrained(MODEL)
tok.padding_side = "left"
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.bfloat16).eval()
if torch.cuda.is_available():
    model = model.cuda()


@torch.no_grad()
def encode(texts, max_length=8192):
    batch = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(model.device)
    h = model(**batch).last_hidden_state
    return F.normalize(h[:, -1].float(), dim=-1)        # left padding: the last position is the final token


task = "Given a Biology post, retrieve relevant passages that help answer the post."
query = "Why do onions make us cry but garlic doesn't, even though both are alliums?"
docs = [
    "Cutting an onion breaks its cells and releases alliinase, which turns sulfoxides into sulfenic acids; lachrymatory-"
    "factor synthase then converts them into syn-propanethial-S-oxide, a volatile gas that stimulates the eye's nerves.",
    "Garlic contains alliin, which alliinase converts into allicin, the compound responsible for garlic's smell.",
    "Onions are a cool-season crop and are usually planted from sets in early spring.",
]
q = encode([f"Instruct: {task}\nQuery: {query}"])
d = encode(docs)
for score, text in sorted(zip((q @ d.T)[0].tolist(), docs), reverse=True):
    print(f"{score:.3f}  {text[:90]}")
