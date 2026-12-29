"""Token sets used by the Reason2Vec teacher's late-interaction (MaxSim) score.

query token set   = real, non-special tokens after the first "Query:" marker of 'Instruct: {task}\nQuery: {text}',
                    plus the final position
passage token set = all real, non-special tokens, plus the final position
The final position is the <|endoftext|> token that the tokenizer appends (the dense pooling token).
"""
import torch

QUERY_MARKER_TEXT = "Query:"


def special_table(tokenizer, V, device=None):
    """(V,) bool: special tokens, every added token, and ids >= len(tokenizer). These never enter a token set."""
    tab = torch.zeros(V, dtype=torch.bool)
    ids = set(int(i) for i in (tokenizer.all_special_ids or []))
    for i in getattr(tokenizer, "added_tokens_decoder", {}).keys():
        ids.add(int(i))
    for i in ids:
        if 0 <= i < V:
            tab[i] = True
    n = len(tokenizer)
    if n < V:
        tab[n:] = True
    return tab.to(device) if device is not None else tab


def query_marker_ids(tokenizer):
    ids = tokenizer(QUERY_MARKER_TEXT, add_special_tokens=False)["input_ids"]
    assert len(ids) == 2, f"expected '{QUERY_MARKER_TEXT}' to be two tokens, got {ids}"
    return int(ids[0]), int(ids[1])


def content_mask_ids(input_ids, attention_mask, special_tab, marker=None):
    """(B, L) bool. Passages (marker None): real non-special tokens. Queries: only the positions after the first
    (marker[0], marker[1]) pair; a row without the pair keeps all real non-special tokens (counted in the second output)."""
    am = attention_mask.bool()
    ids = input_ids.long()
    real = am & ~special_tab.to(ids.device)[ids.clamp(0, special_tab.numel() - 1)]
    if marker is None:
        return real, 0
    L = ids.size(1)
    hit = (ids[:, :-1] == marker[0]) & (ids[:, 1:] == marker[1]) & am[:, :-1] & am[:, 1:]
    has = hit.any(dim=1)
    first = hit.int().argmax(dim=1)
    start = torch.where(has, first + 2, torch.zeros_like(first))
    pos = torch.arange(L, device=ids.device).view(1, -1)
    return real & (pos >= start.view(-1, 1)), int((~has).sum())


def last_position(attention_mask):
    """(B,) index of the highest attended position (works for left and right padding)."""
    L = attention_mask.size(1)
    pos = torch.arange(1, L + 1, device=attention_mask.device).view(1, -1)
    return (attention_mask.long() * pos).argmax(dim=1)


def token_mask(input_ids, attention_mask, special_tab, marker=None):
    """(B, L) bool token set (marker None = passage side) and the number of query rows without the marker."""
    m, nomark = content_mask_ids(input_ids, attention_mask, special_tab, marker)
    m = m.clone()
    m[torch.arange(m.size(0), device=m.device), last_position(attention_mask)] = True
    return m, nomark
