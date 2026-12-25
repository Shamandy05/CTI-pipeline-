"""One language model with two heads: entities (one label per token) and relations (one per pair)."""
import torch
from torch import nn

from src import data, preprocess as pp


def load_encoder(model_cfg, cfg):
    from transformers import AutoModel
    args = {"revision": model_cfg["revision"], "cache_dir": data.storage_dir(cfg) / "hf", "dtype": torch.float32,
            "add_pooling_layer": False, "hidden_dropout_prob": cfg["training"]["dropout"]}
    try:
        return AutoModel.from_pretrained(model_cfg["name"], local_files_only=True, **args)
    except OSError:
        return AutoModel.from_pretrained(model_cfg["name"], **args)


class Extractor(nn.Module):
    def __init__(self, encoder, entity_types, relation_types, dropout):
        super().__init__()
        self.tags = pp.tag_names(entity_types)
        self.types = {t: i for i, t in enumerate(entity_types)}
        self.relations = [pp.NO_RELATION] + relation_types
        size = encoder.config.hidden_size
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.entity_head = nn.Linear(size, len(self.tags))
        self.type_embedding = nn.Embedding(len(entity_types), 32)
        # Input: subject, object and the text between them, plus both types, distance and order.
        self.relation_head = nn.Sequential(nn.Linear(3 * size + 2 * 32 + 2, 256), nn.GELU(),
                                           nn.Dropout(dropout), nn.Linear(256, len(self.relations)))

    def encode(self, encodings):
        """Read several reports at once. Returns one token matrix per report, without padding."""
        width = max(len(e["input_ids"]) for e in encodings)
        device = self.entity_head.weight.device
        pad = self.encoder.config.pad_token_id or 0
        ids = torch.tensor([e["input_ids"] + [pad] * (width - len(e["input_ids"])) for e in encodings], device=device)
        mask = torch.tensor([[1] * len(e["input_ids"]) + [0] * (width - len(e["input_ids"])) for e in encodings], device=device)
        hidden = self.dropout(self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state)
        return [h[:len(e["input_ids"])] for h, e in zip(hidden, encodings)]

    def relation_logits(self, hidden, offsets, mentions, pairs):
        """Score ordered mention pairs of one report."""
        spans = []
        for m in mentions:
            inside = [i for i, (a, b) in enumerate(offsets) if a < b and a < m["end"] and m["start"] < b]
            spans.append((inside[0], inside[-1] + 1))
        total = torch.cat([hidden.new_zeros(1, hidden.shape[1]), hidden.float().cumsum(0)]).float()

        def mean(starts, ends):          # average of tokens start..end; zeros when empty
            s, e = torch.tensor(starts, device=hidden.device), torch.tensor(ends, device=hidden.device)
            return (total[e] - total[s]) / (e - s).clamp(min=1).unsqueeze(1)
        subj, obj = [spans[i] for i, _ in pairs], [spans[j] for _, j in pairs]
        between = [(min(a[1], b[1]), max(a[0], b[0])) for a, b in zip(subj, obj)]
        between = [(a, max(a, b)) for a, b in between]
        types = torch.tensor([[self.types[mentions[i]["type"]], self.types[mentions[j]["type"]]] for i, j in pairs], device=hidden.device)
        extra = torch.tensor([[(b - a) / 100, float(s[0] < o[0])] for (a, b), s, o in zip(between, subj, obj)], device=hidden.device)
        return self.relation_head(torch.cat([mean(*zip(*subj)), mean(*zip(*obj)), mean(*zip(*between)),
                                             self.type_embedding(types).flatten(1), extra], dim=1))

    @torch.no_grad()
    def predict(self, text, encoding):
        """End to end: find names, then classify relations between the names it found."""
        self.eval()
        hidden = self.encode([encoding])[0]
        tags = [self.tags[i] for i in self.entity_head(hidden).argmax(1).tolist()]
        mentions = pp.decode(tags, encoding["offsets"], text)
        relations = []
        pairs = pp.candidate_pairs(mentions)
        if pairs:
            probs = self.relation_logits(hidden, encoding["offsets"], mentions, pairs).float().softmax(1)
            confidence, best = probs.max(1)
            relations = [{"subject": i, "object": j, "relation": self.relations[k], "confidence": round(c, 6)}
                         for (i, j), k, c in zip(pairs, best.tolist(), confidence.tolist()) if k != 0]
        return {"mentions": mentions, "relations": relations}
