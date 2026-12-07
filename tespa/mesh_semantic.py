"""Reconstruct the local semantic inputs for the released MESH decoder."""

from pathlib import Path

import torch


PROMPTS = {
    "entity": "In the context of political, please provide historical background about {name}.",
    "relation": "In the context of political, what are the historical perspectives through which we can understand the {name}?",
}


def ordered_names(path):
    pairs = [line.rsplit("\t", 1) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    index = {int(identifier): name for name, identifier in pairs}
    if len(index) != len(pairs) or sorted(index) != list(range(len(pairs))):
        raise ValueError("Expected a contiguous, unique name-to-ID vocabulary")
    return [index[key] for key in range(len(index))]


@torch.inference_mode()
def encode(model, tokenizer, kind, names, device):
    """Use the last-layer mean across all 128 positions, including padding."""
    inputs = tokenizer([PROMPTS[kind].format(name=name) for name in names],
                       padding="max_length", truncation=True, max_length=128, return_tensors="pt")
    result = model(**inputs.to(device), use_cache=False).last_hidden_state.mean(dim=1).cpu()
    if result.shape != (len(names), 4096) or result.dtype != torch.float32 or not torch.isfinite(result).all():
        raise ValueError("Expected one finite 4096-dimensional float32 feature per name")
    return result


def export_semantic_inputs(model, tokenizer, data_dir, output_dir, device, batch_size=16):
    """Write the two ordered feature tensors accepted by the author model."""
    if tokenizer.unk_token_id != 0 or batch_size < 1:
        raise ValueError("Expected the Llama-2 tokenizer and a positive batch size")
    model.eval()
    tokenizer.pad_token = tokenizer.unk_token
    tokenizer.padding_side = "right"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for kind in PROMPTS:
        names = ordered_names(Path(data_dir) / f"{kind}2id.txt")
        values = [encode(model, tokenizer, kind, names[start:start + batch_size], device)
                  for start in range(0, len(names), batch_size)]
        target = output_dir / f"{kind}_emb.pth"
        temporary = target.with_suffix(".pth.tmp")
        torch.save(torch.cat(values, dim=0), temporary)
        temporary.replace(target)
