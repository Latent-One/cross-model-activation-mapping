"""Capture activation pairs and verify a targeted decoder intervention."""

from contextlib import contextmanager

import numpy as np
import torch

from parcel_transfer import Model

from .data import QUESTION, metadata, prompt

BLOCKS = (8, 17, 26, 34)
SITES = tuple((block, kind) for block in BLOCKS for kind in ("question", "prompt"))


class OrderModel(Model):
    def __init__(self, spec):
        super().__init__(spec)
        self.tokenizer = self.processor.tokenizer
        self.letter_ids = []
        for letter in ("A", "B"):
            options = [self.tokenizer.encode(s, add_special_tokens=False)
                       for s in (letter, " " + letter)]
            ids = sorted({part[0] for part in options if len(part) == 1})
            if not ids:
                raise ValueError(f"No single-token form of answer {letter}")
            self.letter_ids.append(ids)
        if set(self.letter_ids[0]) & set(self.letter_ids[1]):
            raise ValueError("The answer token groups overlap")

    def prepare_order(self, frames, scene, layout):
        rendered = self.format_prompt(prompt(scene, layout))
        if rendered.count(QUESTION) != 1:
            raise ValueError("The rendered prompt must contain one question")
        end = rendered.index(QUESTION) + len(QUESTION)
        encoded = self.tokenizer(rendered, return_offsets_mapping=True, add_special_tokens=False)
        at = [i for i, (a, b) in enumerate(encoded.offset_mapping) if a < end <= b]
        if len(at) != 1:
            raise ValueError("Could not locate the final question token")
        suffix = encoded.input_ids[at[0]:]
        inputs, grid = self.inputs(frames, metadata(), prompt=rendered)
        ids = inputs["input_ids"][0]
        if ids[-len(suffix):].tolist() != suffix:
            raise ValueError("The processed prompt does not match the question-token suffix")
        return inputs, {"question": ids.numel() - len(suffix), "prompt": ids.numel() - 1}, grid

    @torch.inference_mode()
    def score(self, inputs, positions, *, capture=False, site=None, delta=None):
        with intervene(self.layers, positions, capture, site, delta) as witness:
            logits = self.model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1].float()
        scores = torch.stack([logits[ids].logsumexp(0) for ids in self.letter_ids])
        margin = (scores[0] - scores[1]).item()
        if not np.isfinite(margin):
            raise RuntimeError("The answer score is nonfinite")
        vectors = None
        evidence = None
        if capture:
            vectors = torch.stack([witness[key] for key in SITES]).float().cpu().numpy()
        if site is not None:
            before, expected, downstream, remaining = [
                witness[key] for key in ("before", "expected", "downstream", "remaining")
            ]
            if not torch.equal(expected, downstream) or not remaining:
                raise RuntimeError("The next block did not receive the exact targeted change")
            delivered = (downstream.float() - before.float()).cpu().numpy()
            requested = float(np.linalg.norm(delta))
            norm = float(np.linalg.norm(delivered))
            if not np.isfinite(requested) or not np.isfinite(norm):
                raise RuntimeError("The intervention has a nonfinite norm")
            evidence = dict(
                norm=norm, requested_norm=requested,
                relative_error=float(np.linalg.norm(delivered - delta) / requested)
                if requested else 0.0,
            )
        return margin, vectors, evidence


@contextmanager
def intervene(layers, positions, capture, site, delta):
    if capture and site is not None:
        raise ValueError("Capture and intervention must use separate forward passes")
    witness = {}
    handles = []

    def hook(block):
        def after(_module, _args, out):
            if out.ndim != 3 or out.shape[0] != 1:
                raise ValueError("Expected one full prompt at the decoder block")
            if capture:
                for kind, position in positions.items():
                    witness[block, kind] = out[0, position].clone()
            if site is None:
                return None
            position = positions[site[1]]
            before = out[0, position].clone()
            expected = (before.float() + torch.as_tensor(delta, device=before.device)).to(before.dtype)
            # Keep the original full tensor as an independent reference for non-target rows.
            edited = out.clone()
            edited[0, position] = expected
            witness.update(before=before, expected=expected, original=out)
            return edited
        return after

    def before_next(_module, args):
        position = positions[site[1]]
        residual = args[0]
        original = witness.pop("original")
        witness["downstream"] = residual[0, position].clone()
        witness["remaining"] = (
            torch.equal(residual[:, :position], original[:, :position]) and
            torch.equal(residual[:, position+1:], original[:, position+1:])
        )

    try:
        for block in BLOCKS if capture else (() if site is None else (site[0],)):
            handles.append(layers[block].register_forward_hook(hook(block)))
        if site is not None:
            handles.append(layers[site[0]+1].register_forward_pre_hook(before_next))
        yield witness
    finally:
        for handle in handles:
            handle.remove()
