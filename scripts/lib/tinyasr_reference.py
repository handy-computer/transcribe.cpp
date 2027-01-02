"""CPU inference using the pinned TinyASR Zipformer v9a recipe.

The recipe supplies all forward passes. Only the inference-time assembly,
greedy TDT search and output hooks live here. No runtime GGUFs are read.
"""

from __future__ import annotations

import hashlib
import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from lhotse import Fbank, FbankConfig
from safetensors.torch import load_file
from torch import nn

from lib.hf_source import download_snapshot


REPO = "TelegramMessenger/TinyASR"
REVISION = "72d3693c9cebc8e41cdcf687e4d3c7f7dab0c92e"
CHECKPOINT = "checkpoints/float32/en-ru-uk"
RECIPE = "train/zipformer_v9a"
SOURCE_FILES = [
    f"{CHECKPOINT}/config.json", f"{CHECKPOINT}/tokens.json", f"{CHECKPOINT}/model.safetensors",
    *(f"{RECIPE}/{module}.py" for module in (
        "decoder", "encoder_interface", "joiner", "scaling", "subsampling", "zipformer"
    )),
]
LANGUAGES = ("en", "ru", "uk")
# train/support/v5tok.py uses the old double-quote slot as end-of-utterance.
EOU = 12


def _recipe(path: Path):
    # k2 and icefall are CUDA training dependencies. The recipe already
    # provides pure PyTorch versions of both Swoosh functions used in eval.
    # Limit the recipe's unqualified imports and these shims to this load.
    k2 = SimpleNamespace()
    utils = SimpleNamespace(torch_autocast=partial(torch.autocast, "cpu"))
    with patch.object(sys, "path", [str(path), *sys.path]), patch.dict(
        sys.modules, {"k2": k2, "icefall.utils": utils}
    ):
        import scaling
        from decoder import Decoder
        from joiner import Joiner
        from subsampling import Conv2dSubsampling
        from zipformer import Zipformer2

        k2.swoosh_l_forward = scaling.SwooshLForward
        k2.swoosh_r_forward = scaling.SwooshRForward
        return Conv2dSubsampling, Zipformer2, Decoder, Joiner


class TinyASR(nn.Module):
    def __init__(self, model: str = REPO, revision: str = REVISION):
        super().__init__()
        root = Path(model).expanduser()
        if model == REPO:
            if revision != REVISION:
                raise ValueError(f"TinyASR recipe must be pinned to {REVISION}")
            root = download_snapshot(REPO, revision, SOURCE_FILES)
        elif not root.is_dir():
            raise ValueError(f"Expected {REPO} or a trusted local TinyASR snapshot")

        # A local directory has no verified Hub revision, even if --revision was supplied.
        self.revision = revision if model == REPO else None
        self.source_sha256 = {}
        for name in SOURCE_FILES:
            with (root / name).open("rb") as f:
                self.source_sha256[name] = hashlib.file_digest(f, "sha256").hexdigest()

        checkpoint = root / CHECKPOINT
        config = json.loads((checkpoint / "config.json").read_text())
        cfg = config["runtime_config"]
        languages = tuple(config["text_config"][f"lang.{i}"] for i in range(cfg["n_langs"]))
        if config["architecture"] != "zipformer" or languages != LANGUAGES:
            raise ValueError("Expected the en-ru-uk Zipformer checkpoint")
        self.pieces = json.loads((checkpoint / "tokens.json").read_text())
        self.shared = cfg["shared"]
        self.lang_size = cfg["lang_size"]
        self.frontend = Fbank(FbankConfig(num_mel_bins=80))
        Conv2dSubsampling, Zipformer2, Decoder, Joiner = _recipe(root / RECIPE)
        stacks = {
            key: tuple(cfg[f"{key}.{i}"] for i in range(cfg["n_stacks"]))
            for key in ("encoder_dim", "num_encoder_layers", "downsampling_factor",
                        "query_head_dim", "pos_head_dim", "value_head_dim", "num_heads",
                        "feedforward_dim", "cnn_module_kernel")
        }
        dim = stacks["encoder_dim"]
        self.encoder_embed = Conv2dSubsampling(80, dim[0])
        self.lang_embed = nn.Embedding(16, dim[0])
        # Offline forward uses one full chunk, ignoring left_context_frames.
        # streaming_forward reads the left context and gets one chunk per call.
        self.chunk = cfg["chunk"]
        self.encoder = Zipformer2(
            **stacks, output_downsampling_factor=2, encoder_unmasked_dim=dim,
            pos_dim=cfg["pos_dim"], causal=True, chunk_size=(-1,),
            left_context_frames=(cfg["left_context"],),
        )
        self.decoder = Decoder(cfg["vocab"], cfg["decoder_dim"], cfg["blank"],
                               cfg["context"], lstm_hidden=512)
        self.joiner = Joiner(max(dim), cfg["decoder_dim"], cfg["joiner_dim"],
                             cfg["vocab"], num_durations=5)
        weights = load_file(checkpoint / "model.safetensors")
        # Only the auxiliary training loss uses the simple AM/LM heads.
        self.load_state_dict({k: w for k, w in weights.items()
                              if not k.startswith(("simple_am_proj.", "simple_lm_proj."))})
        self.eval()

    @torch.inference_mode()
    def encode(self, audio: torch.Tensor, language: str, dump=None) -> torch.Tensor:
        features = self.frontend.extract(audio, 16000)
        x, lengths = self.encoder_embed(features[None], torch.tensor([len(features)]))
        handles = []
        if dump:
            dump("enc.mel.in", features)
            dump("enc.pre_encode.out", x[0])
            for i in (0, 3, 5):
                def hook(module, inputs, output, index=i):
                    dump(f"enc.block.{index}.out", output[:, 0])
                handles.append(self.encoder.encoders[i].register_forward_hook(hook))
        try:
            x = x + self.lang_embed.weight[LANGUAGES.index(language)]
            encoded, _ = self.encoder(x.transpose(0, 1), lengths)
        finally:
            for handle in handles:
                handle.remove()
        if dump:
            dump("enc.final", encoded[:, 0])
        return encoded[:, 0]

    @torch.inference_mode()
    def encode_streaming(self, audio: torch.Tensor, language: str, dump=None) -> torch.Tensor:
        # TinyASR Stream::finish adds at least one second of PCM silence.
        # Each step consumes 32 mel frames and looks ahead by 13 more
        # (7 for subsampling and 6 for ConvNeXt). Never pad a partial chunk.
        step = 2 * self.chunk
        window = step + 13
        padded = nn.functional.pad(audio, (0, max(16000, window * 160)))
        features = self.frontend.extract(padded, 16000)
        embed_cache = self.encoder_embed.get_init_states()
        states = self.encoder.get_init_states()
        left = self.encoder.left_context_frames[0]
        slots = torch.arange(left + self.chunk)[None]
        outputs = []
        for i, start in enumerate(range(0, len(features) - window + 1, step)):
            x, lengths, embed_cache = self.encoder_embed.streaming_forward(
                features[None, start:start + window], torch.tensor([window]), embed_cache
            )
            x = x + self.lang_embed.weight[LANGUAGES.index(language)]
            mask = slots < left - i * self.chunk
            encoded, _, states = self.encoder.streaming_forward(
                x.transpose(0, 1), lengths, states, mask
            )
            if dump and i < 2:
                dump(f"stream.{i}.embed_cache", embed_cache[0])
                dump(f"stream.{i}.key", states[0][:, 0])
                dump(f"stream.{i}.final", encoded[:, 0])
            outputs.append(encoded[:, 0])
        # A continuous greedy search preserves duration jumps across chunks.
        return torch.cat(outputs)

    @torch.inference_mode()
    def decode(self, encoded: torch.Tensor, language: str, dump=None) -> tuple[str, list[int]]:
        # v5tok allows shared punctuation and English names in every language.
        start = self.shared + self.lang_size * LANGUAGES.index(language)
        allowed = torch.zeros(len(self.pieces), dtype=torch.bool)
        allowed[:self.shared + self.lang_size] = True
        allowed[start:start + self.lang_size] = True
        blank = self.decoder.blank_id
        # Upstream greedy TDT pads the convolution with a second blank.
        # Only one blank is consumed by the recurrent state.
        history = [blank, blank]
        frame = repeats = 0
        prediction = None
        while frame < len(encoded):
            if prediction is None:
                # The oneDNN LSTM primitive is unavailable on some Arm CPUs.
                with torch.backends.mkldnn.flags(enabled=False):
                    prediction = self.decoder(torch.tensor([history[-2:]]), need_pad=False,
                                              hist=[history[1:]])[0]
            logits, durations = self.joiner.forward_tdt(encoded[frame:frame + 1], prediction)
            if dump:
                dump("dec.token_emb", self.decoder.embedding.weight[blank:blank + 1])
                dump("dec.out_before_head", prediction)
                dump("dec.logits_raw", logits)
                dump("dec.duration", durations)
                dump = None
            token = logits[0].masked_fill(~allowed, -torch.inf).argmax().item()
            if token == blank:
                advance = 1 + durations[0, 1:].argmax().item()
            else:
                advance = durations.argmax().item()
                history.append(token)
                prediction = None
                repeats += 1
                if repeats >= 5 and not advance:
                    advance = 1
            if advance:
                frame += advance
                repeats = 0
        tokens = history[2:]
        text = "".join(self.pieces[i] for i in tokens if i >= 3 and i != EOU)
        return text.replace("▁", " ").strip(), tokens
