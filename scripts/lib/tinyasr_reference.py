"""CPU inference using the pinned TinyASR training recipes.

Implements the canonical PyTorch forward passes from the pinned
TelegramMessenger/TinyASR snapshot for both shipped ASR architectures:

* ``zipformer`` (v9a, 6 stacks)
* ``zapformer`` (v10 c6, 4 stacks)

Only the inference-time assembly, cached streaming chunking, greedy TDT
search, language masks and probe hooks live here.  The model modules are
imported from the pinned snapshot's ``train/`` tree (Apache-2.0).  k2 and
icefall are training dependencies; small shims supply the few helpers the
recipe modules need at inference time.

The zipformer assembly and greedy search extend the en-ru-uk reference
from transcribe.cpp PR #350 (vitarg), with credit; see the porting log.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from lhotse import Fbank, FbankConfig
from safetensors.torch import load_file
from torch import nn

REPO = "TelegramMessenger/TinyASR"
REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
RECIPES = {
    "zipformer": "train/zipformer_v9a",
    "zapformer": "train/zapformer_v10",
}
EOU = 12
_RECIPE_MODULES = {
    "zipformer": [
        "encoder_interface", "scaling", "subsampling", "decoder", "joiner",
        "zipformer",
    ],
    "zapformer": [
        "encoder_interface", "scaling", "subsampling", "zapformer_utils",
        "zapformer_modules", "zap_subsampling", "decoder", "joiner",
        "zipformer", "zipformer3_mods", "zapformer",
    ],
}
# Literal aliases used by the trained packs where the config language tag is
# not the SentencePiece base-directory name.  Everything else resolves by
# exact base match, or falls back to the single populated token block.
_LANG_BASE_ALIASES = {
    "uz-Latn": "uz",
    "uz-Latin-Russian": "uz_mix",
    "uz-Cyrl": "uz_cyrillic",
    "ku-Kurmanji": "kmr",
    "ku-Sorani": "ckb",
}
_TRAINING_PREFIXES = (
    "simple_am_proj.",
    "simple_lm_proj.",
    "ctc_output.",
    "attention_decoder.",
)


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _make_pad_mask(lengths: torch.Tensor, maxlen: int | None = None) -> torch.Tensor:
    lengths = lengths.to(dtype=torch.int64)
    if maxlen is None:
        maxlen = int(lengths.max().item()) if lengths.numel() else 0
    return torch.arange(maxlen)[None, :] >= lengths[:, None]


def _recipe(root: Path, arch: str):
    """Import a recipe directory with k2/icefall shims and module isolation."""
    recipe = root / RECIPES[arch]
    recipe_files = []
    for module in _RECIPE_MODULES[arch]:
        path = recipe / f"{module}.py"
        if not path.exists():
            raise FileNotFoundError(f"missing recipe module: {path}")
        recipe_files.append(path)

    k2 = SimpleNamespace()
    utils = SimpleNamespace(
        torch_autocast=partial(torch.autocast, "cpu"),
        make_pad_mask=_make_pad_mask,
        add_sos=lambda y, sos_id=0: y,
        time_warp=lambda *args, **kwargs: None,
    )
    icefall = SimpleNamespace(utils=utils)

    names = ["k2", "icefall", "icefall.utils", *_RECIPE_MODULES["zipformer"],
             *_RECIPE_MODULES["zapformer"]]
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    try:
        with patch.object(sys, "path", [str(recipe), *sys.path]), patch.dict(
            sys.modules, {"k2": k2, "icefall": icefall, "icefall.utils": utils}
        ):
            if arch == "zipformer":
                import scaling
                from decoder import Decoder
                from joiner import Joiner
                from subsampling import Conv2dSubsampling
                from zipformer import Zipformer2

                k2.swoosh_l_forward = scaling.SwooshLForward
                k2.swoosh_r_forward = scaling.SwooshRForward
                loaded = SimpleNamespace(
                    Conv2dSubsampling=Conv2dSubsampling,
                    Encoder=Zipformer2,
                    Decoder=Decoder,
                    Joiner=Joiner,
                    recipe_files=recipe_files,
                )
            else:
                import zapformer_modules
                from decoder import Decoder
                from joiner import Joiner
                from zap_subsampling import Conv2dSubsampling as ZapConv2dSubsampling
                from zapformer import Zapformer

                loaded = SimpleNamespace(
                    Conv2dSubsampling=ZapConv2dSubsampling,
                    Encoder=Zapformer,
                    Decoder=Decoder,
                    Joiner=Joiner,
                    recipe_files=recipe_files,
                    modules=SimpleNamespace(zapformer_modules=zapformer_modules),
                )
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
    return loaded


def _resolve_snapshot(model: str, revision: str, pack: str, arch: str | None = None) -> Path:
    p = Path(model).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    patterns = [
        "REVISION",
        "LICENSE",
        f"checkpoints/manifest.json",
        f"checkpoints/float32/{pack}/config.json",
        f"checkpoints/float32/{pack}/tokens.json",
        f"checkpoints/float32/{pack}/tokenizer/own.json",
        f"checkpoints/float32/{pack}/model.safetensors",
        f"checkpoints/float32/{pack}/model.dequantized.safetensors",
        f"{RECIPES['zipformer']}/*.py",
        f"{RECIPES['zapformer']}/*.py",
    ]
    return Path(snapshot_download(repo_id=model, revision=revision, allow_patterns=patterns))


def _resolve_weight_file(
    root: Path, model: str, revision: str, pack: str, arch: str,
    weights_dir: str | None,
) -> tuple[Path, str]:
    manifest_path = root / "checkpoints/manifest.json"
    rel = None
    if manifest_path.exists():
        for m in json.loads(manifest_path.read_text()):
            if m.get("model") == f"{pack}.tzf.gz":
                rel = m["checkpoint"]
                break
    if rel is None:
        for cand in (f"checkpoints/float32/{pack}/model.safetensors",
                     f"checkpoints/float32/{pack}/model.dequantized.safetensors"):
            if (root / cand).exists():
                rel = cand
                break
    if rel is None:
        raise FileNotFoundError(f"no checkpoint entry for pack {pack!r}")
    local = root / rel
    if local.exists():
        return local, rel
    if weights_dir:
        w = Path(weights_dir).expanduser() / f"{pack}.safetensors"
        if w.exists():
            return w, f"weights_dir/{w.name}"
    if Path(model).expanduser().is_dir():
        # Trusted local snapshot with weights stored separately.
        from huggingface_hub import hf_hub_download

        cached = Path(hf_hub_download(repo_id=REPO, filename=rel, revision=revision))
        return cached, rel
    # Snapshot download above fetched only files matching allow_patterns; the
    # selected checkpoint is already present.
    raise FileNotFoundError(f"checkpoint file missing: {local}")


def _block_name(pieces: list[str], start: int, length: int) -> str | None:
    for p in pieces[start:start + length]:
        m = re.match(r"^<dup:([^:]+):", p)
        if m:
            return m.group(1)
    return None


class TinyASRModel(nn.Module):
    def __init__(
        self,
        variant: str,
        model: str = REPO,
        revision: str = REVISION,
        weights_dir: str | None = None,
        device: str = "cpu",
    ):
        super().__init__()
        pack = variant[len("tinyasr-"):] if variant.startswith("tinyasr-") else variant
        self.variant = f"tinyasr-{pack}"
        self.pack = pack
        self.model_arg = model
        self.requested_revision = revision
        self.device_name = device

        root = _resolve_snapshot(model, revision, pack)
        cfg_path = root / f"checkpoints/float32/{pack}/config.json"
        config = json.loads(cfg_path.read_text())
        arch = config["architecture"]
        if arch not in ("zipformer", "zapformer"):
            raise ValueError(f"unsupported architecture {arch!r} in {cfg_path}")
        self.arch = arch
        self.config = config
        self.cfg = config["runtime_config"]
        self.text_config = config.get("text_config", {})
        self.n_langs = int(self.cfg["n_langs"])
        self.languages = [self.text_config[f"lang.{i}"] for i in range(self.n_langs)]
        self.shared = int(self.cfg["shared"])
        self.lang_size = int(self.cfg.get("lang_size", 0))
        self.blocks = self._find_blocks(root, pack)
        self.own = self._read_own(root, pack)

        self.pieces = json.loads((root / f"checkpoints/float32/{pack}/tokens.json").read_text())
        weight_path, weight_rel = _resolve_weight_file(
            root, model, revision, pack, arch, weights_dir
        )
        weights = load_file(str(weight_path))
        weights = {
            k.removeprefix("module."): v.float()
            for k, v in weights.items()
            if not k.removeprefix("module.").startswith(_TRAINING_PREFIXES)
        }

        # Some original checkpoints predate a runtime language drop: e.g. uz
        # has 5 token blocks (en, ru, uz, uz_mix, uz_cyrillic) in weights while
        # config/tokens reflect the runtime export with the ru block removed
        # (4 blocks, 4128 rows).  Detect the extra low-energy joiner block(s)
        # and trim them together with the matching lang_embed/lang_dec rows.
        self.vocab_remap = None
        token_vocab = len(self.pieces)
        weight_vocab = int(weights["decoder.embedding.weight"].shape[0])
        if weight_vocab > token_vocab:
            diff = weight_vocab - token_vocab
            if self.lang_size <= 0 or diff % self.lang_size != 0:
                raise RuntimeError(
                    f"checkpoint vocab {weight_vocab} exceeds token table {token_vocab} "
                    "and cannot be aligned by language blocks"
                )
            n_extra = diff // self.lang_size
            n_blocks = (weight_vocab - self.shared) // self.lang_size
            jw = weights["joiner.output_linear.weight"]
            block_rms = []
            for k in range(n_blocks):
                sl = jw[self.shared + k * self.lang_size:
                        self.shared + (k + 1) * self.lang_size]
                block_rms.append(float(sl.pow(2).mean().sqrt()))
            ranked = sorted(range(n_blocks), key=lambda k: block_rms[k])
            dropped = sorted(ranked[:n_extra])
            keep_rows = list(range(self.shared)) + [
                self.shared + k * self.lang_size + i
                for k in range(n_blocks) if k not in dropped
                for i in range(self.lang_size)
            ]
            if len(keep_rows) != token_vocab:
                raise RuntimeError(
                    f"vocab remap failed for {pack}: keep={len(keep_rows)} tokens={token_vocab}"
                )
            idx = torch.tensor(keep_rows, dtype=torch.long)
            for key in ("decoder.embedding.weight",
                        "joiner.output_linear.weight",
                        "joiner.output_linear.bias"):
                if key in weights:
                    weights[key] = weights[key][idx]
            keep_lang = [i for i in range(weights["lang_embed.weight"].shape[0])
                         if i not in dropped]
            for key in ("lang_embed.weight", "lang_dec.weight"):
                if key in weights:
                    old = weights[key]
                    new = torch.zeros_like(old)
                    take = min(len(keep_lang), old.shape[0])
                    new[:take] = old[torch.tensor(keep_lang[:take], dtype=torch.long)]
                    weights[key] = new
            self.vocab_remap = {
                "weight_vocab": weight_vocab,
                "token_vocab": token_vocab,
                "dropped_blocks": dropped,
                "block_joiner_rms": [round(v, 6) for v in block_rms],
            }

        loaded = _recipe(root, arch)
        self._recipe_files = loaded.recipe_files
        self.source_sha256 = {
            f"checkpoints/float32/{pack}/config.json": _sha256(cfg_path),
            f"checkpoints/float32/{pack}/tokens.json": _sha256(root / f"checkpoints/float32/{pack}/tokens.json"),
            weight_rel: _sha256(weight_path),
        }
        own_path = root / f"checkpoints/float32/{pack}/tokenizer/own.json"
        if own_path.exists():
            self.source_sha256[f"checkpoints/float32/{pack}/tokenizer/own.json"] = _sha256(own_path)
        for rf in loaded.recipe_files:
            self.source_sha256[str(rf.relative_to(root)).replace("\\", "/")] = _sha256(rf)

        self.revision = revision if (
            (root / "REVISION").exists()
            and (root / "REVISION").read_text().strip() == revision
            and Path(model).expanduser().is_dir()
        ) else (None if Path(model).expanduser().is_dir() else revision)
        self.snapshot_root = root

        # Geometry from the runtime config and weight shapes.
        n_stacks = int(self.cfg["n_stacks"])
        def stack(key: str) -> tuple[int, ...]:
            return tuple(int(self.cfg[f"{key}.{i}"]) for i in range(n_stacks))
        enc_dim = stack("encoder_dim")
        num_layers = stack("num_encoder_layers")
        ds = stack("downsampling_factor")
        num_heads = stack("num_heads")
        q_head = stack("query_head_dim")
        v_head = stack("value_head_dim")
        p_head = stack("pos_head_dim")
        kernels = stack("cnn_module_kernel")
        left_context = int(self.cfg["left_context"])
        self.chunk = int(self.cfg["chunk"])

        if arch == "zipformer":
            vocab = int(weights["decoder.embedding.weight"].shape[0])
            decoder_dim = int(self.cfg["decoder_dim"])
            joiner_dim = int(self.cfg["joiner_dim"])
            context = int(self.cfg["context"])
            blank = int(self.cfg["blank"])
            pos_dim = int(self.cfg["pos_dim"])
            feedforward_dim = stack("feedforward_dim")
            lstm_hidden = (
                int(weights["decoder.lstm.weight_ih_l0"].shape[0]) // 4
                if "decoder.lstm.weight_ih_l0" in weights else 0
            )
            self.encoder_embed = loaded.Conv2dSubsampling(80, enc_dim[0])
            self.lang_embed = nn.Embedding(16, enc_dim[0])
            nn.init.zeros_(self.lang_embed.weight)
            self.encoder = loaded.Encoder(
                **{
                    "encoder_dim": enc_dim,
                    "num_encoder_layers": num_layers,
                    "downsampling_factor": ds,
                    "query_head_dim": q_head,
                    "pos_head_dim": p_head,
                    "value_head_dim": v_head,
                    "num_heads": num_heads,
                    "feedforward_dim": feedforward_dim,
                    "cnn_module_kernel": kernels,
                },
                output_downsampling_factor=2,
                encoder_unmasked_dim=enc_dim,
                pos_dim=pos_dim,
                causal=True,
                chunk_size=(-1,),
                left_context_frames=(left_context,),
            )
            self.decoder = loaded.Decoder(
                vocab, decoder_dim, blank, context, lstm_hidden=lstm_hidden
            )
            has_duration = "joiner.duration_linear.weight" in weights
            self.joiner = loaded.Joiner(
                max(enc_dim), decoder_dim, joiner_dim, vocab,
                num_durations=5 if has_duration else 0,
            )
            has_lang_dec = "lang_dec.weight" in weights
            self.lang_dec = nn.Embedding(16, decoder_dim) if has_lang_dec else None
            if self.lang_dec is not None:
                nn.init.zeros_(self.lang_dec.weight)
        else:
            feedforward_multiple = tuple(
                int(weights[f"encoder.encoders.{i}.layers.0.feed_forward1.in_proj.weight"].shape[0])
                // enc_dim[i]
                for i in range(n_stacks)
            )
            decoder_dim = int(weights["decoder.embedding.weight"].shape[1])
            joiner_dim = int(weights["joiner.encoder_proj.weight"].shape[0])
            vocab = int(weights["decoder.embedding.weight"].shape[0])
            context = int(self.cfg["context"])
            blank = int(self.cfg.get("blank", 0))
            dec_conv2_k = int(self.cfg.get("dec_conv2_k", 0))
            lstm_hidden = (
                int(weights["decoder.lstm.weight_ih_l0"].shape[0]) // 4
                if "decoder.lstm.weight_ih_l0" in weights else 0
            )
            self.encoder_embed = loaded.Conv2dSubsampling(80, enc_dim[0])
            self.lang_embed = nn.Embedding(16, enc_dim[0])
            nn.init.zeros_(self.lang_embed.weight)
            has_lang_dec = "lang_dec.weight" in weights
            self.lang_dec = nn.Embedding(16, decoder_dim) if has_lang_dec else None
            if self.lang_dec is not None:
                nn.init.zeros_(self.lang_dec.weight)
            self.encoder = loaded.Encoder(
                input_dim=enc_dim[0],
                output_downsampling_factor=int(self.cfg.get("output_downsampling_factor", 2)),
                downsampling_factor=ds,
                encoder_dim=enc_dim,
                num_encoder_layers=num_layers,
                query_head_dim=q_head,
                value_head_dim=v_head,
                pos_head_dim=p_head,
                num_heads=num_heads,
                feedforward_multiple=feedforward_multiple,
                conv_params=kernels,
                causal=True,
                chunk_size=(-1,),
                left_context_frames=(left_context,),
            )
            self.decoder = loaded.Decoder(
                vocab, decoder_dim, blank, context,
                lstm_hidden=lstm_hidden, dec_conv2_k=dec_conv2_k,
            )
            has_duration = "joiner.duration_linear.weight" in weights
            self.joiner = loaded.Joiner(
                max(enc_dim), decoder_dim, joiner_dim, vocab,
                num_durations=5 if has_duration else 0,
            )
        self.has_duration = has_duration
        self.decoder_dim = decoder_dim
        self.context = context
        self.blank = blank
        self.vocab = vocab
        self.vocab_size = vocab
        if len(self.pieces) > vocab:
            self.pieces = self.pieces[:vocab]
        elif len(self.pieces) < vocab:
            self.pieces = list(self.pieces) + ["<unused>"] * (vocab - len(self.pieces))
        self.n_mels = 80
        self.frontend = Fbank(FbankConfig(num_mel_bins=80))
        self.left_context = left_context
        self.output_downsampling_factor = int(self.cfg.get("output_downsampling_factor", 2))

        model_state = self.state_dict()
        missing = sorted(set(model_state) - set(weights))
        unexpected = sorted(set(weights) - set(model_state))
        if missing or unexpected:
            raise RuntimeError(
                f"state_dict mismatch for {self.variant}: missing={missing[:10]} "
                f"unexpected={unexpected[:10]}"
            )
        self.load_state_dict(weights, strict=True)
        self.eval()
        self.to(device)

    # ----- metadata helpers -------------------------------------------------
    def _find_blocks(self, root: Path, pack: str) -> list[tuple[int, str | None]]:
        if self.lang_size <= 0:
            return []
        tokens = json.loads((root / f"checkpoints/float32/{pack}/tokens.json").read_text())
        n_blocks = (len(tokens) - self.shared) // self.lang_size
        blocks = []
        for k in range(n_blocks):
            start = self.shared + k * self.lang_size
            chunk = tokens[start:start + self.lang_size]
            if len(chunk) < self.lang_size or all(t == "<unused>" for t in chunk):
                continue
            blocks.append((k, _block_name(tokens, start, self.lang_size)))
        return blocks

    def _read_own(self, root: Path, pack: str) -> dict[str, str] | None:
        p = root / f"checkpoints/float32/{pack}/tokenizer/own.json"
        if p.exists():
            return json.loads(p.read_text())
        return None

    def language_row(self, language: str | None) -> int:
        if language is None:
            return 0
        if language in self.languages:
            return self.languages.index(language)
        low = language.lower()
        for i, tag in enumerate(self.languages):
            if tag.lower() == low:
                return i
        candidates = [i for i, tag in enumerate(self.languages)
                      if tag.lower().split("-")[0] == low.split("-")[0]]
        if len(candidates) == 1:
            return candidates[0]
        if candidates:
            return candidates[0]
        raise ValueError(
            f"language {language!r} not in {self.variant} languages {self.languages}"
        )

    def block_for_language(self, row: int) -> tuple[int, str | None] | None:
        if self.lang_size <= 0:
            return None
        lang = self.languages[row]
        if not self.blocks:
            return None
        if len(self.blocks) == 1:
            return self.blocks[0]
        by_name = {name: (k, name) for k, name in self.blocks if name}
        for cand in (lang, _LANG_BASE_ALIASES.get(lang), lang.split("-")[0]):
            if cand in by_name:
                return by_name[cand]
            norm = cand.replace("-", "_")
            for name, entry in by_name.items():
                if name and name.lower() == norm.lower():
                    return entry
        raise ValueError(
            f"cannot map language {lang!r} to token blocks {self.blocks} of {self.variant}"
        )

    def allowed_mask(self, row: int, device: str | torch.device = "cpu") -> torch.Tensor:
        mask = torch.zeros(len(self.pieces), dtype=torch.bool, device=device)
        if self.lang_size > 0:
            mask[:self.shared] = True
            en_block = None
            for k, name in self.blocks:
                if name == "en":
                    en_block = k
                    break
            if en_block is not None:
                a = self.shared + en_block * self.lang_size
                mask[a:a + self.lang_size] = True
            entry = self.block_for_language(row)
            if entry is not None:
                a = self.shared + entry[0] * self.lang_size
                mask[a:a + self.lang_size] = True
        else:
            mask[:] = True
        for i, p in enumerate(self.pieces):
            if p == "<unused>":
                mask[i] = False
        if self.arch == "zapformer" and self.own:
            lang = self.languages[row]
            my_chars = set(self.own.get(lang, ""))
            other_chars: set[str] = set()
            for ol, chars in self.own.items():
                if ol != lang:
                    other_chars.update(chars)
            forbid = other_chars - my_chars
            if forbid:
                for tid in range(32, self.vocab):
                    if mask[tid] and any(ch in forbid for ch in self.pieces[tid]):
                        mask[tid] = False
        return mask

    # ----- forward passes ---------------------------------------------------
    @torch.inference_mode()
    def encode(
        self, audio: torch.Tensor, language: str | None = None, dump=None
    ) -> torch.Tensor:
        row = self.language_row(language)
        features = self.frontend.extract(audio, 16000)
        lengths = torch.tensor([features.shape[0]], dtype=torch.int64)
        x, lengths = self.encoder_embed(features[None], lengths)
        if dump:
            dump("enc.mel.in", features)
            dump("enc.pre_encode.out", x[0])
        x = x + self.lang_embed.weight[row].unsqueeze(0).to(x.dtype)

        handles = []
        if dump:
            if self.arch == "zipformer":
                indices = [i for i in (0, 3, 5) if i < len(self.encoder.encoders)]
                for i in indices:
                    def hook(module, inputs, output, index=i):
                        dump(f"enc.block.{index}.out", output[:, 0])
                    handles.append(self.encoder.encoders[i].register_forward_hook(hook))
            else:
                for i in range(len(self.encoder.encoders)):
                    def hook(module, inputs, output, index=i):
                        dump(f"enc.stack.{index}.out", output[:, 0])
                    handles.append(self.encoder.encoders[i].register_forward_hook(hook))
        try:
            encoded, _ = self.encoder(x.transpose(0, 1), lengths)
        finally:
            for handle in handles:
                handle.remove()
        if dump:
            dump("enc.final", encoded[:, 0])
        return encoded[:, 0]

    @torch.inference_mode()
    def encode_streaming(
        self, audio: torch.Tensor, language: str | None = None, dump=None
    ) -> torch.Tensor:
        row = self.language_row(language)
        if self.arch == "zipformer":
            return self._encode_streaming_zipformer(audio, row, dump)
        return self._encode_streaming_zapformer(audio, row, dump)

    def _encode_streaming_zipformer(self, audio, row, dump):
        # The runtime consumes one chunk per step and looks ahead 13 mel frames
        # (7 for subsampling, 6 for ConvNeXt).  Finalization adds >=1 s silence.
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
            x = x + self.lang_embed.weight[row].unsqueeze(0).to(x.dtype)
            mask = slots < left - i * self.chunk
            encoded, _, states = self.encoder.streaming_forward(
                x.transpose(0, 1), lengths, states, mask
            )
            if dump and i < 2:
                dump(f"stream.{i}.embed_cache", embed_cache[0])
                dump(f"stream.{i}.key", states[0][:, 0])
                dump(f"stream.{i}.final", encoded[:, 0])
            outputs.append(encoded[:, 0])
        return torch.cat(outputs, dim=0)

    def _encode_streaming_zapformer(self, audio, row, dump):
        chunk = self.chunk
        step = 2 * chunk
        # Conv stack (7 mel frames) + ConvNeXt lookahead (3 encoder frames)
        # needs 3*2=6 extra mel frames on each side of the current chunk.
        window = 2 * chunk + 19
        padded = nn.functional.pad(audio, (0, max(16000, (window + 7) * 160)))
        features = self.frontend.extract(padded, 16000)
        caches = self.encoder.get_init_caches(1)
        left = self.encoder.left_context_frames[0]
        outputs = []
        i = 0
        while i * step + (window - 6) <= len(features):
            if i == 0:
                ws = 0
                x, _ = self.encoder_embed(features[None, ws:ws + window], torch.tensor([window]))
                x = x[:, :chunk, :]
            else:
                ws = i * step - 6
                x, _ = self.encoder_embed(features[None, ws:ws + window], torch.tensor([window]))
                x = x[:, 3:3 + chunk, :]
            x = x + self.lang_embed.weight[row].unsqueeze(0).to(x.dtype)
            mask = torch.ones((1, left + chunk), dtype=torch.bool)
            seen = min(i * chunk, left)
            mask[0, left - seen:left] = False
            mask[0, left:] = False
            encoded, _, caches = self.encoder.streaming_forward(
                x.transpose(0, 1), torch.tensor([chunk]), caches, src_key_padding_mask=mask
            )
            if dump and i < 2:
                dump(f"stream.{i}.key", caches[0][:, 0])
                dump(f"stream.{i}.final", encoded[:, 0])
            outputs.append(encoded[:, 0])
            i += 1
        return torch.cat(outputs, dim=0)

    @torch.inference_mode()
    def decode(
        self, encoded: torch.Tensor, language: str | None = None, dump=None
    ) -> tuple[str, list[int]]:
        row = self.language_row(language)
        allowed = self.allowed_mask(row, device=encoded.device)
        blank = self.blank
        context = self.context
        history = [blank] * context
        if self.arch == "zipformer":
            if hasattr(self.decoder, "_lstm_cache"):
                self.decoder._lstm_cache = None
        prediction = None
        frame = repeats = 0
        steps = 0
        max_steps = max(1000, len(encoded) * 64)
        while frame < len(encoded):
            steps += 1
            if steps > max_steps:
                raise RuntimeError("greedy decode exceeded step guard")
            if prediction is None:
                if self.arch == "zipformer":
                    with torch.backends.mkldnn.flags(enabled=False):
                        prediction = self.decoder(
                            torch.tensor([history[-context:]]),
                            need_pad=False,
                            hist=[history[1:]],
                        )[0]
                else:
                    with torch.backends.mkldnn.flags(enabled=False):
                        prediction = self.decoder(
                            torch.tensor([history[-context:]]), need_pad=False
                        )[0]
                if self.lang_dec is not None:
                    prediction = prediction + self.lang_dec.weight[row].unsqueeze(0).to(prediction.dtype)
            if self.has_duration:
                logits, durations = self.joiner.forward_tdt(
                    encoded[frame:frame + 1], prediction
                )
            else:
                logits = self.joiner.forward(encoded[frame:frame + 1], prediction)
                durations = None
            if dump:
                dump("dec.token_emb", self.decoder.embedding.weight[blank:blank + 1])
                dump("dec.out_before_head", prediction)
                dump("dec.logits_raw", logits)
                if durations is not None:
                    dump("dec.duration", durations)
                dump = None
            token = logits[0].masked_fill(~allowed, -torch.inf).argmax().item()
            if self.has_duration:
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
            else:
                if token == blank:
                    frame += 1
                    repeats = 0
                else:
                    history.append(token)
                    prediction = None
                    repeats += 1
                    if repeats >= 20:
                        frame += 1
                        repeats = 0
        tokens = history[context:]
        text = "".join(self.pieces[i] for i in tokens if i >= 3 and i != EOU)
        return text.replace("▁", " ").strip(), tokens

    def source_info(self, language: str | None, streaming: bool) -> dict:
        row = self.language_row(language)
        return {
            "framework": "tinyasr_hf",
            "model": self.model_arg,
            "variant": self.variant,
            "pack": self.pack,
            "architecture": self.arch,
            "revision": self.revision,
            "source_sha256": self.source_sha256,
            "language": language,
            "language_row": row,
            "languages": self.languages,
            "streaming": streaming,
            "prompt_credit": "zipformer assembly/search adapted from transcribe.cpp PR #350 with credit",
            **({"vocab_remap": self.vocab_remap} if self.vocab_remap else {}),
        }
