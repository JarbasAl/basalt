"""A DFlash 2 block drafter (a DFlash2DraftModel of causal sliding-window layers) for a nemotronh pack that exists:

    python3 tools/convert/convert.py --dflash2 DRAFTER_DIR --into PACK.basalt --undo-dir DIR

appends one section, `dflash2`, and a new meta; no other section moves or changes, and --roll-back undoes it. Every
matrix is the release's BF16 bytes, and the vectors are widened to F32. meta.dflash2 records the drafter's shape, its
source and licence, and each tensor's type, shape (fastest axis first) and place in the section. Needs nothing beyond the
standard library.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from model_file import ModelFile, append_section  # noqa: E402

from checkpoint_inkling2 import DFLASH2_GLOBAL, DFLASH2_LAYER  # noqa: E402  the same drafter, the same names

ALIGN = 256


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


def header(path: pathlib.Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def plan(drafter: pathlib.Path, pack_meta: dict):
    """meta.dflash2 (without offsets' files) and the copies [(file, offset, bytes, section offset)] that fill the section."""
    cfg = json.loads((drafter / "config.json").read_text(encoding="utf-8"))
    dc = cfg.get("dflash_config") or {}
    if cfg.get("architectures") != ["DFlash2DraftModel"]:
        die(f"{drafter}: not a DFlash2DraftModel")
    target = pack_meta["geometry"]
    if int(cfg["hidden_size"]) != int(target["embedding_length"]) or int(cfg["vocab_size"]) != int(target["vocab_size"]):
        die(f"{drafter}: the drafter's width or vocabulary differs from the model's")
    targets = [int(x) for x in dc["target_layer_ids"]]
    if targets != sorted(set(targets)) or targets[0] < 0 or targets[-1] >= int(target["block_count"]):
        die(f"{drafter}: target_layer_ids {targets} are not ascending layers of the model")
    rope = cfg.get("rope_parameters") or {}
    if (cfg.get("is_causal") is not True or cfg.get("attention_bias") or cfg.get("hidden_act", "silu") != "silu"
            or set(cfg.get("layer_types", [])) != {"sliding_attention"} or rope.get("rope_type", "default") != "default"
            or int(dc["conv_kernel_size"]) != 2 or dc.get("final_logit_softcapping") is not None
            or float(dc.get("output_multiplier") or 1.0) != 1.0):
        die(f"{drafter}: a drafter the engine does not run (causal sliding-window layers, SiLU, two-tap convolutions, "
            "plain rope, no softcap or output multiplier)")
    found, copies, tensors, at = set(), [], {}, 0
    for path in sorted(drafter.glob("*.safetensors")):
        head, base = header(path)
        for key, t in sorted(head.items(), key=lambda kv: kv[0]):
            if key == "__metadata__":
                continue
            m = re.fullmatch(r"layers\.(\d+)\.(.+)", key)
            rule = DFLASH2_LAYER.get(m.group(2)) if m else DFLASH2_GLOBAL.get(key)
            if rule is None or t["dtype"] != "BF16":
                die(f"{path.name}: {key} ({t['dtype']}) is no BF16 drafter tensor the engine knows")
            name = f"blk.{m.group(1)}.{rule[0]}" if m else rule[0]
            found.add(name)
            begin, end = t["data_offsets"]
            at = (at + ALIGN - 1) // ALIGN * ALIGN
            # the vectors the engine reads as fp32 are widened, which is exact; the matrices stay BF16
            wide = rule[1] == "F32"
            size = (end - begin) * (2 if wide else 1)
            tensors[name] = {"type": "F32" if wide else "BF16", "shape": list(reversed(t["shape"])), "offset": at, "bytes": size}
            copies.append((path, base + begin, end - begin, at, wide))
            at += size
    layers = int(cfg["num_hidden_layers"])
    need = {r[0] for r in DFLASH2_GLOBAL.values()} | {f"blk.{i}.{r[0]}" for i in range(layers) for r in DFLASH2_LAYER.values()}
    if need != found:
        die(f"{drafter}: missing {sorted(need - found)[:6]}, extra {sorted(found - need)[:6]}")
    readme = drafter / "README.md"
    licence = re.search(r"^license:\s*(\S+)", readme.read_text(encoding="utf-8"), re.M) if readme.is_file() else None
    record = {
        "source": f"{drafter.resolve().parent.name}/{drafter.resolve().name}",
        "license": licence.group(1) if licence else "see the model card",
        "block_count": layers, "block_size": int(dc["block_size"]), "mask_token_id": int(dc["mask_token_id"]),
        "target_layers": targets, "conv_group": int(dc["conv_group_size"]), "selector_rank": int(dc["selector_rank"]),
        "selector_top_k": int(dc["selector_top_k"]), "sliding_window": int(cfg["sliding_window"]),
        "head_count": int(cfg["num_attention_heads"]), "head_count_kv": int(cfg["num_key_value_heads"]),
        "key_length": int(cfg["head_dim"]), "feed_forward_length": int(cfg["intermediate_size"]),
        "rope_freq_base": float(rope["rope_theta"]), "rms_eps": float(cfg["rms_norm_eps"]), "causal": True,
        "tensors": tensors,
    }
    return record, copies


def add_nemotronh_dflash2(a) -> None:
    pack = pathlib.Path(a.into)
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    record, copies = plan(pathlib.Path(a.dflash2), meta)
    meta["dflash2"] = record
    blob = pack.with_name(pack.name + ".dflash2.partial")
    try:
        with open(blob, "xb") as out:
            for path, offset, size, at, wide in copies:
                out.write(b"\0" * (at - out.tell()))
                with open(path, "rb") as f:
                    f.seek(offset)
                    data = f.read(size)
                if len(data) != size:
                    die(f"{path.name}: a short read")
                if wide:   # little endian: a bf16's bytes are the high half of its fp32
                    full = bytearray(2 * size)
                    full[2::4], full[3::4] = data[0::2], data[1::2]
                    data = full
                out.write(data)
        append_section(str(pack), "dflash2", str(blob), json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                       a.undo_dir)
    except (ValueError, FileExistsError) as e:
        die(str(e))
    finally:
        if blob.exists():
            os.unlink(blob)
    m = ModelFile(str(pack))
    if not m.verify("dflash2") or not m.verify("meta"):
        die(f"{pack}: the new sections do not read back as written; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(record['tensors'])} drafter tensors from {record['source']}")
