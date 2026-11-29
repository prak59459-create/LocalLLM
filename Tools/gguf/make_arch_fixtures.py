#!/usr/bin/env python3
"""いろいろな構造（llama.cpp の architecture）のとても小さなモデルと、llama.cpp で計算した logits を作る。

    python Tools/gguf/make_arch_fixtures.py [名前 ...]

Tests/GGUFFixtures/tiny-<名前>.gguf と tiny-<名前>.json を書く（make_fixtures.py の tiny-* と同じ形）。
重みは乱数。構造ごとに llama.cpp が読む重みの名前・形とメタデータをそろえてある。
"""
import json
import os
import subprocess
import sys

import numpy as np
import gguf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_fixtures import OUT, VOCAB, b64, tiny_vocab, reference_logits  # noqa: E402

DIM = 32
FF = 64
HEADS = 4
KV_HEADS = 2
CONTEXT = 64

# 構造ごとの設定
#   norm: rms / layer、norm_bias: 正規化にバイアス、qkv: split / fused、qkv_bias、o_bias
#   ffn: gated / seq / fused、ffn_bias、qk_norm: None / head / head_w（ヘッドごとの重み）/ full
#   pre_norms・ffn_norm・post_norms・output（別の出力層）・output_bias・pos（学習した位置）
#   meta: そのほかのメタデータ、layers: 層の数
BASE = dict(norm="rms", norm_bias=False, qkv="split", qkv_bias=False, o_bias=False, ffn="gated", ffn_bias=False,
            qk_norm=None, pre_norms=True, ffn_norm=True, ffn_norm_name="ffn_norm", post_norms=False, output=False,
            output_bias=False, pos=False, meta={}, layers=3, rope_dims=None, eps=None, heads=HEADS, kv_heads=KV_HEADS,
            attn_norm=True, output_norm=True)

LAYER_NORM = dict(norm="layer", norm_bias=True)

SPECS = {
    "mistral3": dict(),
    "internlm2": dict(qkv="fused", output=True),
    "xverse": dict(output=True),
    "ernie4_5": dict(o_bias=True),
    "granite": dict(meta={"logit_scale": 4.0, "residual_scale": 0.5, "embedding_scale": 3.0, "attention.scale": 0.3}),
    "minicpm": dict(),
    "arcee": dict(ffn="seq"),
    "smollm3": dict(layers=4),
    "maincoder": dict(qk_norm="head"),
    "qwen": dict(qkv="fused", qkv_bias=True, kv_heads=HEADS, ff_meta_double=True, output=True),
    "qwen2vl": dict(qkv_bias=True, meta={"rope.dimension_sections": [2, 1, 1, 0]}),
    "qwen3vl": dict(qk_norm="head", meta={"rope.dimension_sections": [2, 1, 1, 0]}),
    "exaone": dict(rope_freqs=True),
    "exaone4": dict(qk_norm="head", pre_norms=False, post_norms=True),
    "olmo": dict(norm="layer", attn_norm=False, ffn_norm=False, output_norm=False, output=True),
    "olmo2": dict(qk_norm="full", pre_norms=False, post_norms=True, output=True),
    "seed_oss": dict(ffn_norm_name="post_attention_norm", qkv_bias=True, output=True),
    "plamo": dict(ffn_norm=False, kv_heads=HEADS, output=True),
    "openelm": dict(qkv="fused", qk_norm="head", per_layer_heads=([2, 4, 4], [1, 2, 2]), ff_per_layer=[32, 64, 96]),
    "phi2": dict(LAYER_NORM, qkv="fused", qkv_bias=True, o_bias=True, ffn="seq", ffn_bias=True, ffn_norm=False,
                 output=True, output_bias=True, rope_dims=4, kv_heads=HEADS),
    "gpt2": dict(LAYER_NORM, qkv="fused", qkv_bias=True, o_bias=True, ffn="seq", ffn_bias=True, pos=True, kv_heads=HEADS),
    "starcoder": dict(LAYER_NORM, qkv="fused", qkv_bias=True, o_bias=True, ffn="seq", ffn_bias=True, pos=True, kv_heads=1),
    "starcoder2": dict(LAYER_NORM, qkv_bias=True, o_bias=True, ffn="seq", ffn_bias=True),
    "stablelm": dict(LAYER_NORM, qkv_bias=True, rope_dims=4, output=True),
    "stablelm-par": dict(LAYER_NORM, arch="stablelm", ffn_norm=False, qk_norm="head_w", rope_dims=4, output=True),
    "gptneox": dict(LAYER_NORM, qkv="fused", qkv_bias=True, o_bias=True, ffn="seq", ffn_bias=True, rope_dims=4,
                    kv_heads=HEADS, output=True, meta={"use_parallel_residual": True}),
    "gptneox-seq": dict(LAYER_NORM, arch="gptneox", qkv="fused", qkv_bias=True, o_bias=True, ffn="seq", ffn_bias=True,
                        rope_dims=4, kv_heads=HEADS, output=True, meta={"use_parallel_residual": False}),
    "falcon": dict(LAYER_NORM, qkv="fused", ffn="seq", ffn_norm=False, kv_heads=1),
    "falcon-40b": dict(LAYER_NORM, arch="falcon", qkv="fused", ffn="seq", ffn_norm=False, attn_norm_2=True, kv_heads=1),
    "codeshell": dict(LAYER_NORM, qkv="fused", qkv_bias=True, o_bias=True, ffn="seq", ffn_bias=True, output=True),
    "orion": dict(LAYER_NORM, output=True),
    "nemotron": dict(LAYER_NORM, ffn="seq", output=True, rope_dims=4),
    "jais2": dict(LAYER_NORM, o_bias=True, ffn="seq", ffn_bias=True),
    "command-r": dict(norm="layer", ffn_norm=False, meta={"logit_scale": 0.5}),
    "cohere2": dict(norm="layer", ffn_norm=False, layers=4, meta={"logit_scale": 0.5, "attention.sliding_window": 5}),
    "chatglm": dict(qkv="fused", qkv_bias=True, ffn="fused", rope_dims=4, output=True),
    "glm4": dict(qkv_bias=True, ffn="fused", post_norms=True, rope_dims=4),
    # 専門家の混合（MoE）: 専門家 4 つから 2 つ（shared: 共通の専門家、shared_gate: そのゲート）
    "qwen3moe": dict(qk_norm="head", moe=dict(experts=4, used=2, ff=16)),
    "qwen2moe": dict(qkv_bias=True, output=True, moe=dict(experts=4, used=2, ff=16, shared=24, shared_gate=True)),
    "olmoe": dict(qk_norm="full", kv_heads=HEADS, output=True, moe=dict(experts=4, used=2, ff=16)),
    "granitemoe": dict(meta={"logit_scale": 4.0, "residual_scale": 0.5, "embedding_scale": 3.0, "attention.scale": 0.3},
                       moe=dict(experts=4, used=2, ff=16, shared=24)),
    "llama-yarn": dict(arch="llama", rope_scaling=("yarn", 4.0, 16)),
    "llama-linear": dict(arch="llama", rope_scaling=("linear", 2.0, None)),
}

# あとから足した専門家の混合（MoE）の構造（前の構造の乱数の種とトークンを変えないよう、SPECIAL のあとに並べる）
#   moe: experts・used・ff（専門家の FFN）・shared（共通の専門家の FFN）・shared_gate・dense_sized（専門家の大きさが
#        feed_forward_length）・dense_lead（先頭のふつうの FFN の層の数）・probs_b（選ぶときのバイアス）・router_bias・
#        merged（gate と up をまとめた重み）・expert_bias（専門家ごとのバイアス）
MOE_SPECS = {
    "llama-moe": dict(arch="llama", moe=dict(experts=4, used=2, dense_sized=True)),
    "qwen3vlmoe": dict(qk_norm="head", meta={"rope.dimension_sections": [2, 1, 1, 0]}, moe=dict(experts=4, used=2, ff=16)),
    "deepseek": dict(output=True, meta={"leading_dense_block_count": 1, "expert_shared_count": 1, "expert_weights_scale": 1.5},
                     moe=dict(experts=4, used=2, ff=16, shared=16, dense_lead=1, shared_key=False)),
    "bailingmoe": dict(output=True, meta={"expert_shared_count": 2, "expert_weights_norm": True, "expert_weights_scale": 1.2},
                       moe=dict(experts=4, used=2, ff=16, shared=32, shared_key=False)),
    "ernie4_5-moe": dict(o_bias=True, meta={"interleave_moe_layer_step": 1, "leading_dense_block_count": 1},
                         moe=dict(experts=4, used=2, ff=16, shared=24, dense_lead=1, probs_b=True)),
    # 専門家ごとに sigmoid（選ぶときのバイアス・共通の専門家・先頭のふつうの層・部分的な RoPE）
    "glm4moe": dict(qkv_bias=True, qk_norm="head", rope_dims=4, ffn_norm_name="post_attention_norm", output=True,
                    meta={"leading_dense_block_count": 1, "expert_shared_count": 1, "expert_weights_norm": True,
                          "expert_weights_scale": 2.5, "expert_gating_func": 2},
                    moe=dict(experts=4, used=2, ff=16, shared=16, dense_lead=1, probs_b=True, shared_key=False)),
    "dots1": dict(qk_norm="head", kv_heads=HEADS, output=True,
                  meta={"leading_dense_block_count": 1, "expert_shared_count": 1, "expert_weights_norm": True,
                        "expert_weights_scale": 2.0, "expert_gating_func": 2},
                  moe=dict(experts=4, used=2, ff=16, shared=16, dense_lead=1, probs_b=True, shared_key=False)),
    # q / k の正規化は RoPE のあと
    "hunyuan-moe": dict(qk_norm="head", moe=dict(experts=4, used=2, dense_sized=True, ff_key=True, shared=24)),
    # q / k 全体の正規化・部分的な RoPE・sigmoid
    "minimax-m2": dict(qk_norm="full", rope_dims=4, output=True, meta={"expert_gating_func": 2},
                       moe=dict(experts=4, used=2, dense_sized=True, ff_key=True, probs_b=True)),
    # 振り分けは層の入力から・ReLU の専門家
    "smallthinker": dict(output=True, meta={"expert_gating_func": 1, "expert_weights_scale": 1.0}, moe=dict(experts=4, used=2, ff=16)),
    # 直近だけを見る層があると、4 層ごとに最初の 1 層が全体を見て RoPE を使わない
    "smallthinker-swa": dict(arch="smallthinker", layers=5, meta={"attention.sliding_window": 16, "expert_gating_func": 2},
                             moe=dict(experts=4, used=2, ff=16)),
    # 専門家の組（2 組から 1 組を選び、その中から 2 つ）
    "bailingmoe2": dict(qkv="fused", qk_norm="head", output=True,
                        meta={"leading_dense_block_count": 1, "expert_shared_count": 1, "expert_weights_norm": True,
                              "expert_weights_scale": 2.5, "expert_gating_func": 2, "expert_group_count": 2,
                              "expert_group_used_count": 1},
                        moe=dict(experts=4, used=2, ff=16, shared=16, dense_lead=1, probs_b=True, shared_key=False)),
    # 直近だけを見る層だけ RoPE を使う（4 層ごとに最後の 1 層が全体を見る）
    "exaone-moe": dict(qk_norm="head", output=True, layers=5,
                       meta={"attention.sliding_window": 4, "leading_dense_block_count": 1, "expert_weights_norm": True,
                             "expert_weights_scale": 1.5, "expert_gating_func": 2},
                       moe=dict(experts=4, used=2, ff=16, shared=24, dense_lead=1, probs_b=True)),
    "hy_v3": dict(qk_norm="head", meta={"expert_weights_norm": True, "expert_weights_scale": 1.5},
                  moe=dict(experts=4, used=2, ff=16, shared=24, dense_lead=1, probs_b=True, probs_b_name="exp_probs_b")),
    "mellum": dict(qk_norm="head", output=True, moe=dict(experts=4, used=2, ff=16)),
    "mellum-swa": dict(arch="mellum", qk_norm="head", output=True, layers=5, meta={"attention.sliding_window": 4},
                       moe=dict(experts=4, used=2, ff=16)),
    # 注意の出力 × sigmoid(attn_gate · x)・前後の正規化・埋め込み × √d・4 層ごとに全体を見る層（RoPE なし）
    "afmoe": dict(qk_norm="head", post_norms=True, attn_gate=True, layers=5,
                  meta={"attention.sliding_window": 4, "leading_dense_block_count": 1, "expert_shared_count": 1,
                        "expert_gating_func": 2, "expert_weights_norm": True, "expert_weights_scale": 2.826},
                  moe=dict(experts=4, used=2, ff=16, shared=16, dense_lead=1, probs_b=True, shared_key=False)),
    # 注意のシンク・2 層ごとに直近だけを見る層・q k v o のバイアス・振り分けと専門家ごとのバイアス・gpt-oss の SwiGLU
    "gpt-oss": dict(qkv_bias=True, o_bias=True, ffn_norm_name="post_attention_norm", output=True, sinks=True, layers=4,
                    meta={"attention.sliding_window": 4},
                    moe=dict(experts=4, used=2, ff=16, router_bias=True, expert_bias=True)),
    # 注意のシンク・層ごとの直近を見る並びと RoPE の並び
    "flint": dict(qk_norm="head", output=True, sinks=True, layers=5,
                  meta={"attention.sliding_window": 4, "attention.sliding_window_pattern": [1, 1, 0, 1, 0],
                        "attention.rope_pattern": [1, 1, 0, 1, 1], "leading_dense_block_count": 1, "expert_shared_count": 1,
                        "expert_weights_norm": True, "expert_gating_func": 2, "expert_weights_scale": 1.5},
                  moe=dict(experts=4, used=2, ff=16, shared=24, dense_lead=1, probs_b=True)),
}


# 専門家の FFN の大きさが feed_forward_length のもの
DENSE_SIZED_EXPERTS = ("granitemoe", "olmoe")


def build(name, spec, path, seed):
    spec = {**BASE, **spec}
    arch = spec.get("arch", name)
    rng = np.random.default_rng(seed)
    layers = spec["layers"]
    head_dim = DIM // HEADS

    def mat(rows, cols, scale=0.35):
        return (rng.standard_normal((rows, cols)) * scale / np.sqrt(cols) * 4).astype(np.float32)

    def norm(size):
        return (1.0 + 0.2 * rng.standard_normal(size)).astype(np.float32)

    def bias(size):
        return (0.1 * rng.standard_normal(size)).astype(np.float32)

    if "per_layer_heads" in spec:
        heads, kv_heads = spec["per_layer_heads"]
    else:
        heads, kv_heads = [spec["heads"]] * layers, [spec["kv_heads"]] * layers
    ffs = spec.get("ff_per_layer", [FF] * layers)

    w = gguf.GGUFWriter(path, arch)
    w.add_name(f"tiny test model {seed}")
    w.add_context_length(CONTEXT)
    w.add_embedding_length(DIM)
    w.add_block_count(layers)
    if spec.get("ff_meta_double"):
        w.add_feed_forward_length(2 * FF)
    elif "ff_per_layer" in spec:
        w.add_array(f"{arch}.feed_forward_length", ffs)
    else:
        w.add_feed_forward_length(FF)
    if "per_layer_heads" in spec:
        w.add_array(f"{arch}.attention.head_count", heads)
        w.add_array(f"{arch}.attention.head_count_kv", kv_heads)
        w.add_key_length(head_dim)
        w.add_value_length(head_dim)
    else:
        w.add_head_count(heads[0])
        w.add_head_count_kv(kv_heads[0])
    if spec["norm"] == "rms":
        w.add_layer_norm_rms_eps(1e-6)
    else:
        w.add_layer_norm_eps(1e-5)
    w.add_rope_freq_base(10000.0)
    if spec["rope_dims"]:
        w.add_rope_dimension_count(spec["rope_dims"])
    if spec.get("rope_scaling"):
        kind, factor, original = spec["rope_scaling"]
        w.add_string(f"{arch}.rope.scaling.type", kind)
        w.add_float32(f"{arch}.rope.scaling.factor", factor)
        if original:
            w.add_uint32(f"{arch}.rope.scaling.original_context_length", original)
    w.add_file_type(0)
    moe = spec.get("moe")
    dense_sized = moe is not None and (arch in DENSE_SIZED_EXPERTS or moe.get("dense_sized"))
    if moe:
        w.add_uint32(f"{arch}.expert_count", moe["experts"])
        w.add_uint32(f"{arch}.expert_used_count", moe["used"])
        if not dense_sized or moe.get("ff_key"):
            w.add_uint32(f"{arch}.expert_feed_forward_length", FF if dense_sized else moe["ff"])
        if moe.get("shared") and moe.get("shared_key", True):
            w.add_uint32(f"{arch}.expert_shared_feed_forward_length", moe["shared"])
    for key, value in spec["meta"].items():
        full = f"{arch}.{key}"
        if isinstance(value, bool):
            w.add_bool(full, value)
        elif isinstance(value, list):
            w.add_array(full, value)
        elif isinstance(value, int):
            w.add_uint32(full, value)
        else:
            w.add_float32(full, value)
    tiny_vocab(w)

    w.add_tensor("token_embd.weight", mat(VOCAB, DIM, 1.0))
    if spec["pos"]:
        w.add_tensor("position_embd.weight", mat(CONTEXT, DIM, 1.0))
    if spec["output_norm"]:
        w.add_tensor("output_norm.weight", norm(DIM))
        if spec["norm_bias"]:
            w.add_tensor("output_norm.bias", bias(DIM))
    if spec["output"]:
        w.add_tensor("output.weight", mat(VOCAB, DIM, 1.0))
    if spec["output_bias"]:
        w.add_tensor("output.bias", bias(VOCAB))
    if spec.get("rope_freqs"):
        w.add_tensor("rope_freqs.weight", np.array([1.0, 1.5, 3.0, 8.0], dtype=np.float32)[: (spec["rope_dims"] or head_dim) // 2])
    if spec.get("rope_factors"):
        # LongRoPE（Phi-3.5・Phi-4 mini）: 学習した長さまでは short、それより長い文脈では long の割り算
        pairs = (spec["rope_dims"] or head_dim) // 2
        w.add_tensor("rope_factors_short.weight", np.array([1.0, 1.1, 1.4, 2.0], dtype=np.float32)[:pairs])
        w.add_tensor("rope_factors_long.weight", np.array([1.0, 2.5, 6.0, 15.0], dtype=np.float32)[:pairs])
    for i in range(layers):
        p = f"blk.{i}."
        q, kv, ff = heads[i] * head_dim, kv_heads[i] * head_dim, ffs[i]
        if spec["pre_norms"] and spec["attn_norm"]:
            w.add_tensor(p + "attn_norm.weight", norm(DIM))
            if spec["norm_bias"]:
                w.add_tensor(p + "attn_norm.bias", bias(DIM))
            if spec.get("attn_norm_2"):
                w.add_tensor(p + "attn_norm_2.weight", norm(DIM))
                w.add_tensor(p + "attn_norm_2.bias", bias(DIM))
        if spec["qkv"] == "fused":
            w.add_tensor(p + "attn_qkv.weight", mat(q + 2 * kv, DIM))
            if spec["qkv_bias"]:
                w.add_tensor(p + "attn_qkv.bias", bias(q + 2 * kv))
        else:
            w.add_tensor(p + "attn_q.weight", mat(q, DIM))
            w.add_tensor(p + "attn_k.weight", mat(kv, DIM))
            w.add_tensor(p + "attn_v.weight", mat(kv, DIM))
            if spec["qkv_bias"]:
                w.add_tensor(p + "attn_q.bias", bias(q))
                w.add_tensor(p + "attn_k.bias", bias(kv))
                w.add_tensor(p + "attn_v.bias", bias(kv))
        w.add_tensor(p + "attn_output.weight", mat(DIM, q))
        if spec["o_bias"]:
            w.add_tensor(p + "attn_output.bias", bias(DIM))
        if spec.get("attn_gate"):
            w.add_tensor(p + "attn_gate.weight", mat(q, DIM))
        if spec.get("sinks"):
            w.add_tensor(p + "attn_sinks.weight", (0.8 * rng.standard_normal(heads[i])).astype(np.float32))
        if spec["qk_norm"] == "head":
            w.add_tensor(p + "attn_q_norm.weight", norm(head_dim))
            w.add_tensor(p + "attn_k_norm.weight", norm(head_dim))
        elif spec["qk_norm"] == "head_w":
            w.add_tensor(p + "attn_q_norm.weight", norm((heads[i], head_dim)))
            w.add_tensor(p + "attn_k_norm.weight", norm((kv_heads[i], head_dim)))
        elif spec["qk_norm"] == "full":
            w.add_tensor(p + "attn_q_norm.weight", norm(q))
            w.add_tensor(p + "attn_k_norm.weight", norm(kv))
        if spec["post_norms"]:
            w.add_tensor(p + "post_attention_norm.weight", norm(DIM))
            w.add_tensor(p + "post_ffw_norm.weight", norm(DIM))
        if spec["pre_norms"] and spec["ffn_norm"]:
            w.add_tensor(p + spec["ffn_norm_name"] + ".weight", norm(DIM))
            if spec["norm_bias"]:
                w.add_tensor(p + spec["ffn_norm_name"] + ".bias", bias(DIM))
        # every: (層の番号 + 1) が every の倍数の層だけ専門家（Llama 4 の interleave_moe_layer_step）
        if moe and i >= moe.get("dense_lead", 0) and (i + 1) % moe.get("every", 1) == 0:
            e, f = moe["experts"], (ff if dense_sized else moe["ff"])
            w.add_tensor(p + "ffn_gate_inp.weight", mat(e, DIM))
            if moe.get("router_bias"):
                w.add_tensor(p + "ffn_gate_inp.bias", bias(e))
            if moe.get("probs_b"):
                w.add_tensor(p + moe.get("probs_b_name", "exp_probs_b.bias"), (0.3 * rng.standard_normal(e)).astype(np.float32))
            if moe.get("merged"):
                w.add_tensor(p + "ffn_gate_up_exps.weight", np.stack([np.concatenate([mat(f, DIM), mat(f, DIM)]) for _ in range(e)]))
            else:
                w.add_tensor(p + "ffn_gate_exps.weight", np.stack([mat(f, DIM) for _ in range(e)]))
                w.add_tensor(p + "ffn_up_exps.weight", np.stack([mat(f, DIM) for _ in range(e)]))
            w.add_tensor(p + "ffn_down_exps.weight", np.stack([mat(DIM, f) for _ in range(e)]))
            if moe.get("expert_bias"):
                w.add_tensor(p + "ffn_gate_exps.bias", (0.1 * rng.standard_normal((e, f))).astype(np.float32))
                w.add_tensor(p + "ffn_up_exps.bias", (0.1 * rng.standard_normal((e, f))).astype(np.float32))
                w.add_tensor(p + "ffn_down_exps.bias", (0.1 * rng.standard_normal((e, DIM))).astype(np.float32))
            if moe.get("shared") and moe.get("shared_fused"):
                # gate と up を 1 つにまとめた共通の専門家（[2 × sf][d]: 前半が gate、後半が up。Granite 4.1）
                sf = moe["shared"]
                w.add_tensor(p + "ffn_up_shexp.weight", np.concatenate([mat(sf, DIM), mat(sf, DIM)]))
                w.add_tensor(p + "ffn_down_shexp.weight", mat(DIM, sf))
            elif moe.get("shared"):
                sf = moe["shared"]
                w.add_tensor(p + "ffn_gate_shexp.weight", mat(sf, DIM))
                w.add_tensor(p + "ffn_up_shexp.weight", mat(sf, DIM))
                w.add_tensor(p + "ffn_down_shexp.weight", mat(DIM, sf))
                if moe.get("shared_gate"):
                    w.add_tensor(p + "ffn_gate_inp_shexp.weight", (0.5 * rng.standard_normal(DIM)).astype(np.float32))
            continue
        if spec["ffn"] == "gated":
            w.add_tensor(p + "ffn_gate.weight", mat(ff, DIM))
            w.add_tensor(p + "ffn_up.weight", mat(ff, DIM))
        elif spec["ffn"] == "fused":
            w.add_tensor(p + "ffn_up.weight", mat(2 * ff, DIM))
        else:
            w.add_tensor(p + "ffn_up.weight", mat(ff, DIM))
            if spec["ffn_bias"]:
                w.add_tensor(p + "ffn_up.bias", bias(ff))
        w.add_tensor(p + "ffn_down.weight", mat(DIM, ff))
        if spec["ffn_bias"]:
            w.add_tensor(p + "ffn_down.bias", bias(DIM))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def build_gemma4(path, seed):
    """Gemma 4（E2B / E4B の形）: 層ごとに違うヘッドの大きさ・FFN、KV の共有、層ごとの入力、v の正規化"""
    rng = np.random.default_rng(seed)
    layers, full_head, swa_head, ple = 6, 16, 8, 8
    pattern = [True, False, True, False, True, False]
    ffs = [64, 64, 64, 64, 96, 96]
    shared = 2

    def mat(rows, cols, scale=0.35):
        return (rng.standard_normal((rows, cols)) * scale / np.sqrt(cols) * 4).astype(np.float32)

    def norm(size):
        return (1.0 + 0.2 * rng.standard_normal(size)).astype(np.float32)

    arch = "gemma4"
    w = gguf.GGUFWriter(path, arch)
    w.add_name(f"tiny test model {seed}")
    w.add_context_length(CONTEXT)
    w.add_embedding_length(DIM)
    w.add_block_count(layers)
    w.add_array(f"{arch}.feed_forward_length", ffs)
    w.add_head_count(HEADS)
    w.add_head_count_kv(1)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(1000000.0)
    w.add_float32(f"{arch}.rope.freq_base_swa", 10000.0)
    w.add_key_length(full_head)
    w.add_value_length(full_head)
    w.add_uint32(f"{arch}.attention.key_length_swa", swa_head)
    w.add_uint32(f"{arch}.attention.value_length_swa", swa_head)
    w.add_uint32(f"{arch}.rope.dimension_count", full_head)
    w.add_uint32(f"{arch}.rope.dimension_count_swa", swa_head)
    w.add_float32(f"{arch}.final_logit_softcapping", 4.0)
    w.add_uint32(f"{arch}.attention.sliding_window", 5)
    w.add_array(f"{arch}.attention.sliding_window_pattern", pattern)
    w.add_uint32(f"{arch}.attention.shared_kv_layers", shared)
    w.add_uint32(f"{arch}.embedding_length_per_layer_input", ple)
    w.add_file_type(0)
    tiny_vocab(w)

    w.add_tensor("token_embd.weight", mat(VOCAB, DIM, 1.0))
    w.add_tensor("output_norm.weight", norm(DIM))
    w.add_tensor("per_layer_token_embd.weight", mat(VOCAB, ple * layers, 1.0))
    w.add_tensor("per_layer_model_proj.weight", mat(ple * layers, DIM))
    w.add_tensor("per_layer_proj_norm.weight", norm(ple))
    # 全体を見る層の周波数の割り算（一部の次元は回さない）
    w.add_tensor("rope_freqs.weight", np.array([1, 1, 1, 2, 4, 1e30, 1e30, 1e30], dtype=np.float32))
    for i in range(layers):
        p = f"blk.{i}."
        head = swa_head if pattern[i] else full_head
        q, kv = HEADS * head, head
        owns = i < layers - shared
        w.add_tensor(p + "attn_norm.weight", norm(DIM))
        w.add_tensor(p + "attn_q.weight", mat(q, DIM))
        w.add_tensor(p + "attn_q_norm.weight", norm(head))
        if owns:
            w.add_tensor(p + "attn_k.weight", mat(kv, DIM))
            w.add_tensor(p + "attn_k_norm.weight", norm(head))
            if i != 0:   # 層 0 は v が無い（k を使う）
                w.add_tensor(p + "attn_v.weight", mat(kv, DIM))
        w.add_tensor(p + "attn_output.weight", mat(DIM, q))
        w.add_tensor(p + "post_attention_norm.weight", norm(DIM))
        w.add_tensor(p + "ffn_norm.weight", norm(DIM))
        w.add_tensor(p + "ffn_gate.weight", mat(ffs[i], DIM))
        w.add_tensor(p + "ffn_up.weight", mat(ffs[i], DIM))
        w.add_tensor(p + "ffn_down.weight", mat(DIM, ffs[i]))
        w.add_tensor(p + "post_ffw_norm.weight", norm(DIM))
        w.add_tensor(p + "inp_gate.weight", mat(ple, DIM))
        w.add_tensor(p + "proj.weight", mat(DIM, ple))
        w.add_tensor(p + "post_norm.weight", norm(DIM))
        w.add_tensor(p + "layer_output_scale.weight", np.array([0.5 + 0.1 * i], dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def add_moe_meta(w, arch, moe):
    w.add_uint32(f"{arch}.expert_count", moe["experts"])
    w.add_uint32(f"{arch}.expert_used_count", moe["used"])
    w.add_uint32(f"{arch}.expert_feed_forward_length", moe["ff"])
    if moe.get("shared"):
        w.add_uint32(f"{arch}.expert_shared_feed_forward_length", moe["shared"])
    for key, value in moe.get("meta", {}).items():
        if isinstance(value, bool):
            w.add_bool(f"{arch}.{key}", value)
        elif isinstance(value, int):
            w.add_uint32(f"{arch}.{key}", value)
        else:
            w.add_float32(f"{arch}.{key}", value)


def add_moe_ffn(w, rng, p, moe, mat):
    """専門家の FFN の重み（LFM2・Qwen3.5 の形の MoE）"""
    e, f = moe["experts"], moe["ff"]
    w.add_tensor(p + "ffn_gate_inp.weight", mat(e, DIM))
    if moe.get("probs_b"):
        w.add_tensor(p + "exp_probs_b.bias", (0.3 * rng.standard_normal(e)).astype(np.float32))
    if moe.get("merged"):
        w.add_tensor(p + "ffn_gate_up_exps.weight", np.stack([np.concatenate([mat(f, DIM), mat(f, DIM)]) for _ in range(e)]))
    else:
        w.add_tensor(p + "ffn_gate_exps.weight", np.stack([mat(f, DIM) for _ in range(e)]))
        w.add_tensor(p + "ffn_up_exps.weight", np.stack([mat(f, DIM) for _ in range(e)]))
    w.add_tensor(p + "ffn_down_exps.weight", np.stack([mat(DIM, f) for _ in range(e)]))
    if moe.get("shared"):
        sf = moe["shared"]
        w.add_tensor(p + "ffn_gate_shexp.weight", mat(sf, DIM))
        w.add_tensor(p + "ffn_up_shexp.weight", mat(sf, DIM))
        w.add_tensor(p + "ffn_down_shexp.weight", mat(DIM, sf))
        if moe.get("shared_gate"):
            w.add_tensor(p + "ffn_gate_inp_shexp.weight", (0.5 * rng.standard_normal(DIM)).astype(np.float32))


def build_lfm2(path, seed, arch="lfm2", moe=None):
    """LFM2: 注意の層と、短い畳み込みの層が混ざる（KV のヘッドが 0 の層が畳み込み）。moe があれば先頭の層のほかは MoE"""
    rng = np.random.default_rng(seed)
    layers, length = 4, 3
    kv_heads = [0, 0, KV_HEADS, 0]
    head_dim = DIM // HEADS

    def mat(rows, cols, scale=0.35):
        return (rng.standard_normal((rows, cols)) * scale / np.sqrt(cols) * 4).astype(np.float32)

    def norm(size):
        return (1.0 + 0.2 * rng.standard_normal(size)).astype(np.float32)

    w = gguf.GGUFWriter(path, arch)
    w.add_name(f"tiny test model {seed}")
    w.add_context_length(CONTEXT)
    w.add_embedding_length(DIM)
    w.add_block_count(layers)
    w.add_feed_forward_length(FF)
    w.add_head_count(HEADS)
    w.add_array(f"{arch}.attention.head_count_kv", kv_heads)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(1000000.0)
    w.add_uint32(f"{arch}.shortconv.l_cache", length)
    if moe:
        add_moe_meta(w, arch, moe)
    w.add_file_type(0)
    tiny_vocab(w)
    w.add_tensor("token_embd.weight", mat(VOCAB, DIM, 1.0))
    w.add_tensor("token_embd_norm.weight", norm(DIM))
    for i in range(layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", norm(DIM))
        if kv_heads[i] == 0:
            w.add_tensor(p + "shortconv.conv.weight", (0.5 * rng.standard_normal((DIM, length))).astype(np.float32))
            w.add_tensor(p + "shortconv.in_proj.weight", mat(3 * DIM, DIM))
            w.add_tensor(p + "shortconv.out_proj.weight", mat(DIM, DIM))
        else:
            kv = kv_heads[i] * head_dim
            w.add_tensor(p + "attn_q.weight", mat(DIM, DIM))
            w.add_tensor(p + "attn_k.weight", mat(kv, DIM))
            w.add_tensor(p + "attn_v.weight", mat(kv, DIM))
            w.add_tensor(p + "attn_q_norm.weight", norm(head_dim))
            w.add_tensor(p + "attn_k_norm.weight", norm(head_dim))
            w.add_tensor(p + "attn_output.weight", mat(DIM, DIM))
        w.add_tensor(p + "ffn_norm.weight", norm(DIM))
        if moe and i >= moe.get("dense_lead", 0):
            add_moe_ffn(w, rng, p, moe, mat)
            continue
        w.add_tensor(p + "ffn_gate.weight", mat(FF, DIM))
        w.add_tensor(p + "ffn_up.weight", mat(FF, DIM))
        w.add_tensor(p + "ffn_down.weight", mat(DIM, FF))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def build_qwen35(path, seed, arch="qwen35", moe=None):
    """Qwen3.5: 3 層ごとに Gated DeltaNet（線形の注意 + 状態）、4 層目が普通の注意（出力にゲート、部分的な RoPE）。
    moe があれば、どの層の FFN も MoE"""
    rng = np.random.default_rng(seed)
    layers, interval = 5, 4
    head_dim, rot = 8, 4
    k_dim, k_heads, v_heads, conv = 8, 2, 4, 4
    v_dim = k_dim
    inner = v_heads * v_dim
    conv_dim = 2 * k_heads * k_dim + inner

    def mat(rows, cols, scale=0.35):
        return (rng.standard_normal((rows, cols)) * scale / np.sqrt(cols) * 4).astype(np.float32)

    def norm(size):
        return (1.0 + 0.2 * rng.standard_normal(size)).astype(np.float32)

    w = gguf.GGUFWriter(path, arch)
    w.add_name(f"tiny test model {seed}")
    w.add_context_length(CONTEXT)
    w.add_embedding_length(DIM)
    w.add_block_count(layers)
    w.add_feed_forward_length(FF)
    w.add_head_count(HEADS)
    w.add_head_count_kv(KV_HEADS)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_rope_dimension_count(rot)
    w.add_array(f"{arch}.rope.dimension_sections", [1, 1, 0, 0])
    w.add_rope_freq_base(10000.0)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_uint32(f"{arch}.ssm.conv_kernel", conv)
    w.add_uint32(f"{arch}.ssm.state_size", k_dim)
    w.add_uint32(f"{arch}.ssm.group_count", k_heads)
    w.add_uint32(f"{arch}.ssm.time_step_rank", v_heads)
    w.add_uint32(f"{arch}.ssm.inner_size", inner)
    w.add_uint32(f"{arch}.full_attention_interval", interval)
    if moe:
        add_moe_meta(w, arch, moe)
    w.add_file_type(0)
    tiny_vocab(w)
    w.add_tensor("token_embd.weight", mat(VOCAB, DIM, 1.0))
    w.add_tensor("output_norm.weight", norm(DIM))
    for i in range(layers):
        p = f"blk.{i}."
        w.add_tensor(p + "attn_norm.weight", norm(DIM))
        w.add_tensor(p + "post_attention_norm.weight", norm(DIM))
        if (i + 1) % interval != 0:
            w.add_tensor(p + "attn_qkv.weight", mat(conv_dim, DIM))
            w.add_tensor(p + "attn_gate.weight", mat(inner, DIM))
            w.add_tensor(p + "ssm_conv1d.weight", (0.5 * rng.standard_normal((conv_dim, conv))).astype(np.float32))
            w.add_tensor(p + "ssm_dt.bias", (0.3 * rng.standard_normal(v_heads)).astype(np.float32))
            w.add_tensor(p + "ssm_a", (-np.exp(0.5 * rng.standard_normal(v_heads))).astype(np.float32))
            w.add_tensor(p + "ssm_beta.weight", mat(v_heads, DIM))
            w.add_tensor(p + "ssm_alpha.weight", mat(v_heads, DIM))
            w.add_tensor(p + "ssm_norm.weight", norm(v_dim))
            w.add_tensor(p + "ssm_out.weight", mat(DIM, inner))
        else:
            w.add_tensor(p + "attn_q.weight", mat(2 * HEADS * head_dim, DIM))
            w.add_tensor(p + "attn_k.weight", mat(KV_HEADS * head_dim, DIM))
            w.add_tensor(p + "attn_v.weight", mat(KV_HEADS * head_dim, DIM))
            w.add_tensor(p + "attn_q_norm.weight", norm(head_dim))
            w.add_tensor(p + "attn_k_norm.weight", norm(head_dim))
            w.add_tensor(p + "attn_output.weight", mat(DIM, HEADS * head_dim))
        if moe:
            add_moe_ffn(w, rng, p, moe, mat)
            continue
        w.add_tensor(p + "ffn_gate.weight", mat(FF, DIM))
        w.add_tensor(p + "ffn_up.weight", mat(FF, DIM))
        w.add_tensor(p + "ffn_down.weight", mat(DIM, FF))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


SPECIAL = {"gemma4": build_gemma4, "lfm2": build_lfm2, "qwen35": build_qwen35}

# 特別な形の MoE（SPECIAL の形に専門家を足したもの）
SPECIAL_MOE = {
    "lfm2moe": lambda path, seed: build_lfm2(path, seed, arch="lfm2moe", moe=dict(
        experts=4, used=2, ff=16, probs_b=True, dense_lead=1, meta={"leading_dense_block_count": 1, "expert_gating_func": 2})),
    "qwen35moe": lambda path, seed: build_qwen35(path, seed, arch="qwen35moe", moe=dict(
        experts=4, used=2, ff=16, shared=24, shared_gate=True, merged=True)),
}

# さらにあとから足した MoE の構造（前の構造の乱数の種とトークンを変えないよう、いちばん後ろに並べる）
MORE_MOE_SPECS = {
    # 前後の正規化・層ごとの直近を見る並び（RoPE はその層だけ）・共通の専門家・選ぶときのバイアス・sigmoid
    "kolibri1": dict(qk_norm="head", post_norms=True, output=True, layers=5,
                     meta={"attention.sliding_window": 4, "attention.sliding_window_pattern": [1, 1, 0, 1, 0],
                           "expert_shared_count": 1, "expert_weights_norm": True, "expert_gating_func": 2},
                     moe=dict(experts=4, used=2, ff=16, shared=24, probs_b=True)),
    # 層ごとの直近を見る並び（RoPE はその層だけ）・SiLU の前の gate に上限（swiglu_clamp_exp）
    "maple": dict(qk_norm="head", output=True, layers=5,
                  meta={"attention.sliding_window": 4, "attention.sliding_window_pattern": [1, 1, 0, 1, 0],
                        "swiglu_clamp_exp": 0.5},
                  moe=dict(experts=4, used=2, ff=16)),
    # Phi-3.5-MoE: RMSNorm にバイアス・q k v o と出力のバイアス・LongRoPE（短い文脈なので short の割り算）。
    # llama.cpp は文脈の長さを 256 の倍数に切り上げる（64 → 256）ので、学習した長さは 256 にする
    "phimoe": dict(norm_bias=True, qkv_bias=True, o_bias=True, output=True, output_bias=True, rope_factors=True,
                   meta={"rope.scaling.attn_factor": 1.19, "rope.scaling.original_context_length": 256},
                   moe=dict(experts=4, used=2, dense_sized=True)),
    # Phi-3 の LongRoPE: 文脈が学習した長さを超えなければ short、超えれば long の割り算と、cos / sin × attn_factor
    # （llama.cpp の文脈は 256 に切り上げられるので、学習した長さ 256 なら short、32 なら long）
    "phi3-longrope": dict(arch="phi3", qkv="fused", ffn="fused", output=True, rope_factors=True,
                          meta={"rope.scaling.attn_factor": 1.19, "rope.scaling.original_context_length": 256}),
    "phi3-longrope-long": dict(arch="phi3", qkv="fused", ffn="fused", output=True, rope_factors=True,
                               meta={"rope.scaling.attn_factor": 1.19, "rope.scaling.original_context_length": 32}),
    # Granite 4.1（granite_swa）: Granite の倍率・注意のシンク・直近を見る並びと RoPE の並び・
    # gate と up をまとめた共通の専門家
    "granite_swa": dict(o_bias=True, sinks=True, layers=5,
                        meta={"logit_scale": 4.0, "residual_scale": 0.5, "embedding_scale": 3.0, "attention.scale": 0.3,
                              "attention.sliding_window": 4, "attention.sliding_window_pattern": [1, 1, 0, 1, 0],
                              "attention.rope_pattern": [1, 1, 0, 1, 1]},
                        moe=dict(experts=4, used=2, dense_sized=True, shared=24, shared_fused=True)),
    # Cohere2 MoE: 注意と FFN を同じ LayerNorm の出力から・4 層ごとに最初の 1 層が全体を見る・先頭のふつうの層・
    # (専門家 + 共通の専門家) × 0.5・logits × logit_scale
    "cohere2moe": dict(norm="layer", ffn_norm=False, output=True, layers=5,
                       meta={"logit_scale": 0.5, "attention.sliding_window": 4, "leading_dense_block_count": 1,
                             "expert_shared_count": 1, "expert_weights_norm": True, "expert_gating_func": 2,
                             "expert_weights_scale": 1.5},
                       moe=dict(experts=4, used=2, ff=16, shared=24, dense_lead=1)),
    # DBRX: LayerNorm（バイアスなし）・q k v をまとめた射影の値を ±clamp_kqv に抑える・FFN の前の正規化は attn_output_norm
    "dbrx": dict(norm="layer", qkv="fused", output=True, ffn_norm_name="attn_output_norm",
                 meta={"attention.clamp_kqv": 0.8}, moe=dict(experts=4, used=2, dense_sized=True)),
    # Llama 4: 2 層ごとに専門家（sigmoid で 1 つ、重みは FFN の入力に・共通の専門家）・4 層ごとに RoPE なし・
    # RoPE を使う層は q・k を重みのない RMSNorm で（RoPE のあと）
    "llama4": dict(output=True, layers=5, meta={"interleave_moe_layer_step": 2},
                   moe=dict(experts=4, used=1, ff=16, shared=16, shared_key=False, every=2)),
}


def reference_or_error(path, tokens):
    """llama.cpp で読めなければ、その理由（読み込みのログ）を返す"""
    try:
        return reference_logits(path, tokens, CONTEXT), None
    except Exception:  # noqa: BLE001
        tool = os.environ.get("LLAMA_DUMP_LOGITS")
        if tool:
            result = subprocess.run([tool, path, str(CONTEXT)] + [str(t) for t in tokens], capture_output=True,
                                    env={**os.environ, "DUMP_VERBOSE": "1"})
        else:
            code = ("import llama_cpp,sys; llama_cpp.Llama(sys.argv[1], n_ctx=64, verbose=True)")
            result = subprocess.run([sys.executable, "-c", code, path], capture_output=True)
        log = result.stderr.decode("utf-8", "replace")
        lines = [line for line in log.splitlines() if "error" in line or "missing" in line or "failed" in line]
        return None, "\n".join(lines[-6:])


def main():
    every = list(SPECS) + list(SPECIAL) + list(MOE_SPECS) + list(SPECIAL_MOE) + list(MORE_MOE_SPECS)
    names = sys.argv[1:] or every
    rng = np.random.default_rng(7)
    failed = []
    for index, name in enumerate(every):
        tokens = [1] + [int(t) for t in rng.integers(3, VOCAB, size=13)]
        if name not in names:
            continue
        path = os.path.join(OUT, f"tiny-{name}.gguf")
        if name in SPECIAL or name in SPECIAL_MOE:
            {**SPECIAL, **SPECIAL_MOE}[name](path, seed=2000 + index)
        else:
            build(name, {**SPECS, **MOE_SPECS, **MORE_MOE_SPECS}[name], path, seed=2000 + index)
        logits, error = reference_or_error(path, tokens)
        if logits is None:
            failed.append(name)
            print(f"tiny-{name}: llama.cpp failed\n{error}")
            os.remove(path)
            continue
        with open(os.path.join(OUT, f"tiny-{name}.json"), "w") as f:
            json.dump({"tokens": tokens, "vocab": VOCAB, "logits": b64(logits)}, f)
        print(f"tiny-{name}: {os.path.getsize(path)} bytes, logits std {logits.std():.3f}")
    if failed:
        print("failed:", " ".join(failed))
        return 1
    if "gemma4" in names:
        check_gemma4()
    return 0



# ---- Gemma 4 の計算を numpy で（llama.cpp の gemma4.cpp と同じ流れ）----

def gemma4_numpy(path, tokens, f16_gelu):
    """f16_gelu: llama.cpp と同じく GELU を半精度の表で計算する（False なら正確な式）"""
    reader = gguf.GGUFReader(path)
    T = {t.name: np.array(t.data, dtype=np.float32).reshape([int(d) for d in reversed(t.shape)]) for t in reader.tensors}

    def field(key):
        f = reader.fields[key]
        values = [f.parts[i][0] for i in f.data]
        return values if len(values) > 1 else values[0]

    arch = "gemma4"
    layers = int(field(f"{arch}.block_count"))
    d = int(field(f"{arch}.embedding_length"))
    heads = int(field(f"{arch}.attention.head_count"))
    eps = float(field(f"{arch}.attention.layer_norm_rms_epsilon"))
    pattern = [bool(v) for v in field(f"{arch}.attention.sliding_window_pattern")]
    window = int(field(f"{arch}.attention.sliding_window"))
    shared = int(field(f"{arch}.attention.shared_kv_layers"))
    ple = int(field(f"{arch}.embedding_length_per_layer_input"))
    cap = float(field(f"{arch}.final_logit_softcapping"))
    base_full = float(field(f"{arch}.rope.freq_base"))
    base_swa = float(field(f"{arch}.rope.freq_base_swa"))
    factors = T["rope_freqs.weight"]
    n = len(tokens)

    def rms(x, w=None):
        y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        return y * w if w is not None else y

    def gelu(x):
        exact = lambda v: 0.5 * v * (1 + np.tanh(np.float32(0.7978845608028654) * v * (1 + np.float32(0.044715) * v * v)))
        if not f16_gelu:
            return exact(x).astype(np.float32)
        y = exact(x.astype(np.float16).astype(np.float32)).astype(np.float16).astype(np.float32)
        y = np.where(x <= -10, 0, y)
        return np.where(x >= 10, x, y).astype(np.float32)

    def rope(v, base, use_factors):
        # v: [n, heads, size]（NEOX: 前半と後半を組にする）
        size = v.shape[-1]
        half = size // 2
        freq = base ** (-2 * np.arange(half) / size)
        if use_factors:
            freq = freq / factors[:half]
        theta = np.arange(n)[:, None] * freq[None, :]
        cos, sin = np.cos(theta)[:, None, :], np.sin(theta)[:, None, :]
        a, b = v[..., :half], v[..., half:]
        return np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1).astype(np.float32)

    x = T["token_embd.weight"][tokens] * np.float32(np.sqrt(d))
    # 層ごとの入力
    proj = (x @ T["per_layer_model_proj.weight"].T) / np.float32(np.sqrt(d))
    proj = rms(proj.reshape(n, layers, ple), T["per_layer_proj_norm.weight"])
    table = T["per_layer_token_embd.weight"][tokens].reshape(n, layers, ple) * np.float32(np.sqrt(ple))
    inputs = (proj + table) / np.float32(np.sqrt(2))

    cache = {}
    own = layers - shared
    for i in range(layers):
        p = f"blk.{i}."
        swa = pattern[i]
        h = rms(x, T[p + "attn_norm.weight"])
        q = (h @ T[p + "attn_q.weight"].T).reshape(n, heads, -1)
        size = q.shape[-1]
        q = rope(rms(q, T[p + "attn_q_norm.weight"]), base_swa if swa else base_full, not swa)
        if i < own:
            k = (h @ T[p + "attn_k.weight"].T).reshape(n, -1, size)
            v = (h @ T[p + "attn_v.weight"].T).reshape(n, -1, size) if (p + "attn_v.weight") in T else k.copy()
            k = rope(rms(k, T[p + "attn_k_norm.weight"]), base_swa if swa else base_full, not swa)
            v = rms(v)
            cache[i] = (k, v)
            source = i
        else:
            source = own - (2 if swa else 1)
        k, v = cache[source]
        groups = heads // k.shape[1]
        out = np.zeros((n, heads, size), dtype=np.float32)
        for head in range(heads):
            kk, vv = k[:, head // groups], v[:, head // groups]
            scores = q[:, head] @ kk.T          # 倍率は 1
            for t in range(n):
                first = max(0, t - window + 1) if swa else 0
                mask = np.full(n, -np.inf, dtype=np.float32)
                mask[first:t + 1] = 0
                row = scores[t] + mask
                row = np.exp(row - row.max())
                out[t, head] = (row / row.sum()) @ vv
        attn = out.reshape(n, -1) @ T[p + "attn_output.weight"].T
        attn_out = rms(attn, T[p + "post_attention_norm.weight"]) + x
        f = rms(attn_out, T[p + "ffn_norm.weight"])
        g = gelu(f @ T[p + "ffn_gate.weight"].T) * (f @ T[p + "ffn_up.weight"].T)
        f = rms(g @ T[p + "ffn_down.weight"].T, T[p + "post_ffw_norm.weight"])
        cur = f + attn_out
        gate = gelu(cur @ T[p + "inp_gate.weight"].T) * inputs[:, i]
        cur = cur + rms(gate @ T[p + "proj.weight"].T, T[p + "post_norm.weight"])
        x = (cur * T[p + "layer_output_scale.weight"][0]).astype(np.float32)
    logits = rms(x, T["output_norm.weight"]) @ T["token_embd.weight"].T
    return (cap * np.tanh(logits / cap)).astype(np.float32)


def check_gemma4():
    path = os.path.join(OUT, "tiny-gemma4.gguf")
    ref = json.load(open(os.path.join(OUT, "tiny-gemma4.json")))
    tokens = ref["tokens"]
    llama = np.frombuffer(__import__("base64").b64decode(ref["logits"]), dtype=np.float32).reshape(len(tokens), -1)
    emulated = gemma4_numpy(path, tokens, f16_gelu=True)
    exact = gemma4_numpy(path, tokens, f16_gelu=False)
    print("numpy (半精度の GELU) と llama.cpp の差:", float(np.abs(emulated - llama).max()))
    print("numpy (正確な GELU) と llama.cpp の差:", float(np.abs(exact - llama).max()))
    ref["exact"] = b64(exact)
    json.dump(ref, open(os.path.join(OUT, "tiny-gemma4.json"), "w"))


if __name__ == "__main__":
    sys.exit(main())
