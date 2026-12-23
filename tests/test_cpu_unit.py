"""CPU-only unit tests for vdna CUDW v2 packing, binary header inspection, and HTTP/client serving."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pack_borzoi  # noqa: E402
import pack_enformer  # noqa: E402
import pack_evo2  # noqa: E402
from vdna.batch import read_fasta, read_prompts_csv  # noqa: E402
from vdna.client import VDnaClient  # noqa: E402
from vdna.pool import VDnaWorkerPool  # noqa: E402
from vdna.serve import create_server  # noqa: E402


def _make_tiny_hf_checkpoint(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    H, D_mlp, V, S = 128, 256, 512, 16
    cfg = {
        "model_type": "striped_hyena2",
        "_source_config": "evo2-tiny.yml",
        "vocab_size": V,
        "hidden_size": H,
        "num_hidden_layers": 4,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "intermediate_size": D_mlp,
        "attn_layer_idxs": [3],
        "hcs_layer_idxs": [0],
        "hcm_layer_idxs": [1],
        "hcl_layer_idxs": [2],
        "short_filter_length": 3,
        "hcs_filter_length": 7,
        "hcm_filter_length": 128,
        "state_size": S,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_scaling": {"rope_type": "linear", "factor": 4.0},
        "max_position_embeddings": 8192,
        "tie_word_embeddings": True,
        "use_fp8_input_projections": True,
    }
    (dst / "config.json").write_text(json.dumps(cfg))
    sd = {
        "model.embed_tokens.weight": torch.randn(V, H, dtype=torch.bfloat16),
        "model.norm.weight": torch.ones(H, dtype=torch.bfloat16),
    }
    for i in range(4):
        p = f"model.layers.{i}."
        sd[p + "pre_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        sd[p + "post_norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        sd[p + "mlp.l1.weight"] = torch.randn(D_mlp, H, dtype=torch.bfloat16)
        sd[p + "mlp.l2.weight"] = torch.randn(D_mlp, H, dtype=torch.bfloat16)
        sd[p + "mlp.l3.weight"] = torch.randn(H, D_mlp, dtype=torch.bfloat16)
        if i == 3:
            sd[p + "mixer.qkv_proj.weight"] = torch.randn(3 * H, H, dtype=torch.bfloat16)
            sd[p + "mixer.o_proj.weight"] = torch.randn(H, H, dtype=torch.bfloat16)
            sd[p + "mixer.o_proj.bias"] = torch.zeros(H, dtype=torch.bfloat16)
        else:
            sd[p + "mixer.in_proj.weight"] = torch.randn(3 * H, H).clamp(-448, 448).to(torch.float8_e4m3fn)
            sd[p + "mixer.in_proj.weight_scale"] = torch.tensor([0.01], dtype=torch.float32)
            sd[p + "mixer.in_proj.input_scale"] = torch.tensor([0.02], dtype=torch.float32)
            sd[p + "mixer.short_filter.weight"] = torch.randn(3 * H, 1, 3, dtype=torch.bfloat16)
            sd[p + "mixer.out_proj.weight"] = torch.randn(H, H, dtype=torch.bfloat16)
            sd[p + "mixer.out_proj.bias"] = torch.zeros(H, dtype=torch.bfloat16)
            if i == 0:
                sd[p + "mixer.conv.weight"] = torch.randn(H, 1, 7, dtype=torch.bfloat16)
            elif i == 1:
                sd[p + "mixer.conv.weight"] = torch.randn(H, 1, 128, dtype=torch.bfloat16)
                sd[p + "mixer.D"] = torch.ones(H, dtype=torch.bfloat16)
            else:
                sd[p + "mixer.log_poles"] = -torch.rand(H, S, 1, dtype=torch.float32)
                sd[p + "mixer.residues"] = torch.randn(H, S, dtype=torch.float32)
                sd[p + "mixer.D"] = torch.ones(H, dtype=torch.bfloat16)
    save_file(sd, str(dst / "model.safetensors"))

    surg = dst / "surgery"
    surg.mkdir()
    (surg / "surgery.json").write_text(json.dumps({
        "config_overrides": {"hyena_token_table_layers": [0]},
    }))
    save_file(
        {"model.layers.0.mixer.in_proj_token_table": torch.randn(V, 3 * H, dtype=torch.bfloat16)},
        str(surg / "tensors.safetensors"),
    )


def test_cudw_v2_pack_and_native_info(tmp_path: Path) -> None:
    hf_dir = tmp_path / "tiny_hf"
    _make_tiny_hf_checkpoint(hf_dir)
    cudw = tmp_path / "tiny.cudw"
    pack_evo2.pack_hf_dir(hf_dir, cudw, embed_surgery=True)
    assert cudw.exists() and cudw.stat().st_size > 0

    vdna_bin = ROOT / "build" / "vdna"
    if not vdna_bin.exists():
        pytest.skip("native vdna binary not built")
    env = os.environ.copy()
    cuda_lib = "/software/rhel9/spack/install/linux-rhel9-x86_64/none-none/cuda-12.9.0-qsfoixyenmkce5ozwsc2pqkmzr2jbmu6/lib64"
    if os.path.isdir(cuda_lib):
        env["LD_LIBRARY_PATH"] = f"{cuda_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    out = subprocess.check_output([str(vdna_bin), "info", "--weights", str(cudw)], text=True, env=env)
    assert "CUDW v2:" in out
    assert "hidden_size     : 128" in out
    assert "num_layers      : 4" in out
    assert "max_context_len : 32768" in out
    assert "layer0_table=embedded" in out


def test_enformer_pack_and_native_info(tmp_path: Path) -> None:
    src = tmp_path / "tiny_enformer"
    src.mkdir(parents=True)
    dim, half, depth, heads, d_qk = 16, 8, 1, 2, 4
    cfg = {
        "model_type": "enformer",
        "_name_or_path": "tiny-enformer",
        "dim": dim,
        "depth": depth,
        "heads": heads,
        "attn_dim_key": d_qk,
        "dim_divisible_by": 4,
        "num_downsamples": 3,
        "target_length": 4,
        "output_heads": {"human": 5, "mouse": 3},
    }
    (src / "config.json").write_text(json.dumps(cfg))

    def add_bn(sd: dict, p: str, c: int) -> None:
        sd[f"{p}.weight"] = torch.ones(c)
        sd[f"{p}.bias"] = torch.zeros(c)
        sd[f"{p}.running_mean"] = torch.zeros(c)
        sd[f"{p}.running_var"] = torch.ones(c)
        sd[f"{p}.num_batches_tracked"] = torch.tensor(0)

    sd: dict[str, torch.Tensor] = {}
    sd["stem.0.weight"] = torch.randn(half, 4, 15)
    sd["stem.0.bias"] = torch.zeros(half)
    add_bn(sd, "stem.1.fn.0", half)
    sd["stem.1.fn.2.weight"] = torch.randn(half, half, 1)
    sd["stem.1.fn.2.bias"] = torch.zeros(half)
    sd["stem.2.to_attn_logits.weight"] = torch.randn(half, half, 1, 1)

    chans = [half] + pack_enformer.exponential_linspace_int(half, dim, 2, 4)
    for b, (ci, co) in enumerate(zip(chans[:-1], chans[1:])):
        p = f"conv_tower.{b}."
        add_bn(sd, f"{p}0.0", ci)
        sd[f"{p}0.2.weight"] = torch.randn(co, ci, 5)
        sd[f"{p}0.2.bias"] = torch.zeros(co)
        add_bn(sd, f"{p}1.fn.0", co)
        sd[f"{p}1.fn.2.weight"] = torch.randn(co, co, 1)
        sd[f"{p}1.fn.2.bias"] = torch.zeros(co)
        sd[f"{p}2.to_attn_logits.weight"] = torch.randn(co, co, 1, 1)

    for l in range(depth):
        p = f"transformer.{l}."
        sd[f"{p}0.fn.0.weight"] = torch.ones(dim)
        sd[f"{p}0.fn.0.bias"] = torch.zeros(dim)
        sd[f"{p}0.fn.1.to_q.weight"] = torch.randn(heads * d_qk, dim)
        sd[f"{p}0.fn.1.to_k.weight"] = torch.randn(heads * d_qk, dim)
        sd[f"{p}0.fn.1.to_v.weight"] = torch.randn(dim, dim)
        sd[f"{p}0.fn.1.to_out.weight"] = torch.randn(dim, dim)
        sd[f"{p}0.fn.1.to_out.bias"] = torch.zeros(dim)
        sd[f"{p}0.fn.1.to_rel_k.weight"] = torch.randn(heads * d_qk, dim // heads)
        sd[f"{p}0.fn.1.rel_content_bias"] = torch.zeros(1, heads, 1, d_qk)
        sd[f"{p}0.fn.1.rel_pos_bias"] = torch.zeros(1, heads, 1, d_qk)
        sd[f"{p}1.fn.0.weight"] = torch.ones(dim)
        sd[f"{p}1.fn.0.bias"] = torch.zeros(dim)
        sd[f"{p}1.fn.1.weight"] = torch.randn(2 * dim, dim)
        sd[f"{p}1.fn.1.bias"] = torch.zeros(2 * dim)
        sd[f"{p}1.fn.4.weight"] = torch.randn(dim, 2 * dim)
        sd[f"{p}1.fn.4.bias"] = torch.zeros(dim)

    add_bn(sd, "final_pointwise.1.0", dim)
    sd["final_pointwise.1.2.weight"] = torch.randn(2 * dim, dim, 1)
    sd["final_pointwise.1.2.bias"] = torch.zeros(2 * dim)
    sd["_heads.human.0.weight"] = torch.randn(5, 2 * dim)
    sd["_heads.human.0.bias"] = torch.zeros(5)
    sd["_heads.mouse.0.weight"] = torch.randn(3, 2 * dim)
    sd["_heads.mouse.0.bias"] = torch.zeros(3)
    torch.save(sd, str(src / "pytorch_model.bin"))

    cudw = tmp_path / "tiny_enformer.cudw"
    pack_enformer.pack_enformer_dir(src, cudw)
    assert cudw.exists() and cudw.stat().st_size > 0

    vdna_bin = ROOT / "build" / "vdna"
    if not vdna_bin.exists():
        pytest.skip("native vdna binary not built")
    out = subprocess.check_output([str(vdna_bin), "info", "--weights", str(cudw)], text=True)
    assert "model_type      : enformer" in out
    assert "human=5, mouse=3" in out


def test_borzoi_pack_and_native_info(tmp_path: Path) -> None:
    src = tmp_path / "tiny_borzoi"
    src.mkdir(parents=True)
    dim, depth, heads, d_qk, d_v, final_c = 16, 1, 2, 4, 8, 24
    chans = [8, 8, 8, 12, 12, 16]
    cfg = {
        "model_type": "borzoi",
        "_name_or_path": "tiny-borzoi",
        "dim": dim,
        "depth": depth,
        "heads": heads,
        "attn_dim_key": d_qk,
        "attn_dim_value": d_v,
        "bins_to_return": 4,
        "return_center_bins_only": True,
        "enable_mouse_head": False,
    }
    (src / "config.json").write_text(json.dumps(cfg))

    def add_cb(sd: dict, p: str, ci: int, co: int, k: int) -> None:
        sd[f"{p}.norm.weight"] = torch.ones(ci)
        sd[f"{p}.norm.bias"] = torch.zeros(ci)
        sd[f"{p}.norm.running_mean"] = torch.zeros(ci)
        sd[f"{p}.norm.running_var"] = torch.ones(ci)
        sd[f"{p}.norm.num_batches_tracked"] = torch.tensor(0)
        sd[f"{p}.conv_layer.weight"] = torch.randn(co, ci, k)
        sd[f"{p}.conv_layer.bias"] = torch.zeros(co)

    sd: dict[str, torch.Tensor] = {}
    sd["conv_dna.conv_layer.weight"] = torch.randn(chans[0], 4, 15)
    sd["conv_dna.conv_layer.bias"] = torch.zeros(chans[0])
    for i in range(5):
        add_cb(sd, f"res_tower.{2 * i}", chans[i], chans[i + 1], 5)
    add_cb(sd, "unet1.1", chans[5], dim, 5)
    for l in range(depth):
        p = f"transformer.{l}."
        sd[f"{p}0.fn.0.weight"] = torch.ones(dim)
        sd[f"{p}0.fn.0.bias"] = torch.zeros(dim)
        sd[f"{p}0.fn.1.to_q.weight"] = torch.randn(heads * d_qk, dim)
        sd[f"{p}0.fn.1.to_k.weight"] = torch.randn(heads * d_qk, dim)
        sd[f"{p}0.fn.1.to_v.weight"] = torch.randn(heads * d_v, dim)
        sd[f"{p}0.fn.1.to_out.weight"] = torch.randn(dim, heads * d_v)
        sd[f"{p}0.fn.1.to_out.bias"] = torch.zeros(dim)
        sd[f"{p}0.fn.1.to_rel_k.weight"] = torch.randn(heads * d_qk, 32)
        sd[f"{p}0.fn.1.rel_content_bias"] = torch.zeros(1, heads, 1, d_qk)
        sd[f"{p}0.fn.1.rel_pos_bias"] = torch.zeros(1, heads, 1, d_qk)
        sd[f"{p}1.fn.0.weight"] = torch.ones(dim)
        sd[f"{p}1.fn.0.bias"] = torch.zeros(dim)
        sd[f"{p}1.fn.1.weight"] = torch.randn(2 * dim, dim)
        sd[f"{p}1.fn.1.bias"] = torch.zeros(2 * dim)
        sd[f"{p}1.fn.4.weight"] = torch.randn(dim, 2 * dim)
        sd[f"{p}1.fn.4.bias"] = torch.zeros(dim)
    add_cb(sd, "horizontal_conv0", chans[5], dim, 1)
    add_cb(sd, "horizontal_conv1", dim, dim, 1)
    add_cb(sd, "upsampling_unet1.0", dim, dim, 1)
    add_cb(sd, "upsampling_unet0.0", dim, dim, 1)
    for sname in ("separable1", "separable0"):
        sd[f"{sname}.conv_layer.0.weight"] = torch.randn(dim, 1, 3)
        sd[f"{sname}.conv_layer.1.weight"] = torch.randn(dim, dim, 1)
        sd[f"{sname}.conv_layer.1.bias"] = torch.zeros(dim)
    add_cb(sd, "final_joined_convs.0", dim, final_c, 1)
    sd["human_head.weight"] = torch.randn(7, final_c, 1)
    sd["human_head.bias"] = torch.zeros(7)
    save_file(sd, str(src / "model.safetensors"))

    cudw = tmp_path / "tiny_borzoi.cudw"
    pack_borzoi.pack_borzoi_dir(src, cudw)
    assert cudw.exists() and cudw.stat().st_size > 0

    vdna_bin = ROOT / "build" / "vdna"
    if not vdna_bin.exists():
        pytest.skip("native vdna binary not built")
    out = subprocess.check_output([str(vdna_bin), "info", "--weights", str(cudw)], text=True)
    assert "model_type      : borzoi" in out
    assert "human=7, mouse=0" in out


class _MockWorker:
    def __init__(self, gpu_id: str = "0") -> None:
        self.gpu_id = gpu_id
        self.ready_info = {"event": "ready", "model": "mock-evo2", "vmm_active": True}

    def ping(self):
        return {"ok": True, "pong": True}

    def stats(self):
        return {
            "ok": True,
            "vmm_active": True,
            "vmm_mapped_mb": 128.0,
            "vmm_peak_mb": 256.0,
            "vram_used_mb": 1000.0,
            "vram_free_mb": 40000.0,
            "prefix_cache_entries": 2,
        }

    def embed(self, seq: str, pooling: str = "mean"):
        return {"ok": True, "num_tokens": len(seq), "hidden_size": 4, "pooling": pooling, "embedding": [0.1, 0.2, 0.3, 0.4]}

    def embed_batch(self, seqs: list[str], pooling: str = "mean"):
        return {"ok": True, "batch_size": len(seqs), "num_gpus": 1, "results": [self.embed(s, pooling=pooling) for s in seqs]}

    def predict(self, seq: str, head: str = "human", target_length: int = -1, tracks=None):
        return {
            "ok": True,
            "head": head,
            "seq_len_bp": len(seq),
            "target_bins": 2 if target_length < 0 else target_length,
            "tracks": tracks or [0],
            "predictions": [[0.5] * len(tracks or [0])] * 2,
        }

    def predict_batch(self, seqs: list[str], head: str = "human", target_length: int = -1, tracks=None):
        return {"ok": True, "batch_size": len(seqs), "num_gpus": 1, "results": [self.predict(s, head=head, target_length=target_length, tracks=tracks) for s in seqs]}

    def score(self, seq: str, prepend_bos: bool = False, reverse_complement: bool = False):
        return {
            "ok": True,
            "mean_nll": 0.42,
            "mean_logprob": -0.42,
            "num_tokens": len(seq) + (1 if prepend_bos else 0),
            "rc": reverse_complement,
        }

    def score_batch(self, seqs: list[str], prepend_bos: bool = False, reverse_complement: bool = False):
        return {"ok": True, "batch_size": len(seqs), "num_gpus": 1, "results": [self.score(s, prepend_bos=prepend_bos, reverse_complement=reverse_complement) for s in seqs]}

    def generate(self, prompt: str, n_tokens: int = 16, **kw):
        return {"ok": True, "sequence": "ACGT" * (n_tokens // 4), "mean_logprob": -0.35, "graph_used": True}

    def generate_batch(self, prompts: list[str], n_tokens: int = 16, **kw):
        return {
            "ok": True,
            "batch_size": len(prompts),
            "sequences": [f"{p[:2]}_" + "ACGT" * (n_tokens // 4) for p in prompts],
            "mean_logprobs": [-0.35 for _ in prompts],
            "graph_used": True,
            "prefill_ms": 1.0,
            "decode_ms": 10.0,
            "prefix_cache_hits": max(0, len(prompts) - 1),
        }

    def trim(self, keep_mb: int = 0, clear_prefix_cache: bool = False):
        return {"ok": True, "reclaimed_mb": 64.0, "keep_mb": keep_mb, "clear_prefix_cache": clear_prefix_cache}

    def close(self) -> None:
        pass


def test_http_server_and_client() -> None:
    srv = create_server("127.0.0.1", 0, _MockWorker(), api_key="secret123")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        bad = VDnaClient(f"http://127.0.0.1:{port}", api_key="wrong")
        with pytest.raises(RuntimeError, match="HTTP 401"):
            bad.stats()

        cli = VDnaClient(f"http://127.0.0.1:{port}", api_key="secret123")
        assert cli.health()["ok"] is True
        assert cli.stats()["vmm_active"] is True
        sc = cli.score("ACGTACGT", prepend_bos=True, reverse_complement=True)
        assert sc["mean_nll"] == 0.42 and sc["num_tokens"] == 9 and sc["rc"] is True
        emb = cli.embed("ACGTACGT", pooling="mean")
        assert emb["ok"] is True and emb["hidden_size"] == 4 and len(emb["embedding"]) == 4
        pr = cli.predict("ACGT" * 32, head="human", tracks=[0, 5])
        assert pr["ok"] is True and pr["head"] == "human" and len(pr["predictions"]) == 2
        gen = cli.generate("ACGT", n_tokens=16)
        assert len(gen["sequence"]) == 16 and gen["graph_used"] is True
        gb = cli.generate_batch(["ACGT", "ACGT", "TGCA"], n_tokens=16)
        assert gb["batch_size"] == 3 and len(gb["sequences"]) == 3 and gb["graph_used"] is True
        assert cli.trim(0)["reclaimed_mb"] == 64.0
    finally:
        srv.shutdown()
        srv.server_close()


def test_multi_gpu_worker_pool_and_http() -> None:
    pool = VDnaWorkerPool("mock.cudw", gpus="0,1,2,3", worker_factory=lambda gid: _MockWorker(gid))
    srv = create_server("127.0.0.1", 0, pool)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        cli = VDnaClient(f"http://127.0.0.1:{port}")
        h = cli.health()
        assert h["ok"] is True and h["ready"]["num_gpus"] == 4 and h["ready"]["multi_gpu"] is True

        st = cli.stats()
        assert st["num_gpus"] == 4 and st["vmm_mapped_mb"] == 512.0 and len(st["workers"]) == 4

        # Prefix-aware affinity: identical prompts route to the same GPU when idle
        g1 = cli.generate("ACGTACGTACGT", n_tokens=16)
        g2 = cli.generate("ACGTACGTACGT", n_tokens=16)
        assert g1["gpu_id"] == g2["gpu_id"]

        # Parallel batch fan-out preserves exact input order across 4 GPUs
        sb = cli.score_batch(["ACGT", "TTTTAA", "GGGGCCCC", "AACCGGTT", "TGCATGCA"])
        assert sb["num_gpus"] == 4 and sb["batch_size"] == 5
        assert [r["num_tokens"] for r in sb["results"]] == [4, 6, 8, 8, 8]
        assert len({r["gpu_id"] for r in sb["results"]}) == 4

        eb = cli.embed_batch(["ACGT", "TGCA", "AAAA", "CCCC"])
        assert eb["num_gpus"] == 4 and eb["batch_size"] == 4

        pb = cli.predict_batch(["ACGT" * 32] * 4, head="human", tracks=[0, 2])
        assert pb["num_gpus"] == 4 and pb["batch_size"] == 4

        gb = cli.generate_batch(["AA11", "CC22", "GG33", "TT44", "AC55"], n_tokens=16)
        assert gb["num_gpus"] == 4 and gb["batch_size"] == 5 and "wall_ms" in gb
        assert [s[:2] for s in gb["sequences"]] == ["AA", "CC", "GG", "TT", "AC"]

        # Single-GPU pool path also returns uniform wall_ms & num_gpus
        pool1 = VDnaWorkerPool("mock.cudw", gpus="0", worker_factory=lambda gid: _MockWorker(gid))
        try:
            gb1 = pool1.generate_batch(["AA11", "CC22"], n_tokens=16)
            assert gb1["num_gpus"] == 1 and "wall_ms" in gb1
        finally:
            pool1.close()

        tr = cli.trim(0, clear_prefix_cache=True)
        assert tr["num_gpus"] == 4 and tr["reclaimed_mb"] == 256.0
    finally:
        srv.shutdown()
        srv.server_close()
        pool.close()


def test_batch_io_parsers(tmp_path: Path) -> None:
    fa = tmp_path / "seqs.fa"
    fa.write_text(">s1\nACGT\nTGCA\n>s2\nGGGGAAAA\n")
    recs = read_fasta(fa)
    assert recs == [("s1", "ACGTTGCA"), ("s2", "GGGGAAAA")]

    csv_p = tmp_path / "prompts.csv"
    csv_p.write_text("seq,label\nACGTACGT,1\nTTTTCCCC,2\n")
    rows = read_prompts_csv(csv_p)
    assert rows == [("row_1", "ACGTACGT"), ("row_2", "TTTTCCCC")]
