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

import pack_evo2  # noqa: E402
from vdna.client import VDnaClient  # noqa: E402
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


class _MockWorker:
    def __init__(self) -> None:
        self.ready_info = {"event": "ready", "model": "mock-evo2", "vmm_active": True}

    def stats(self):
        return {"ok": True, "vmm_active": True, "vmm_mapped_mb": 128.0}

    def embed(self, seq: str, pooling: str = "mean"):
        return {"ok": True, "num_tokens": 5, "hidden_size": 4, "pooling": pooling, "embedding": [0.1, 0.2, 0.3, 0.4]}

    def score(self, seq: str, prepend_bos: bool = False, reverse_complement: bool = False):
        return {
            "ok": True,
            "mean_nll": 0.42,
            "mean_logprob": -0.42,
            "num_tokens": len(seq) + (1 if prepend_bos else 0),
            "rc": reverse_complement,
        }

    def generate(self, prompt: str, n_tokens: int = 16, **kw):
        return {"ok": True, "sequence": "ACGT" * (n_tokens // 4), "mean_logprob": -0.35, "graph_used": True}

    def generate_batch(self, prompts: list[str], n_tokens: int = 16, **kw):
        return {
            "ok": True,
            "batch_size": len(prompts),
            "sequences": ["ACGT" * (n_tokens // 4) for _ in prompts],
            "mean_logprobs": [-0.35 for _ in prompts],
            "graph_used": True,
            "prefix_cache_hits": max(0, len(prompts) - 1),
        }

    def trim(self, keep_mb: int = 0, clear_prefix_cache: bool = False):
        return {"ok": True, "reclaimed_mb": 64.0, "keep_mb": keep_mb, "clear_prefix_cache": clear_prefix_cache}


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
        gen = cli.generate("ACGT", n_tokens=16)
        assert len(gen["sequence"]) == 16 and gen["graph_used"] is True
        gb = cli.generate_batch(["ACGT", "ACGT", "TGCA"], n_tokens=16)
        assert gb["batch_size"] == 3 and len(gb["sequences"]) == 3 and gb["graph_used"] is True
        assert cli.trim(0)["reclaimed_mb"] == 64.0
    finally:
        srv.shutdown()
        srv.server_close()
