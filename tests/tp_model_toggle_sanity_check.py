import itertools

import torch

from llm_engine.models.qwen3.qwen3 import Qwen3Model
from llm_engine.models.qwen3.qwen3_tp import Qwen3TPModel
from llm_engine.utils.hf_helper import read_weights_file


MODEL_ID = "Qwen_Qwen3-0.6B"
WEIGHTS_PATH = "checkpoints/Qwen_Qwen3-0.6B/model.safetensors"

def run_one_combo(weights, tp_attention, tp_ffn, tp_output) -> None:
    """
    在 world_size=1 环境下，对比给定 TP 开关组合时
    Qwen3Model 与 Qwen3TPModel 的输出一致性。
    """
    overrides = {
        "dtype": torch.float32,
        "tp_attention": tp_attention,
        "tp_ffn": tp_ffn,
        "tp_output": tp_output,
    }

    dense_model = Qwen3Model.from_local(
        model_id=MODEL_ID,
        model_config=overrides,
        weights=weights,
    )
    tp_model = Qwen3TPModel.from_local(
        model_id=MODEL_ID,
        model_config=overrides,
        weights=weights,
    )

    dense_model.eval()
    tp_model.eval()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dense_model.to(device)
    tp_model.to(device)

    torch.manual_seed(0)

    cfg = dense_model.cfg
    batch_size = 2
    seq_len = 16

    x = torch.randint(
        low=0,
        high=cfg["vocab_size"],
        size=(batch_size, seq_len),
        device=device,
    )

    with torch.no_grad():
        hidden_dense, _ = dense_model(x, use_cache=True)
        hidden_tp, _ = tp_model(x, use_cache=True)

    hidden_diff = (hidden_dense - hidden_tp).abs().max().item()

    with torch.no_grad():
        logits_dense = dense_model.compute_logits(hidden_dense)
        logits_tp = tp_model.compute_logits(hidden_tp)

    logits_diff = (logits_dense - logits_tp).abs().max().item()

    combo_str = (
        f"tp_attention={tp_attention}, "
        f"tp_ffn={tp_ffn}, "
        f"tp_output={tp_output}"
    )
    print(f"[TP toggle sanity] combo: {combo_str}")
    print(f"  hidden max |dense - tp| = {hidden_diff:.6e}")
    print(f"  logits max |dense - tp| = {logits_diff:.6e}")

    assert hidden_diff < 1e-4, f"Hidden mismatch ({combo_str}), diff = {hidden_diff}"
    assert logits_diff < 1e-4, f"Logits mismatch ({combo_str}), diff = {logits_diff}"


def main() -> None:
    # 预先加载一次权重，避免每个组合重复读盘
    weights = read_weights_file(WEIGHTS_PATH)

    # 枚举所有 2^3 个组合
    for tp_attention, tp_ffn, tp_output in itertools.product([False, True], repeat=3):
        run_one_combo(
            weights=weights,
            tp_attention=tp_attention,
            tp_ffn=tp_ffn,
            tp_output=tp_output,
        )

    print("[TP toggle sanity] all combinations passed.")


if __name__ == "__main__":
    main()

