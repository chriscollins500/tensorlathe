"""Run the Qwen3-VL cache experiment with deterministic, offline tiny weights."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
from transformers import __version__ as transformers_version

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
from onnx_incremental_qwen import IncrementalQwenDecoder, export_cached_decoder


def tiny_model():
    config = Qwen3VLConfig(
        text_config={"vocab_size": 48, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                         "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "max_position_embeddings": 128,
                         "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1]}},
        vision_config={"hidden_size": 32, "out_hidden_size": 32, "intermediate_size": 64, "num_heads": 4,
                           "depth": 2, "patch_size": 2, "temporal_patch_size": 2, "spatial_merge_size": 2,
                           "num_position_embeddings": 16, "deepstack_visual_indexes": [0, 1]},
        image_token_id=40, video_token_id=41, vision_start_token_id=42, vision_end_token_id=43,
    )
    config._attn_implementation = "eager"
    return Qwen3VLForConditionalGeneration(config).eval()


def build_case(name, model, tokens, media=None, pixels=None):
    ids = torch.tensor([tokens])
    kind = torch.zeros_like(ids)
    special = model.config.image_token_id if media == "image" else model.config.video_token_id
    if media:
        kind[ids == special] = 1 if media == "image" else 2
        grid = torch.tensor([[1 if media == "image" else 2, 4, 4]])
        encoded = getattr(model.model, f"get_{media}_features")(pixels, grid)
        vision = torch.cat(encoded.pooler_output, dim=0)
        deepstack = torch.stack([torch.cat(layer, dim=0) for layer in encoded.deepstack_features])
        extra = {f"{media}_grid_thw": grid, "pixel_values" if media == "image" else "pixel_values_videos": pixels}
    else:
        vision = torch.zeros((0, model.config.text_config.hidden_size), dtype=model.dtype)
        deepstack = torch.zeros((2, 0, model.config.text_config.hidden_size), dtype=model.dtype)
        extra = {}
    if not (vision.shape[0] == int(kind.count_nonzero())):
        raise AssertionError
    vision = torch.cat((vision.new_zeros((1, vision.shape[-1])), vision))
    deepstack = torch.cat((deepstack.new_zeros((2, 1, vision.shape[-1])), deepstack), dim=1)
    return name, ids, kind, vision, deepstack, extra


def run_step(session, tensors):
    return session.run(None, {port.name: tensor.numpy() if torch.is_tensor(tensor) else tensor
                              for port, tensor in zip(session.get_inputs(), tensors, strict=True)})


def verify_case(session, decoder, model, case, atol, rtol):
    name, ids, types, vision, deepstack, extra = case
    cache = decoder.empty_cache(1)
    last = 0
    errors = []
    empty_cache_errors = []
    sequence_sizes = []
    corrupted_cache_difference = None
    for next_ids in (ids, torch.tensor([[5]]), torch.tensor([[9, 13]]), torch.tensor([[22]])):
        continuation = last != 0
        if continuation:
            ids = torch.cat((ids, next_ids), dim=1)
            types = torch.cat((types, torch.zeros_like(next_ids)), dim=1)
        mask = torch.ones_like(ids)
        grids = {key: value for key, value in extra.items() if key.endswith("grid_thw")}
        positions, delta = model.model.get_rope_index(ids, types, attention_mask=mask, **grids)
        indices = torch.zeros_like(next_ids)
        if not continuation:
            indices[types != 0] = torch.arange(1, vision.shape[0])
        # The vision tensors are not recomputed or sent again on decode.
        vision_table = vision[:1] if continuation else vision
        stack_table = deepstack[:, :1] if continuation else deepstack
        step = (next_ids, mask, positions[:, :, last:], indices, vision_table, stack_table)
        result, *next_cache = run_step(session, (*step, *cache))
        whole_indices = torch.zeros_like(ids)
        whole_indices[types != 0] = torch.arange(1, vision.shape[0])
        whole, *_ = run_step(session, (ids, mask, positions, whole_indices, vision, deepstack, *decoder.empty_cache(1)))
        np.testing.assert_allclose(result, whole, atol=atol, rtol=rtol)
        expected = model(input_ids=ids, attention_mask=mask, mm_token_type_ids=types,
                         logits_to_keep=1, use_cache=False, **extra).logits[:, -1, :].numpy()
        np.testing.assert_allclose(result, expected, atol=atol, rtol=rtol)
        candidate_token = int(result.argmax())
        source_token = int(expected.argmax())
        if not (candidate_token == source_token):
            raise AssertionError(f"{name} after {ids.shape[1]} tokens: expected token {source_token} "
            f"({float(expected[0, source_token]):.8f}), found {candidate_token} "
            f"({float(result[0, candidate_token]):.8f}); source logit for candidate "
            f"{float(expected[0, candidate_token]):.8f}, maximum logit error "
            f"{float(np.max(np.abs(result - expected))):.8f}; empty-cache ONNX "
            f"token {int(whole.argmax())}, cached versus empty-cache logit error "
            f"{float(np.max(np.abs(result - whole))):.8f}")
        if not (candidate_token == int(whole.argmax())):
            raise AssertionError
        for before, after in zip(cache, next_cache, strict=True):
            if not (after.shape == (1, 2, ids.shape[1], 8)):
                raise AssertionError
            np.testing.assert_array_equal(after[:, :, :last, :], before)
        if not continuation:
            prefill = result.copy()
        elif corrupted_cache_difference is None:
            corrupted, *_ = run_step(session, (*step, *(np.zeros_like(value) for value in cache)))
            corrupted_cache_difference = float(np.max(np.abs(result - corrupted)))
            if not (corrupted_cache_difference > 1.0e-4):
                raise AssertionError("The fixture must detect lost cached context.")
        cache = tuple(next_cache)
        last = ids.shape[1]
        errors.append(float(np.max(np.abs(result - expected))))
        empty_cache_errors.append(float(np.max(np.abs(result - whole))))
        sequence_sizes.append(int(last))
    if not (not extra or int(delta.item()) < 0):
        raise AssertionError
    return ({"case": name, "total_token_counts": sequence_sizes, "max_absolute_logit_error": max(errors),
             "max_cached_vs_empty_cache_logit_error": max(empty_cache_errors),
             "effect_of_zeroed_cache": corrupted_cache_difference}, prefill)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(19027)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dtype, atol, rtol = ((torch.float32, 2.5e-5, 1.0e-4) if args.precision == "fp32"
                         else (torch.float16, 3.0e-3, 3.0e-3))

    with torch.inference_mode():
        model = tiny_model().to(dtype=dtype)
        decoder = IncrementalQwenDecoder(model).eval()
        graph = args.output / "experimental-cached-decoder.onnx"
        ids = torch.tensor([[1, 2, 3]])
        position = torch.arange(2, 5).view(1, 1, -1).expand(3, 1, -1)
        cache = tuple(torch.zeros(1, 2, 2, 8, dtype=dtype) for _ in range(decoder.layer_count * 2))
        export_cached_decoder(decoder, (ids, torch.ones(1, 5, dtype=torch.long), position,
                                        torch.tensor([[0, 1, 2]]), torch.zeros(3, 32, dtype=dtype),
                                        torch.zeros(2, 3, 32, dtype=dtype), *cache), graph)
        onnx.checker.check_model(graph)
        if args.precision == "fp16":
            exported = onnx.load(graph)
            storage = {item.name: item.data_type for item in exported.graph.initializer}
            if storage.get("head.weight") != onnx.TensorProto.FLOAT16:
                raise AssertionError("The output projection must retain FP16 storage.")
            if exported.graph.output[0].type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
                raise AssertionError("Logits must retain FP32 precision.")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(graph), sess_options=opts, providers=["CPUExecutionProvider"])
        image = torch.randn(16, 24)
        video = torch.randn(32, 24)
        image_prompt = [1, 42, 40, 40, 40, 40, 43, 3]
        video_prompt = [3, 12, 42, 41, 41, 41, 41, 43, 14, 42, 41, 41, 41, 41, 43, 8]
        cases = [
            build_case("text", model, [1, 12, 4]),
            build_case("longer_text", model, [7, 2, 14, 18, 8, 3, 16]),
            build_case("image", model, image_prompt, "image", image),
            build_case("changed_image", model, image_prompt, "image", image.flip(0)),
            build_case("video", model, video_prompt, "video", video),
        ]
        results, prefills = zip(*(verify_case(session, decoder, model, case, atol, rtol) for case in cases), strict=True)
        media_difference = float(np.max(np.abs(prefills[2] - prefills[3])))
        if not (media_difference > 1.0e-4):
            raise AssertionError("The reference fixture must distinguish the two images.")

    receipt = {"torch": str(torch.__version__), "transformers": transformers_version, "onnx": onnx.__version__,
               "onnx_runtime": ort.__version__, "provider": session.get_providers(), "graph": graph.name,
               "graph_bytes": graph.stat().st_size, "past_tensor_count": decoder.layer_count * 2,
               "fixture": "randomly initialized tiny Qwen3-VL, seed 19027", "precision": args.precision,
               "logit_atol": atol, "logit_rtol": rtol,
               "max_image_change_in_logits": media_difference, "cases": results}
    text = json.dumps(receipt, indent=2)
    (args.output / "results.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
