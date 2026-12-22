"""Run the packaged CPU language-model exporters with an offline, safetensors-only input view."""

import argparse
import asyncio
import json
import math
import os
import re
import runpy
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
RESULT = "MFC_RESULT "


def native(name, arguments, *, vulkan=False, require_image=False):
    return asyncio.run(native_stream(name, arguments, vulkan, require_image))


async def native_stream(name, arguments, vulkan, require_image):
    if name not in {"llama-quantize", "llama-imatrix", "llama-completion", "llama-mtmd-cli", "llama-perplexity"}:
        raise ValueError("Unknown language engine")
    backend = Path(os.environ.get("MFC_LANGUAGE_VULKAN", ROOT / "vulkan")) if vulkan else ROOT / "bin"
    program = backend / (name + ".exe")
    if not program.is_absolute() or not program.is_file() or program.resolve(strict=True) != program:
        raise ValueError("Expected a local language executable")
    tail = deque(maxlen=18)
    final_score = None
    image_encoded = False
    started = time.monotonic()
    last_message = started
    child = await asyncio.create_subprocess_exec(
        str(program), *map(str, arguments), cwd=program.parent, stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, limit=1024 * 1024
    )
    try:
        async for raw in child.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip()
            if not line:
                continue
            tail.append(line[:500])
            match = re.search(r"Final estimate:.*?PPL\s*=\s*([0-9.eE+\-]+)", line)
            if match:
                final_score = float(match[1])
            if re.search(r"image (?:slice )?(?:encoded|evaluated)|encoded image|mtmd batch encoding done", line, re.IGNORECASE):
                image_encoded = True
            now = time.monotonic()
            if now - last_message >= 1.0:
                print(line[:500], flush=True)
                last_message = now
        if await child.wait() != 0:
            raise RuntimeError(f"{name} could not complete the operation. {' '.join(tail)[-2400:]}")
    finally:
        if child.returncode is None:
            child.kill()
            await child.stdout.read()
            await child.wait()
    if require_image and not image_encoded:
        raise RuntimeError("The runtime did not confirm that it encoded the test image.")
    return {"seconds": time.monotonic() - started, "perplexity": final_score, "image_encoded": image_encoded}


def load_local(factory, directory, **options):
    """Require an existing local model directory, including for tokenizer and vision assets."""
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    options.update(local_files_only=True, trust_remote_code=False)
    return factory(root, **options)


def offline_transformers(threads):
    sys.path.insert(0, str(ROOT / "packages"))
    import torch
    import transformers

    torch.set_num_threads(threads)
    for loader in (transformers.AutoConfig, transformers.AutoTokenizer, transformers.AutoModelForCausalLM):
        original = loader.from_pretrained

        def local_only(cls, *args, call=original, **kwargs):
            return call(*args, **(kwargs | {"trust_remote_code": False, "local_files_only": True}))

        loader.from_pretrained = classmethod(local_only)

    def refuse_pickle(*args, **kwargs):
        raise RuntimeError("Language-model conversion accepts safetensors weights only.")

    torch.load = refuse_pickle
    return torch, transformers


def translate(args):
    offline_transformers(args.threads)
    # Hugging Face configurations sometimes use -1 to mean an absent special token.
    # llama.cpp's vocabulary writer expects those entries to be absent or null.
    config_path = args.input / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    absent = [name for name in ("pad_token_id", "bos_token_id", "eos_token_id", "unk_token_id", "sep_token_id")
              if config.get(name) == -1]
    if absent:
        for name in absent:
            config.pop(name)
        config_path.write_text(json.dumps(config), encoding="utf-8")
    source = ROOT / "source"
    sys.path.insert(0, str(source))
    program = source / "convert_hf_to_gguf.py"
    sys.argv = [str(program), str(args.input), "--outfile", str(args.output), "--outtype", args.encoding,
                "--disable-mistral-community-chat-template"]
    if args.operation == "projector":
        sys.argv.append("--mmproj")
    runpy.run_path(str(program), run_name="__main__")
    return {}


def quantize(args):
    options = ["--max-buffer-size", args.buffer_mib]
    if args.requantize:
        options += ["--allow-requantize"]
    if args.imatrix:
        options += ["--imatrix", args.imatrix]
    if args.budget:
        options += ["--target-size", args.budget]
    if args.pure:
        options += ["--pure"]
    if args.plan:
        options += ["--dry-run"]
    if args.encoding == "Q1_0":
        # The native Q1 preset has no fallback for widths outside its 128-value blocks.
        # Keep those tensors at the closest available encoding with compatible blocks.
        with tempfile.TemporaryDirectory(prefix="mfc-q1-layout-") as folder:
            overrides = Path(folder) / "tensor-types.txt"
            if q1_overrides(args.input, overrides):
                options += ["--tensor-type-file", overrides]
            return native("llama-quantize", [*options, args.input, args.output, args.encoding, args.threads])
    return native("llama-quantize", [*options, args.input, args.output, args.encoding, args.threads])


def q1_overrides(source, file):
    sys.path.insert(0, str(ROOT / "packages"))
    sys.path.insert(0, str(ROOT / "source" / "gguf-py"))
    from gguf import GGUFReader

    substitutions = []
    for tensor in GGUFReader(str(source)).tensors:
        if len(tensor.shape) < 2 or not tensor.name.endswith(".weight"):
            continue
        width = int(tensor.shape[0])
        if width % 128 == 0:
            continue
        if not re.fullmatch(r"[A-Za-z0-9_.]+", tensor.name):
            raise RuntimeError("Q1 requires canonical GGUF weight names to select compatible fallback encodings.")
        fallback = "q2_0" if width % 64 == 0 else "q4_0" if width % 32 == 0 else tensor.tensor_type.name.lower()
        substitutions.append(f"^{re.escape(tensor.name)}$={fallback}")
    if substitutions:
        file.write_text("\n".join(substitutions) + "\n", encoding="ascii")
    return len(substitutions)


def pack_hf(args):
    torch, transformers = offline_transformers(args.threads)
    if args.encoding == "fp8":
        return pack_hf_fp8(args, torch, transformers)
    if args.encoding in {"auto_round", "auto_gptq", "auto_awq"}:
        return pack_hf_round(args, torch, transformers)
    options = {"load_in_8bit": True} if args.encoding == "int8" else {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": args.encoding,
        "bnb_4bit_compute_dtype": torch.float32,
        "bnb_4bit_use_double_quant": True,
    }
    config = transformers.BitsAndBytesConfig(**options)
    model = load_local(transformers.AutoModelForCausalLM.from_pretrained,
        args.input, dtype="auto", device_map={"": "cpu"}, quantization_config=config, use_safetensors=True
    )
    model.save_pretrained(args.output, max_shard_size="1TB")
    return {}


def pack_hf_fp8(args, torch, transformers):
    from transformers.integrations.finegrained_fp8 import Fp8Quantize
    from transformers.quantizers.quantizer_finegrained_fp8 import (
        FineGrainedFP8HfQuantizer,
    )

    model = load_local(transformers.AutoModelForCausalLM.from_pretrained, args.input, dtype="auto", use_safetensors=True)
    if model.config.model_type not in {"llama", "qwen2", "qwen3", "mistral"}:
        raise RuntimeError("Fine-grained FP8 currently supports dense Llama, Qwen2, Qwen3, and Mistral checkpoints.")
    block = 128
    linear = {name: module for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)}
    config = transformers.FineGrainedFP8Config(weight_block_size=(block, block), activation_scheme="dynamic")
    quantizer = FineGrainedFP8HfQuantizer(config)
    skip = set(quantizer.get_modules_to_not_convert(model, [], model._keep_in_fp32_modules))
    skip.update(name for name, layer in linear.items() if layer.in_features % block or layer.out_features % block)
    config.modules_to_not_convert = sorted(skip)
    op = Fp8Quantize(SimpleNamespace(quantization_config=config))
    state = model.state_dict()
    results = {}
    for name in linear:
        if any(name == item or name.startswith(item + ".") or name.endswith("." + item) for item in skip):
            continue
        key = name + ".weight"
        results.update(op.convert({key: state.pop(key)}))
    if not results:
        raise RuntimeError("The model has no compatible 128 by 128 linear weight tiles for fine-grained FP8.")
    model.config.quantization_config = config
    model.save_pretrained(args.output, state_dict=state | results, max_shard_size="1TB")
    return {"packed_weights": len(results) // 2}


def pack_hf_round(args, torch, transformers):
    from auto_round import AutoRound

    tokenizer = load_local(transformers.AutoTokenizer.from_pretrained, args.input)
    model = load_local(transformers.AutoModelForCausalLM.from_pretrained, args.input, dtype="float32", use_safetensors=True)
    model.name_or_path = args.input.resolve().as_posix()
    block = 96
    count = 16 if args.iterations > 8 else 8
    tokens = tokenizer(args.corpus.read_text(encoding="utf-8-sig"), return_tensors="pt", add_special_tokens=False,
                       max_length=count * block, truncation=True)["input_ids"][0]
    rows = [{"input_ids": chunk, "attention_mask": torch.ones_like(chunk)}
            for chunk in tokens.split(block) if chunk.numel() == block]
    if len(rows) < 2:
        raise RuntimeError("Use at least two 96-token calibration samples for AutoRound.")
    data = torch.utils.data.DataLoader(rows, batch_size=2)
    export_format = "auto_round:auto_gptq" if args.encoding == "auto_round" else args.encoding
    job = AutoRound(model, tokenizer=tokenizer, scheme="W4A16", device_map="cpu", bits=4, group_size=64,
                    sym=args.encoding != "auto_awq", amp=False, seqlen=block, nsamples=len(rows), batch_size=2,
                    iters=args.iterations, dataset=data, enable_torch_compile=False, trust_remote_code=False)
    # The pinned exporter normally appends its own folder name. Use the exact
    # job-owned directory so interrupted exports can be resumed safely.
    job._get_export_dir = lambda output_dir, _format: output_dir
    _, folder = job.quantize_and_save(output_dir=str(args.output), format=export_format, max_shard_size=1 << 40)
    if not isinstance(folder, str) or Path(folder).resolve() != args.output.resolve():
        raise RuntimeError("AutoRound did not write the selected output layout in the staged directory.")
    restored = restore_source_precision(args.input, args.output, torch)
    return {"provider": "Intel AutoRound 0.17.0", "iterations": args.iterations,
            "calibration_samples": len(rows), "precision_bytes_saved": restored}


def restore_source_precision(source, output, torch):
    from safetensors import safe_open
    from safetensors.torch import save_file

    saved_dtypes = {"BF16": torch.bfloat16, "F16": torch.float16}
    original = {}
    for shard in source.glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as weights:
            for name in iter(weights.keys()):
                dtype = saved_dtypes.get(weights.get_slice(name).get_dtype())
                if dtype is not None:
                    original[name] = dtype

    file = output / "model.safetensors"
    temporary = file.with_suffix(".safetensors.new")

    def write_if_smaller():
        with safe_open(file, framework="pt", device="cpu") as packed:
            replacements = {}
            bytes_saved = 0
            for name in iter(packed.keys()):
                if name not in original or packed.get_slice(name).get_dtype() != "F32":
                    continue
                weight = packed.get_tensor(name)
                narrowed = weight.to(original[name])
                # Keep the calibrated state exactly equivalent, including values
                # that the calibration introduced outside the original dtype.
                if torch.equal(weight, narrowed.to(weight.dtype)):
                    replacements[name] = narrowed
                    bytes_saved += weight.numel() * 2
            if replacements:
                tensors = {name: replacements[name] if name in replacements else packed.get_tensor(name) for name in iter(packed.keys())}
                save_file(tensors, temporary, metadata=packed.metadata())
            return bytes_saved

    saved = write_if_smaller()
    if saved:
        temporary.replace(file)
        source_config = json.loads((source / "config.json").read_text(encoding="utf-8-sig"))
        dtype = source_config.get("dtype") or source_config.get("torch_dtype")
        if dtype in {"bfloat16", "float16"}:
            path = output / "config.json"
            config = json.loads(path.read_text(encoding="utf-8-sig"))
            config.update(dtype=dtype, torch_dtype=dtype)
            path.write_text(json.dumps(config), encoding="utf-8")
    return saved


def load_awq_reference(torch, transformers, args, config):
    from accelerate import init_empty_weights
    from auto_round.export.formats.awq.utils import dequantize_gemm
    from safetensors import safe_open

    options = config.quantization_config
    if options.get("version") != "gemm" or options.get("bits") != 4:
        raise RuntimeError("The bundled AWQ CPU check expects a four-bit GEMM layout.")
    del config.quantization_config
    with init_empty_weights(include_buffers=False):
        model = transformers.AutoModelForCausalLM.from_config(config, trust_remote_code=False, dtype=torch.bfloat16)
    group_size = options["group_size"]
    with safe_open(args.input / "model.safetensors", framework="pt", device="cpu") as source:
        names = source.keys()
        weights = {name: source.get_tensor(name)
                   for name in names if not name.endswith((".qweight", ".qzeros", ".scales"))}
        for name in names:
            if not name.endswith(".qweight"):
                continue
            prefix = name.removesuffix(".qweight")
            packed = source.get_tensor(name)
            zeros = source.get_tensor(prefix + ".qzeros")
            scales = source.get_tensor(prefix + ".scales")
            weights[prefix + ".weight"] = dequantize_gemm(packed, zeros, scales, 4, group_size).T.contiguous().to(torch.bfloat16)
    for name, weight in weights.items():
        if weight.is_floating_point():
            weights[name] = weight.to(torch.bfloat16)
    missing, extra = model.load_state_dict(weights, strict=False, assign=True)
    model.tie_weights(missing_keys=set(missing))
    if extra or any(parameter.is_meta for parameter in model.parameters()):
        raise RuntimeError("The AWQ reference decoder did not reconstruct every required parameter.")
    return model


def smoke_hf(args):
    torch, transformers = offline_transformers(args.threads)
    tokenizer = load_local(transformers.AutoTokenizer.from_pretrained, args.tokenizer or args.input)
    config = load_local(transformers.AutoConfig.from_pretrained, args.input)
    packing = getattr(config, "quantization_config", None) or {}
    method = packing.get("quant_method")
    decoder = "Transformers"
    if method == "awq" and packing.get("provider") == "auto-round":
        model = load_awq_reference(torch, transformers, args, config)
        decoder = "AutoRound AWQ GEMM CPU reference dequantization and Transformers"
    else:
        dtype = "auto"
        if method in {"gptq", "auto-round"}:
            config.quantization_config = transformers.AutoRoundConfig.from_dict(dict(packing)).to_dict()
            dtype = "bfloat16"
            decoder = "Transformers with AutoRound Torch"
        model, info = load_local(transformers.AutoModelForCausalLM.from_pretrained,
            args.input, config=config, dtype=dtype, use_safetensors=True, device_map={"": "cpu"}, output_loading_info=True
        )
        if info.get("missing_keys") or info.get("mismatched_keys"):
            raise RuntimeError("Transformers could not reload every required tensor from the export.")
        if method == "gptq":
            from safetensors import safe_open

            with safe_open(args.input / "model.safetensors", framework="pt", device="cpu") as weights:
                for name in info.get("unexpected_keys", ()):
                    if not name.endswith(".g_idx"):
                        raise RuntimeError("The GPTQ loader found an unexpected packed weight.")
                    values = weights.get_tensor(name)
                    expected = torch.arange(values.numel(), dtype=values.dtype) // packing["group_size"]
                    if not torch.equal(values, expected):
                        raise RuntimeError("The portable GPTQ checker requires sequential groups.")
    model.eval()
    inputs = tokenizer("The capital of France is", return_tensors="pt")
    started = time.monotonic()
    with torch.inference_mode():
        if not torch.isfinite(model(**inputs).logits).all().item():
            raise RuntimeError("Transformers produced nonfinite logits from the exported model.")
        result = model.generate(**inputs, max_new_tokens=4, do_sample=False)
    generated = result.shape[-1] - inputs["input_ids"].shape[-1]
    if generated < 1:
        raise RuntimeError("Transformers could not generate a token from the export.")
    return {"seconds": time.monotonic() - started, "generated_tokens": generated, "compute_dtype": str(model.dtype), "decoder": decoder}


def calibrate(args):
    return native("llama-imatrix", ["-m", args.input, "-f", args.corpus, "-o", args.output, "-t", args.threads,
                                    "-ngl", 0, "-c", 128, "--chunks", 8, "--no-ppl"])


def smoke(args):
    hardware = ["-ngl", 99 if args.vulkan else 0]
    if not args.projector:
        return native("llama-completion", ["-m", args.input, "-p", "The capital of France is", "-n", 4,
                                           "--seed", 43, "--temp", 0, "-t", args.threads, *hardware,
                                           "-c", 256, "--no-display-prompt", "--no-warmup", "--no-conversation"],
                      vulkan=args.vulkan)

    sys.path.insert(0, str(ROOT / "packages"))
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="mfc-vision-probe-") as directory:
        image = Path(directory) / "blue.png"
        Image.new("RGB", (224, 224), (0, 54, 232)).save(image)
        if not args.vulkan:
            hardware += ["--no-mmproj-offload"]
        return native("llama-mtmd-cli", ["-m", args.input, "--mmproj", args.projector, "--image", image,
                                       "-p", "What color is this image? Answer with one word.", "-n", 8, "--temp", 0,
                                       "--seed", 43, "-t", args.threads, *hardware, "-c", 768, "--no-warmup"],
                      vulkan=args.vulkan, require_image=True)


def evaluate(args):
    result = native("llama-perplexity", ["-m", args.input, "-f", args.corpus, "-t", args.threads,
                                         "-ngl", 0, "-c", 128, "--chunks", 6])
    if result["perplexity"] is None or not math.isfinite(result["perplexity"]) or result["perplexity"] <= 0:
        raise RuntimeError("llama.cpp did not return a finite held-out perplexity result.")
    return result


def main():
    if os.environ.get("MFC_WORKER_GATE") != "1" or sys.stdin.readline().strip() != "language":
        raise RuntimeError("Launch the language-model worker through Model Format Converter.")
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("translate", "projector", "quantize", "calibrate", "smoke", "evaluate", "pack-hf", "smoke-hf",
                                              "deployment", "smoke-deployment"))
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--encoding")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--projector", type=Path)
    parser.add_argument("--vulkan", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--depth", choices=("quick", "deep", "fidelity", "thorough"), default="deep")
    parser.add_argument("--gpu-count", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--buffer-mib", type=int, default=256)
    parser.add_argument("--imatrix", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--requantize", action="store_true")
    parser.add_argument("--pure", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    work = {"translate": translate, "projector": translate, "quantize": quantize, "calibrate": calibrate, "smoke": smoke, "evaluate": evaluate,
            "pack-hf": pack_hf, "smoke-hf": smoke_hf}
    if args.operation in ("deployment", "smoke-deployment"):
        sys.path.insert(0, str(ROOT))
        import deployment_language

        work.update(deployment=deployment_language.convert, **{"smoke-deployment": deployment_language.smoke})
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    result = work[args.operation](args)
    print(RESULT + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
