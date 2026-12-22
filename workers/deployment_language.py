"""Offline entry points for the optional language-model deployment runtimes."""

import json
import math
import os
import runpy
import shutil
import sys
import tempfile
import time
from importlib.metadata import PathDistribution
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = frozenset({
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model", "spiece.model", "chat_template.jinja",
    "preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json", "chat_template.json",
    "tekken.json", "quantization_config.json",
})


def pack(name):
    variable = "MFC_" + name.upper().replace("-", "_") + "_DIRECTORY"
    override = os.environ.get(variable)
    return Path(override if override and override.strip() else ROOT / name).resolve()


EXL_DISTRIBUTIONS = {
    "torch": "2.13.0+cu132",
    "torchvision": "0.28.0+cu132",
    "exllamav3": "1.7.5+cu132.torch2.13.0",
    "triton_windows": "3.8.0.post29",
}


def exl_installed(packages):
    for name, version in EXL_DISTRIBUTIONS.items():
        directory = packages / f"{name}-{version}.dist-info"
        if list(packages.glob(f"{name}-*.dist-info")) != [directory]:
            return False
        metadata = directory / "METADATA"
        if not metadata.is_file() or metadata.stat().st_size > 4 << 20:
            return False
        fields = PathDistribution(directory).metadata
        names = fields.get_all("Name", [])
        if (len(names) != 1 or names[0].lower().replace("-", "_") != name
                or fields.get_all("Version") != [version]):
            return False
    return all((packages / file).is_file() for file in (
        "exllamav2_ext.pyd", "exllamav2/__init__.py", "exllamav3/__init__.py", "triton/runtime/tcc/tcc.exe",
    ))


def configure(encoding, cuda=False):
    sys.path.insert(0, str(ROOT / "packages"))
    if encoding in {"exl2", "exl3"}:
        packages = pack("exl") / "packages"
        if not exl_installed(packages):
            raise RuntimeError("Install the current EXL companion for PyTorch 2.13.0+cu132 in a clean directory.")
        sys.path.insert(0, str(packages))
        compiler = packages / "triton" / "runtime" / "tcc" / "tcc.exe"
        if compiler.is_file():
            os.environ["CC"] = str(compiler)
        if encoding == "exl2":
            # ExLlamaV2's Windows SDPA fallback changed the floating-point Qwen2 reference logits.
            os.environ["EXLLAMA_NO_SDPA"] = "1"
        else:
            local = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir()))
            cache = local / "ModelFormatConverter" / "kernels" / "exl3-1.7.5-triton-3.8.0"
            os.environ["TRITON_CACHE_DIR"] = os.environ.get("MFC_EXL_CACHE_DIRECTORY", str(cache))
    elif encoding in {"onnx-fp16", "onnx-int8", "onnx-vision-int8"}:
        sys.path.insert(0, str(pack("onnx") / "packages"))
        if cuda:
            sys.path.insert(0, str(pack("onnx-cuda") / "packages"))
    else:
        raise ValueError("Unsupported language-model deployment format.")


def safetensors_only(*args, **kwargs):
    raise RuntimeError("Only safetensors weights are accepted for model deployment.")


def exl2_tied_recipe(source, torch):
    from safetensors import safe_open

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config.get("tie_word_embeddings") is not True or config.get("architectures") not in (
        ["LlamaForCausalLM"], ["Qwen2ForCausalLM"],
    ):
        return None
    embedding_key, head_key = "model.embed_tokens.weight", "lm_head.weight"
    embedding_path, head_path = None, None
    embedding_size, decoder_size = 0, 0
    for path in source.glob("*.safetensors"):
        with safe_open(path, framework="pt", device="cpu") as weights:
            names = weights.keys()
            for key in names:
                if key == embedding_key:
                    info = weights.get_slice(key)
                    shape = info.get_shape()
                    if embedding_path is not None or len(shape) != 2 or info.get_dtype() not in ("F16", "BF16"):
                        return None
                    embedding_path, embedding_size = path, math.prod(shape)
                elif "lm_head." in key:
                    if key != head_key or head_path is not None:
                        return None
                    head_path = path
                elif key.startswith("model.layers.") and key.endswith(
                    (".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight",
                     ".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"),
                ):
                    shape = weights.get_slice(key).get_shape()
                    if len(shape) == 2:
                        decoder_size += math.prod(shape)
    if not embedding_path or not embedding_size or not decoder_size:
        return None
    if head_path:
        with safe_open(embedding_path, framework="pt", device="cpu") as embeddings, \
                safe_open(head_path, framework="pt", device="cpu") as heads:
            embedding, head = embeddings.get_slice(embedding_key), heads.get_slice(head_key)
            shape = embedding.get_shape()
            if len(shape) != 2 or shape != head.get_shape() or embedding.get_dtype() != head.get_dtype():
                return None
            for start in range(0, shape[0], 512):
                rows = slice(start, start + 512)
                if not torch.equal(embedding[rows].view(torch.uint8), head[rows].view(torch.uint8)):
                    return None

    # The reference h6 recipe mixes 85% six-bit and 15% eight-bit head weights.
    # Reinvest within its payload allowance, reserving room for packing overhead.
    head_payload_bits = 6.3 * embedding_size
    decoder_bpw = min(5.85, math.floor((4.25 + 0.97 * head_payload_bits / decoder_size) * 20) / 20)
    return decoder_bpw, decoder_size


def exl2_realized_body_bpw(path, source_elements):
    from safetensors import safe_open

    element_bits = {"F16": 16, "BF16": 16, "F32": 32, "I16": 16, "I32": 32, "I64": 64, "U8": 8, "I8": 8}
    encoded_bits = 0
    with safe_open(path, framework="pt", device="cpu") as weights:
        names = weights.keys()
        for key in names:
            if key.startswith("model.layers.") and key.rsplit(".", 1)[-1].startswith("q_"):
                info = weights.get_slice(key)
                encoded_bits += math.prod(info.get_shape()) * element_bits[info.get_dtype()]
    return encoded_bits / source_elements


def convert_exl2(args, work, torch, high, quick):
    from exllamav2.conversion import compile as compiler

    if args.vision:
        raise ValueError("EXL2 in this pack only supports text-only checkpoints.")
    tied = None if quick else exl2_tied_recipe(args.input, torch)
    columns = 2048 if high else 512 if quick or tied else 1024
    decoder_bpw = tied[0] if tied else 4.25
    sys.argv = ["exl2", "-i", str(args.input), "-o", work, "-cf", str(args.output), "-b", str(decoder_bpw),
                "-hb", "6", "-ss", "0", "-l", str(columns), "-ml", str(columns)]
    get_q_module = compiler.get_q_module
    head_reused = False

    def compile_tied_head(job, module):
        nonlocal head_reused
        if module.key != "lm_head":
            return get_q_module(job, module)
        if module.alt_key != "model.embed_tokens":
            raise RuntimeError("The EXL2 runtime did not recognize the tied embedding for the output head.")
        head_reused = True
        return {}

    if tied:
        compiler.get_q_module = compile_tied_head
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(69420)
            try:
                runpy.run_module("exllamav2.conversion.convert_exl2", run_name="__main__")
            except SystemExit as error:
                if error.code not in (None, 0):
                    raise
    finally:
        compiler.get_q_module = get_q_module
    output = args.output / "model.safetensors"
    (args.output / "output.safetensors").replace(output)
    job = json.loads((Path(work) / "job_new.json").read_text(encoding="utf-8"))
    report = {"backend": "ExLlamaV2 0.3.2", "attention": "eager", "calibration_rows": job["dataset_rows"],
              "calibration_columns": job["length"], "measurement_rows": job["measurement_rows"],
              "target_bpw": decoder_bpw, "head_bits": 16 if head_reused else 6,
              "head_storage": "tied_embedding_fp16_on_disk" if head_reused else "packed_exl2",
              "devices": [torch.cuda.get_device_name(0)]}
    if tied:
        if not head_reused:
            raise RuntimeError("The EXL2 compiler did not confirm that the output head reused the input embedding.")
        config_path = args.output / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["quantization_config"]["head_bits"] = 16
        config_path.write_text(json.dumps(config, indent=4), encoding="utf-8")
        report["realized_decoder_bpw"] = exl2_realized_body_bpw(output, tied[1])
    return report


def convert(args):
    configure(args.encoding)
    import torch

    torch.set_num_threads(args.threads)
    args.output.mkdir(exist_ok=True)
    if args.encoding.startswith("onnx-"):
        import onnx_language

        torch.load = safetensors_only
        result = onnx_language.export(args.input, args.output, args.encoding)
        for path in args.input.iterdir():
            if path.name in ASSETS:
                shutil.copyfile(path, args.output / path.name)
        return {**result, "backend": f"Transformers 5.27.0 / ONNX Runtime {onnx_language.ort.__version__}"}

    devices = [index for index in range(torch.cuda.device_count()) if torch.cuda.get_device_capability(index)[0] >= 8]
    if not devices or (args.encoding == "exl2" and devices[0] != 0):
        raise RuntimeError("This Windows EXL pack requires a compatible NVIDIA CUDA GPU (Ampere or newer).")
    devices = devices[:args.gpu_count or len(devices)]
    high = args.depth in ("fidelity", "thorough")
    quick = args.depth == "quick"
    with tempfile.TemporaryDirectory(prefix="mfc-exl-work-") as work:
        # ExLlama can load its own checkpoint state. Model input only comes from the safetensors view.
        load_state = torch.load

        def load_private_state(path, *options, **kwargs):
            if not isinstance(path, (str, Path)) or not Path(path).resolve().is_relative_to(Path(work).resolve()):
                return safetensors_only()
            return load_state(path, *options, **kwargs)

        torch.load = load_private_state
        if args.encoding == "exl2":
            return convert_exl2(args, work, torch, high, quick)

        from exllamav3.conversion.convert_model import main, parser, prepare

        rows, cols = (250, 2048) if high else (32, 512) if quick else (96, 1024)
        options = ["-i", str(args.input), "-w", work, "-o", str(args.output), "-b", "4", "-ss", "262144",
                   "-cr", str(rows), "-cc", str(cols), "-d", ",".join(map(str, devices))]
        if args.vision:
            options.extend(("-vb", "16"))
        parsed, state, ok, error = prepare(parser.parse_args(options))
        if not ok:
            raise RuntimeError(error)
        main(parsed, state)
        if not (args.output / "model.safetensors").is_file():
            raise RuntimeError("ExLlamaV3 did not compile the expected model weights.")
        return {"backend": "ExLlamaV3 1.7.5", "calibration_rows": rows, "calibration_columns": cols,
                "target_bpw": 4, "uncompressed_vision": args.vision, "devices": [torch.cuda.get_device_name(i) for i in devices]}


class Exl2Inference:
    def __init__(self, directory, context=1024):
        from exllamav2 import (
            ExLlamaV2,
            ExLlamaV2Cache,
            ExLlamaV2Config,
            ExLlamaV2Tokenizer,
        )
        from exllamav2.generator import ExLlamaV2BaseGenerator, ExLlamaV2Sampler

        config = ExLlamaV2Config(str(directory))
        config.max_seq_len = min(config.max_seq_len, context)
        self.model = ExLlamaV2(config)
        self.model.load()
        self.tokenizer = ExLlamaV2Tokenizer(config)
        self.generator = ExLlamaV2BaseGenerator(self.model, ExLlamaV2Cache(self.model), self.tokenizer)
        self.sampler = ExLlamaV2Sampler.Settings.greedy()

    def __call__(self, text, count=8):
        start = time.perf_counter()
        completion = self.generator.generate_simple(text, self.sampler, count, seed=43,
                                                     encode_special_tokens=True, completion_only=True)
        return {"text": completion, "seconds": time.perf_counter() - start,
                "generated_tokens": int(self.generator.sequence_ids.shape[-1] - self.tokenizer.encode(text,
                                                                                      encode_special_tokens=True).shape[-1])}


class Exl3Inference:
    def __init__(self, directory, context=1024):
        from exllamav3 import Cache, Config, Generator, Model, Tokenizer

        self.config = Config.from_directory(str(directory))
        if getattr(self.config, "hidden_size", 0) % 128:
            self.config.infer_params.no_reconstruct = True
        self.model = Model.from_config(self.config)
        self.tokenizer = Tokenizer.from_config(self.config)
        cache = Cache(self.model, max_num_tokens=context, max_batch_size=1)
        self.model.load(max_chunk_size=context, max_output_size=1)
        self.generator = Generator(self.model, cache, self.tokenizer, max_batch_size=1, max_chunk_size=context)
        self.vision = None
        if "vision" in self.config.model_classes:
            from language_backend import load_local
            from transformers import AutoTokenizer

            self.vision = Model.from_config(self.config, component="vision")
            self.vision.load(device="cuda:0")
            self.chat = load_local(AutoTokenizer.from_pretrained, directory, local_files_only=True, trust_remote_code=False)

    def video_embeddings(self, frames, fps):
        import torch
        from exllamav3 import MMEmbedding
        from exllamav3.architecture.mm_processing.qwen2 import (
            qwen2_position_embedding_grid_2d,
        )

        group = self.config.vision_pp.temporal_patch_size
        if not group <= len(frames) <= 32 or len(frames) % group != 0 or fps <= 0:
            raise ValueError("Pass up to 32 frames in complete temporal groups at a positive frame rate.")
        patches, _, grid = self.vision.preprocess(list(frames))
        cfg = self.config.vision
        frequency = qwen2_position_embedding_grid_2d(grid, cfg.head_dim, cfg.spatial_merge_size, cfg.rope_theta)
        params = {"causal": False, "grid_thw": torch.tensor([grid], dtype=torch.int), "inv_freq": frequency}
        features = self.vision.forward(patches.unsqueeze(0), params=params).cpu().squeeze(0)
        per_frame = features.shape[0] // grid[0]
        tokens = torch.tensor([[self.config.vision_start_token_id, *([-1] * per_frame), self.config.vision_end_token_id]],
                              dtype=torch.long)
        embeds, text = [], []
        for index, feature in enumerate(features.split(per_frame)):
            alias = f"{{{{mfc_video_{index}}}}}"
            marks = slice(index * per_frame, (index + 1) * per_frame)
            deepstack = [layer.squeeze(0).cpu()[marks] for layer in params.get("deepstack", [])]
            embeds.append(MMEmbedding(embeddings=feature, text_alias=alias, token_string=tokens.clone(),
                                      deepstack_embeddings=deepstack, grid_thw=(1, *grid[1:]),
                                      mrope_merge_size=cfg.spatial_merge_size))
            center = (index * group + (group - 1) / 2) / fps
            text.append(f"<{center:.1f} seconds>{alias}")
        return "".join(text), embeds

    def __call__(self, text, image=None, count=8, *, video=None, fps=2, raw_prompt=False):
        from exllamav3 import GreedySampler

        started = time.perf_counter()
        embeds = []
        if (image is not None or video is not None) and self.vision is None:
            raise ValueError("The EXL3 model does not include a vision tower.")
        if image is not None and video is not None:
            raise ValueError("Pass an image or a video for this invocation.")
        if raw_prompt:
            prompt = text
        else:
            media = [{"type": "image"}] if image is not None else [{"type": "video"}] if video is not None else []
            message = [{"role": "user", "content": [*media, {"type": "text", "text": text}]}]
            prompt = self.chat.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        if image is not None:
            embeds = [self.vision.get_image_embeddings(self.tokenizer, image, text_alias="{{mfc_image}}")]
            prompt = prompt.replace("<|vision_start|><|image_pad|><|vision_end|>", "{{mfc_image}}", 1)
        if video is not None:
            replacement, embeds = self.video_embeddings(video, fps)
            prompt = prompt.replace("<|vision_start|><|video_pad|><|vision_end|>", replacement, 1)
        if any(embedding.text_alias not in prompt for embedding in embeds):
            raise RuntimeError("The original chat template did not place the EXL3 media tokens.")
        response, result = self.generator.generate(prompt, max_new_tokens=count, sampler=GreedySampler(), seed=43,
            stop_conditions=[self.tokenizer.eos_token_id], embeddings=embeds, encode_special_tokens=True,
            completion_only=True, return_last_results=True)
        return {"text": response, "seconds": time.perf_counter() - started,
                "generated_tokens": result["new_tokens"], "prefill_seconds": result["time_prefill"],
                "decode_seconds": result["time_generate"], "media_tokens": sum(item.embeddings.shape[0] for item in embeds),
                "media_segments": len(embeds)}


def smoke(args):
    configure(args.encoding, cuda=args.cuda)
    import torch
    from PIL import Image

    torch.set_num_threads(args.threads)
    torch.load = safetensors_only
    start = time.perf_counter()
    if args.encoding == "exl2":
        result = Exl2Inference(args.input)("The capital of France is")
    elif args.encoding == "exl3":
        runtime = Exl3Inference(args.input)
        if runtime.vision is not None:
            result = runtime("Name the background color in one word.", Image.new("RGB", (224, 224), "red"))
            video = runtime("Name the background color in one word.", video=[Image.new("RGB", (224, 224), "blue")] * 4)
            if result["media_tokens"] <= 0 or video["media_segments"] < 2:
                raise RuntimeError("EXL3 did not pass image embeddings into generation.")
            result["video_probe"] = video
        else:
            result = runtime("The capital of France is", raw_prompt=True)
    else:
        import onnx_language

        runtime = onnx_language.Inference(args.input, args.threads, cuda=args.cuda)
        prompt = "Name the background color in one word."
        if runtime.has_vision:
            red, blue = onnx_language.sample_image("red"), onnx_language.sample_image("blue")
            image = runtime(prompt, image=red, count=3)
            other = runtime(prompt, image=blue, count=1)
            video = runtime(prompt, video=[blue] * 4, count=3)
            if (image["media_segments"] != 1 or video["media_segments"] < 2 or
                    onnx_language.np.allclose(image["logits"], other["logits"], rtol=1e-4, atol=1e-4)):
                raise RuntimeError("ONNX image and video probes did not demonstrate conditioning on their media inputs.")
            image.pop("logits")
            video.pop("logits")
            result = {**image, "video_probe": video}
        else:
            result = runtime("The capital of France is", count=4)
            result.pop("logits")
        result["generated_tokens"] = len(result["tokens"])
    if result["generated_tokens"] <= 0:
        raise RuntimeError("The local inference runtime did not generate a token.")
    return {**result, "load_and_infer_seconds": time.perf_counter() - start}
