"""Offline ONNX export and inference for supported language and Qwen3-VL checkpoints."""

import gc
import os
import re
import stat
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import onnxruntime as ort
import torch
from language_backend import load_local
from PIL import Image, ImageDraw
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
)
from transformers.exporters import OnnxConfig, OnnxExporter

MODEL_GRAPH = "model.onnx"
VISION_GRAPH = "vision.onnx"
MEDIA_SIZE = 224
VISION_FAMILY = "qwen3_vl"
VISION_INT8 = "onnx-vision-int8"


class Vision(torch.nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual = visual
        patches = MEDIA_SIZE // visual.config.patch_size
        self.register_buffer("geometry", torch.tensor([[1, patches, patches]]), persistent=False)

    def forward(self, pixel_values):
        features = self.visual(pixel_values, self.geometry)
        return features.pooler_output, torch.stack(features.deepstack_features)


class QwenDecoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.text = model.model.language_model
        self.head = model.lm_head
        self.visual_layers = len(model.config.vision_config.deepstack_visual_indexes)

    def forward(self, input_ids, attention_mask, position_ids, media_indices, vision, deepstack):
        media_present = media_indices[..., None] > 0
        embeds = self.text.embed_tokens(input_ids)
        embeds = torch.where(media_present, vision[media_indices], embeds)
        residuals = [deepstack[layer][media_indices] for layer in range(self.visual_layers)]
        output = self.text(inputs_embeds=embeds, attention_mask=attention_mask, position_ids=position_ids,
                           use_cache=False, visual_pos_masks=media_present, deepstack_visual_embeds=residuals)
        return self.head(output.last_hidden_state[:, -1, :])


class TextDecoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=1).logits


def dense_deepstack(self, hidden_states, visual_pos_masks, visual_embeds):
    # Redundant with the dummy row for non-media tokens. Keeping the mask makes the graph contract explicit.
    return hidden_states + torch.where(visual_pos_masks, visual_embeds, 0.0)


def sample_image(color):
    image = Image.new("RGB", (MEDIA_SIZE, MEDIA_SIZE), color)
    ImageDraw.Draw(image).rectangle((80, 66, 146, 146), fill=(240, 240, 240))
    return image


def decoder_probes(decoder, encoder, config, processor):
    """Compare text, images and video from the source before publishing decoder quantization."""
    prompts = [
        ("Which month comes immediately after May?", {}),
        ("What is the color of the background? Use one word.", {"image": sample_image("green")}),
        ("What is the color of the background? Use one word.", {"image": sample_image("purple")}),
        ("Name the dominant color across this clip.", {"video": [sample_image("blue")] * 4}),
    ]
    for text, media in prompts:
        values = vision_inputs(processor, text, **media)
        positions, indices = media_positions(config, values)
        pixels = values.get("pixel_values", values.get("pixel_values_videos"))
        if pixels is None:
            hidden = config.text_config.hidden_size
            layer_count = len(config.vision_config.deepstack_visual_indexes)
            features = torch.zeros((1, hidden), dtype=torch.float16)
            stacked = torch.zeros((layer_count, 1, hidden), dtype=torch.float16)
        else:
            rows = (MEDIA_SIZE // config.vision_config.patch_size)**2
            features_parts, stacked_parts = zip(*(encoder(segment.to(torch.float16)) for segment in pixels.split(rows)), strict=True)
            features, stacked = with_null_row(torch.cat(features_parts), torch.cat(stacked_parts, dim=1))
        inputs = {"input_ids": values["input_ids"], "attention_mask": values["attention_mask"],
                      "position_ids": positions, "media_indices": indices, "vision": features, "deepstack": stacked}
        reference = decoder(**inputs).float().reshape(-1).numpy().copy()
        yield ({name: tensor.numpy().copy() for name, tensor in inputs.items()}, reference)


def prompt(processor, text, image=None, video=None):
    if image is not None and video is not None:
        raise ValueError("Pass an image or a video for this invocation.")
    media = [{"type": "image"}] if image is not None else [{"type": "video"}] if video is not None else []
    messages = [{"role": "user", "content": [*media, {"type": "text", "text": text}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def vision_inputs(processor, text, image=None, video=None):
    kwargs = {"text": [prompt(processor, text, image, video)], "return_tensors": "pt"}
    if image is not None:
        kwargs.update(images=[image.convert("RGB").resize((MEDIA_SIZE, MEDIA_SIZE))], images_kwargs={"do_resize": False})
    if video is not None:
        from transformers.video_utils import VideoMetadata

        if not 2 <= len(video) <= 32:
            raise ValueError("The ONNX video path supports 2 to 32 decoded frames per clip.")
        frames = [np.asarray(frame.convert("RGB").resize((MEDIA_SIZE, MEDIA_SIZE))) for frame in video]
        metadata = VideoMetadata(total_num_frames=len(frames), fps=2, frames_indices=list(range(len(frames))))
        kwargs.update(videos=[np.stack(frames)], videos_kwargs={"do_resize": False, "do_sample_frames": False,
                                                             "video_metadata": [metadata]})
    return processor(**kwargs)


def media_positions(config, values):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    slots = values.get("mm_token_type_ids", torch.zeros_like(values["input_ids"])) != 0
    shape = values["input_ids"].shape
    if not slots.any():
        return torch.arange(shape[1]).reshape(1, 1, -1).expand(3, shape[0], -1), torch.zeros(shape, dtype=torch.long)
    helper = SimpleNamespace(config=config)
    helper.get_vision_position_ids = lambda *args, **kwargs: Qwen3VLModel.get_vision_position_ids(helper, *args, **kwargs)
    positions, _ = Qwen3VLModel.get_rope_index(helper, values["input_ids"], values["mm_token_type_ids"],
        values.get("image_grid_thw"), values.get("video_grid_thw"), values.get("attention_mask"))
    indices = torch.zeros(shape, dtype=torch.long)
    indices[slots] = torch.arange(1, int(slots.sum()) + 1)
    return positions, indices


def with_null_row(vision, stacked):
    return (torch.cat((torch.zeros_like(vision[:1]), vision)),
            torch.cat((torch.zeros_like(stacked[:, :1]), stacked), dim=1))


def save_graph(module, inputs, directory, name, dynamic_shapes=None, optimize=False):
    exporter = OnnxExporter()
    config = OnnxConfig(dynamic_shapes=dynamic_shapes, optimize=optimize, opset_version=23)
    result = exporter.export(module, inputs, config=config)
    exporter.save_program(result.program, directory / name)


def pack_int8(directory):
    """Store constant linear weights in symmetric per-output INT8 and retain floating-point activations."""
    from onnx import TensorProto, helper, numpy_helper

    path = directory / MODEL_GRAPH
    graph = onnx.load(path)
    matrices = {node.input[1] for node in graph.graph.node if node.op_type == "MatMul" and len(node.input) == 2}
    dequantizers = []
    used_names = {value.name for value in graph.graph.initializer}
    used_names.update(name for node in graph.graph.node for name in node.output)
    for weight in list(graph.graph.initializer):
        if weight.name not in matrices or weight.data_type != TensorProto.FLOAT or len(weight.dims) != 2:
            continue
        name = weight.name
        packed_name, scale_name = f"{name}.mfc_int8", f"{name}.mfc_scale"
        if packed_name in used_names or scale_name in used_names:
            raise RuntimeError("The ONNX graph already contains a reserved quantization tensor name.")
        used_names.update((packed_name, scale_name))
        data = numpy_helper.to_array(weight)
        scale = np.maximum(np.max(np.abs(data), axis=0) / np.float32(127), np.float32(1e-12))
        if not np.isfinite(scale).all():
            raise RuntimeError("A linear layer contains invalid floating-point weights.")
        codes = np.clip(np.rint(data / scale), -127, 127).astype(np.int8)
        graph.graph.initializer.remove(weight)
        graph.graph.initializer.extend([numpy_helper.from_array(codes, packed_name), numpy_helper.from_array(scale, scale_name)])
        dequantizers.append(helper.make_node("DequantizeLinear", [packed_name, scale_name], [name], axis=1))
    if not dequantizers:
        raise RuntimeError("ONNX export did not yield float matrices eligible for INT8 weight compression.")
    nodes = list(graph.graph.node)
    graph.graph.ClearField("node")
    graph.graph.node.extend([*dequantizers, *nodes])
    data = path.with_name(path.name + ".data")
    data.unlink(missing_ok=True)
    onnx.save_model(graph, path, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=data.name, size_threshold=1024)
    return len(dequantizers)


def export(source: Path, output: Path, encoding: str):
    config = load_local(AutoConfig.from_pretrained, source)
    has_vision = config.model_type == VISION_FAMILY
    decoder_int8 = encoding == VISION_INT8
    if decoder_int8 and not has_vision:
        raise ValueError("The low-VRAM multimodal ONNX recipe requires Qwen3-VL.")
    dtype = torch.float16 if encoding in {"onnx-fp16", VISION_INT8} else torch.float32
    loader = AutoModelForImageTextToText if has_vision else AutoModelForCausalLM
    model = load_local(loader.from_pretrained, source, use_safetensors=True, attn_implementation="eager", dtype=dtype).eval()
    output.mkdir(exist_ok=True)
    sequence = torch.export.Dim.AUTO
    probes = []
    with torch.inference_mode():
        if has_vision:
            from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

            processor = load_local(AutoProcessor.from_pretrained, source)
            values = vision_inputs(processor, "Name the background color in one word.", image=sample_image("red"))
            positions, indices = media_positions(config, values)
            pixels = values["pixel_values"].to(dtype)
            encoder = Vision(model.model.visual).eval()
            save_graph(encoder, {"pixel_values": pixels}, output, VISION_GRAPH)
            features, deepstack = with_null_row(*encoder(pixels))
            decoder = QwenDecoder(model).eval()
            media = torch.export.Dim.AUTO
            original = Qwen3VLTextModel._deepstack_process
            Qwen3VLTextModel._deepstack_process = dense_deepstack
            try:
                if decoder_int8:
                    probes.extend(decoder_probes(decoder, encoder, config, processor))
                save_graph(decoder, {"input_ids": values["input_ids"], "attention_mask": values["attention_mask"],
                    "position_ids": positions, "media_indices": indices, "vision": features, "deepstack": deepstack}, output, MODEL_GRAPH,
                    {"input_ids": {1: sequence}, "attention_mask": {1: sequence}, "position_ids": {2: sequence},
                         "media_indices": {1: sequence}, "vision": {0: media}, "deepstack": {1: media}})
            finally:
                Qwen3VLTextModel._deepstack_process = original
            del encoder, decoder
        else:
            tokenizer = load_local(AutoTokenizer.from_pretrained, source)
            values = tokenizer("The most common color for a stop sign is", return_tensors="pt")
            decoder = TextDecoder(model).eval()
            if encoding == "onnx-int8":
                for text in ("The capital of France is", "The smallest prime number is", "The opposite of winter is"):
                    inputs = dict(tokenizer(text, return_tensors="pt"))
                    reference = decoder(**inputs).float().reshape(-1).numpy().copy()
                    probes.append(({key: value.numpy() for key, value in inputs.items()}, reference))
            save_graph(decoder, {"input_ids": values["input_ids"], "attention_mask": values["attention_mask"]},
                       output, MODEL_GRAPH, {"input_ids": {1: sequence}, "attention_mask": {1: sequence}}, optimize=True)
            del decoder
    del model
    gc.collect()
    packed_matrices = pack_int8(output) if encoding == "onnx-int8" else 0
    decoder_packing = None
    if decoder_int8:
        from onnx_weights import pack_decoder

        path = output / MODEL_GRAPH
        decoder_packing = pack_decoder(validate_graph(path), path, bits=8, block_size=32, symmetric=True)
        packed_matrices = decoder_packing["packed_matrices"]
    fidelity = check_logits(output, probes) if probes else None
    return {"opset": 23, "encoding": encoding, "vision": has_vision, "kv_cache": False,
            "int8_weight_matrices": packed_matrices, "decoder_packing": decoder_packing, "fidelity": fidelity}


def plain_file(file):
    status = file.lstat()
    if not stat.S_ISREG(status.st_mode) or getattr(status, "st_file_attributes", 0) & 0x400:
        raise ValueError(f"Expected a regular ONNX package file: {file.name}")
    return status.st_size


def validate_graph(file):
    if not 0 < plain_file(file) <= 128 << 20:
        raise ValueError("ONNX graph exceeds the supported metadata size.")
    graph = onnx.load(file, load_external_data=False)
    expected = file.name + ".data"
    data_size = None
    for tensor in onnx.external_data_helper._get_all_tensors(graph):
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        fields = {value.key: value.value for value in tensor.external_data}
        if (len(fields) != len(tensor.external_data) or set(fields) != {"location", "offset", "length"}
                or fields["location"] != expected or not all(re.fullmatch(r"[0-9]{1,18}", fields[key])
                                                               for key in ("offset", "length"))):
            raise ValueError("An ONNX tensor has an invalid external-data path or range.")
        if data_size is None:
            data_size = plain_file(file.with_name(expected))
        offset, length = int(fields["offset"]), int(fields["length"])
        if length <= 0 or offset + length > data_size:
            raise ValueError("An ONNX tensor extends past its verified weights file.")
    return graph


def check_logits(directory, probes):
    file = directory / MODEL_GRAPH
    validate_graph(file)
    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    options.log_severity_level = 3
    session = ort.InferenceSession(str(file), sess_options=options, providers=["CPUExecutionProvider"])
    overlap, cosine = [], []
    for inputs, reference in probes:
        output = session.run(None, inputs)[0].reshape(-1).astype(np.float32, copy=False)
        if output.shape != reference.shape or not np.isfinite(output).all():
            raise RuntimeError("ONNX quantization verification returned invalid logits.")
        first = np.argpartition(reference, -5)[-5:]
        second = np.argpartition(output, -5)[-5:]
        overlap.append(len(np.intersect1d(first, second)))
        cosine.append(float(np.dot(reference, output) / (np.linalg.norm(reference) * np.linalg.norm(output))))
    if not all(np.isfinite(score) and score >= 0.99 for score in cosine) or sum(overlap) < 3 * len(overlap):
        raise RuntimeError(f"ONNX quantization failed the held-out logit check against the supplied weights. "
                           f"Top-five overlap: {overlap}, logit cosine: {[round(value, 5) for value in cosine]}.")
    return {"top5_overlap": overlap, "logit_cosine": cosine, "minimum_cosine": 0.99, "minimum_mean_top5_overlap": 3}


class Inference:
    def __init__(self, directory, threads, cuda=False):
        self.config = load_local(AutoConfig.from_pretrained, directory)
        self.has_vision = self.config.model_type == VISION_FAMILY
        self.processor = load_local((AutoProcessor if self.has_vision else AutoTokenizer).from_pretrained, directory)
        tokenizer = self.processor.tokenizer if self.has_vision else self.processor
        eos = load_local(GenerationConfig.from_pretrained, directory, local_files_only=True).eos_token_id \
            if (directory / "generation_config.json").is_file() else tokenizer.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        graphs = [MODEL_GRAPH, VISION_GRAPH] if self.has_vision else [MODEL_GRAPH]
        provider = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"ONNX Runtime cannot use {provider} in this installation.")
        providers = [provider]
        if cuda:
            ort.preload_dlls(directory=os.environ.get("MFC_ONNX_CUDA_DLLS"))
            if self.has_vision:
                providers = [(provider, {"arena_extend_strategy": "kSameAsRequested",
                                         "cudnn_conv_algo_search": "HEURISTIC",
                                         "cudnn_conv_use_max_workspace": "0"})]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3
        self.sessions = {}
        for name in graphs:
            file = directory / name
            validate_graph(file)
            session = ort.InferenceSession(str(file), sess_options=options, providers=providers)
            if session.get_providers()[0] != provider:
                raise RuntimeError(f"ONNX Runtime fell back from {provider} while loading {name}.")
            self.sessions[name] = session
        self.dtype = np.float16 if self.has_vision and self.sessions[VISION_GRAPH].get_inputs()[0].type == "tensor(float16)" else np.float32

    def __call__(self, text, *, image=None, video=None, count=6):
        started = time.perf_counter()
        encoded, media_count = 0, 0
        text_tokenizer = self.processor.tokenizer if self.has_vision else self.processor
        media = {}
        if self.has_vision:
            values = vision_inputs(self.processor, text, image, video)
            session = self.sessions[VISION_GRAPH]
            positions, indices = media_positions(self.config, values)
            layer_count = len(self.config.vision_config.deepstack_visual_indexes)
            hidden = self.config.text_config.hidden_size
            vision = np.zeros((1, hidden), dtype=self.dtype)
            stacked = np.zeros((layer_count, 1, hidden), dtype=self.dtype)
            pixels = values.get("pixel_values", values.get("pixel_values_videos"))
            if pixels is not None:
                segment_rows = (MEDIA_SIZE // self.config.vision_config.patch_size)**2
                batches = [session.run(None, {"pixel_values": segment.numpy().astype(self.dtype, copy=False)})
                           for segment in pixels.split(segment_rows)]
                vision = np.concatenate((vision, *(batch[0] for batch in batches)), axis=0)
                stacked = np.concatenate((stacked, *(batch[1] for batch in batches)), axis=1)
                media_count = int(indices.max())
                if media_count <= 0 or media_count != vision.shape[0] - 1:
                    raise RuntimeError("ONNX vision embeddings do not match the processor's media tokens.")
                encoded = len(batches)
            media = {"position_ids": positions.numpy(), "media_indices": indices.numpy(), "vision": vision, "deepstack": stacked}
        else:
            if image is not None or video is not None:
                raise ValueError("This ONNX package contains a text model.")
            values = text_tokenizer(text, return_tensors="pt")
        ids = values["input_ids"].numpy()
        mask = values["attention_mask"].numpy()
        if ids.shape[1] < 2 or ids.shape[1] + count > 4096:
            raise ValueError("The packaged ONNX runner supports sequences from 2 to 4096 tokens.")
        tokens, first_logits = [], None
        first_time = None
        session = self.sessions[MODEL_GRAPH]
        for _ in range(count):
            outputs = session.run(None, dict(input_ids=ids, attention_mask=mask, **media))
            logits = outputs[0].reshape(-1, outputs[0].shape[-1])[-1].astype(np.float32, copy=False)
            if not np.isfinite(logits).all():
                raise RuntimeError("ONNX Runtime produced invalid logits.")
            if first_logits is None:
                first_logits, first_time = logits, time.perf_counter() - started
            chosen = int(logits.argmax())
            tokens.append(chosen)
            if chosen in self.eos_ids:
                break
            ids = np.concatenate((ids, [[chosen]]), axis=1)
            mask = np.concatenate((mask, [[1]]), axis=1)
            if self.has_vision:
                ids_pos = media["position_ids"]
                next_pos = int(ids_pos.max()) + 1
                media["position_ids"] = np.concatenate((ids_pos, np.full((3, 1, 1), next_pos, dtype=ids_pos.dtype)), axis=2)
                media["media_indices"] = np.concatenate((media["media_indices"], [[0]]), axis=1)
        return {"text": text_tokenizer.decode(tokens, skip_special_tokens=True), "tokens": tokens, "logits": first_logits,
                "seconds": time.perf_counter() - started, "first_token_seconds": first_time,
                "media_segments": encoded, "media_tokens": media_count}
