"""Write decoder-only MatMulNBits weights using the pinned ONNX Runtime packer."""

from collections import Counter
from pathlib import Path

import numpy as np
from onnx import AttributeProto, TensorProto, helper, numpy_helper, save_model
from onnx.external_data_helper import _get_all_tensors
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    DefaultWeightOnlyQuantizer,
)


def graph_reads(graph):
    yield from (output.name for output in graph.output)
    for node in graph.node:
        yield from node.input
        for attr in node.attribute:
            if attr.type == AttributeProto.GRAPH:
                yield from graph_reads(attr.g)
            if attr.type == AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    yield from graph_reads(subgraph)


def data_range(tensor):
    data = {field.key: field.value for field in tensor.external_data}
    return int(data["offset"]), int(data["length"])


def write_external(tensor, file, location, source=None):
    offset = file.tell()
    if source is None:
        raw = tensor.raw_data
        length = len(raw)
        file.write(raw)
        tensor.ClearField("raw_data")
    else:
        at, length = data_range(tensor)
        source.seek(at)
        remaining = length
        while remaining:
            chunk = source.read(min(remaining, 8 << 20))
            if not chunk:
                raise ValueError("The ONNX decoder's external data ended early.")
            file.write(chunk)
            remaining -= len(chunk)
    tensor.data_location = TensorProto.EXTERNAL
    tensor.ClearField("external_data")
    for key, value in (("location", location), ("offset", str(offset)), ("length", str(length))):
        tensor.external_data.add(key=key, value=value)


def pack_decoder(graph, path: Path, *, bits: int, block_size: int, symmetric: bool):
    """Pack constant decoder-block matrices. The vision graph and token weights stay unchanged."""
    model = graph.graph
    initializers = {tensor.name: tensor for tensor in model.initializer}
    external_count = sum(tensor.data_location == TensorProto.EXTERNAL for tensor in initializers.values())
    if external_count != sum(tensor.data_location == TensorProto.EXTERNAL for tensor in _get_all_tensors(graph)):
        raise ValueError("This ONNX decoder stores weights outside its top-level initializers.")
    producers = {name: node for node in model.node for name in node.output}
    reads = Counter(graph_reads(model))
    used = set(initializers) | set(producers) | set(reads)
    data = path.with_name(path.name + ".data")
    graph_work = path.with_name(path.name + ".packed")
    data_work = data.with_name(data.name + ".packed")
    quantizer = DefaultWeightOnlyQuantizer(DefaultWeightOnlyQuantConfig(
        bits=bits, block_size=block_size, is_symmetric=symmetric))
    removed_transposes = set()
    transformed = set()
    matrices, source_bytes, packed_bytes = 0, 0, 0
    with data.open("rb") as original, data_work.open("xb") as output:
        for node in model.node:
            if node.domain or node.op_type != "MatMul" or len(node.input) != 2:
                continue
            weight_name = node.input[1]
            transpose = producers.get(weight_name)
            if transpose is not None and transpose.op_type == "Transpose" and len(transpose.input) == 1:
                if len(transpose.attribute) != 1 or list(transpose.attribute[0].ints) != [1, 0]:
                    continue
                weight_name = transpose.input[0]
            elif transpose is not None:
                continue
            weight = initializers.get(weight_name)
            if (weight is None or not weight_name.startswith("text.layers.") or not weight_name.endswith(".weight")
                    or weight.data_type != TensorProto.FLOAT16 or len(weight.dims) != 2
                    or weight.data_location != TensorProto.EXTERNAL):
                continue
            at, length = data_range(weight)
            if length != np.prod(weight.dims, dtype=np.int64) * np.dtype("<f2").itemsize:
                raise ValueError("An ONNX decoder matrix has an invalid byte length.")
            mapped = np.memmap(data, dtype="<f2", mode="r", offset=at, shape=tuple(weight.dims))
            matrix = np.array(mapped.T if transpose is not None else mapped, order="C", copy=True)
            del mapped
            if not np.isfinite(matrix).all():
                raise ValueError("An ONNX decoder matrix contains non-finite weights.")
            packed, scales, zeros = quantizer.qbits_block_quant(matrix)
            if not np.isfinite(scales).all():
                raise ValueError("The ONNX decoder packer produced non-finite scales.")
            names = []
            for index, array in enumerate((packed, scales) if symmetric else (packed, scales, zeros)):
                name = f"{node.output[0]}.mfc_packed_{index}"
                if name in used:
                    raise ValueError("An ONNX value collides with the reserved packed-matrix name.")
                used.add(name)
                names.append(name)
                tensor = numpy_helper.from_array(array, name)
                packed_bytes += array.nbytes
                write_external(tensor, output, data.name)
                model.initializer.append(tensor)
            reads[node.input[1]] -= 1
            if transpose is not None and reads[node.input[1]] == 0:
                removed_transposes.add(node.input[1])
                reads[weight_name] -= 1
            transformed.add(weight_name)
            node.CopyFrom(helper.make_node("MatMulNBits", [node.input[0], *names], list(node.output),
                name=node.name, domain="com.microsoft", K=matrix.shape[0], N=matrix.shape[1],
                block_size=block_size, bits=bits))
            matrices += 1
        for node in list(model.node):
            if node.op_type == "Transpose" and node.output[0] in removed_transposes:
                model.node.remove(node)
        for weight in initializers.values():
            if weight.name in transformed and reads[weight.name] == 0:
                source_bytes += data_range(weight)[1]
                model.initializer.remove(weight)
            elif weight.data_location == TensorProto.EXTERNAL:
                write_external(weight, output, data.name, original)
        if source_bytes <= packed_bytes or matrices == 0:
            raise RuntimeError("ONNX decoder quantization did not reduce the external weight payload.")
    if not any(opset.domain == "com.microsoft" for opset in graph.opset_import):
        graph.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    save_model(graph, graph_work)
    data_work.replace(data)
    graph_work.replace(path)
    return {"bits": bits, "block_size": block_size, "symmetric": symmetric, "packed_matrices": matrices,
            "source_matrix_bytes": source_bytes, "packed_matrix_bytes": packed_bytes}
