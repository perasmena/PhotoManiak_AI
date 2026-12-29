#!/usr/bin/env python3
"""Export SigLIP 2 ONNX text tower to quantized 4-bit (FP32 activations) for ONNX Runtime Android.

Does NOT download any model weights on its own. Pass a local `text_model.onnx` path.

Quantizes BOTH:
  1. MatMul layers via `MatMulNBitsQuantizer(bits=4, block_size=32, is_symmetric=True, accuracy_level=4)`
     (keeps FP32 activations; q4f16 is forbidden due to SIGILL risk on ARM CPUs lacking FEAT_FP16).
  2. The 256k x 768 `Gather` token embedding table via `GatherBlockQuantized` 4-bit by default,
     or INT8 `Gather` fallback when `--gather-int8-fallback` is specified (e.g. if ORT 1.32.0 CPU parity fails).
"""

import argparse
import hashlib
import os
import sys


def compute_sha256(path: str) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def quantize_gather_4bit(model_path: str, output_path: str, block_size: int = 32) -> None:
    """Quantize large Gather token embedding initializers using onnxruntime GatherBlockQuantized."""
    import onnx
    from onnx import helper, numpy_helper
    import numpy as np

    model = onnx.load(model_path)
    init_map = {init.name: init for init in model.graph.initializer}
    new_inits = []
    new_nodes = []
    quantized_count = 0

    for node in model.graph.node:
        if node.op_type != "Gather" or len(node.input) < 2:
            new_nodes.append(node)
            continue
        weight_name = node.input[0]
        if weight_name not in init_map:
            new_nodes.append(node)
            continue
        weight_tensor = init_map[weight_name]
        weights = numpy_helper.to_array(weight_tensor)
        if weights.ndim != 2 or weights.dtype != np.float32 or weights.shape[0] < 10000:
            new_nodes.append(node)
            continue

        vocab, dim = weights.shape
        if dim % block_size != 0:
            raise ValueError(f"Embedding dim {dim} is not divisible by block_size {block_size}")

        n_blocks = dim // block_size
        reshaped = weights.reshape(vocab, n_blocks, block_size)
        # Signed symmetric 4-bit [-8, 7] packed 2 values per uint8 (low nibble = even, high nibble = odd)
        max_abs = np.max(np.abs(reshaped), axis=2, keepdims=True)
        scales = np.where(max_abs > 1e-8, max_abs / 7.0, 1.0).astype(np.float32)
        q = np.clip(np.round(reshaped / scales), -8, 7).astype(np.int8)
        # Convert signed [-8, 7] to unsigned [0, 15] with zero_point = 8 (offset binary for GatherBlockQuantized)
        u = (q + 8).astype(np.uint8)
        packed = (u[:, :, 0::2] | (u[:, :, 1::2] << 4)).reshape(vocab, dim // 2)

        q_name = f"{weight_name}_q4_packed"
        s_name = f"{weight_name}_q4_scales"
        zp_name = f"{weight_name}_q4_zp"
        zp = np.full((vocab, n_blocks // 2 if n_blocks % 2 == 0 else (n_blocks + 1) // 2), 0x88, dtype=np.uint8)

        new_inits.append(numpy_helper.from_array(packed, name=q_name))
        new_inits.append(numpy_helper.from_array(scales.squeeze(-1), name=s_name))
        new_inits.append(numpy_helper.from_array(zp, name=zp_name))

        gbq_node = helper.make_node(
            "GatherBlockQuantized",
            inputs=[q_name, node.input[1], s_name, zp_name],
            outputs=list(node.output),
            name=f"{node.name}_gbq4" if node.name else f"{weight_name}_gbq4",
            domain="com.microsoft",
            bits=4,
            block_size=block_size,
            gather_axis=0,
            quantize_axis=1,
        )
        new_nodes.append(gbq_node)
        del init_map[weight_name]
        quantized_count += 1

    if quantized_count == 0:
        onnx.save(model, output_path)
        return

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(init_map.values())
    model.graph.initializer.extend(new_inits)

    if not any(op.domain == "com.microsoft" for op in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))

    onnx.save(model, output_path)
    print(f"Quantized {quantized_count} Gather embedding table(s) to 4-bit GatherBlockQuantized.")


def quantize_gather_int8(model_path: str, output_path: str) -> None:
    """Fallback: quantize large Gather token embedding initializers to dynamic INT8 via ORT."""
    from onnxruntime.quantization import quantize_dynamic, QuantType

    quantize_dynamic(
        model_input=model_path,
        model_output=output_path,
        op_types_to_quantize=["Gather"],
        weight_type=QuantType.QInt8,
    )
    print("Quantized Gather embedding table(s) using INT8 fallback.")


def export_siglip2_text_q4(input_onnx: str, output_onnx: str, gather_int8_fallback: bool = False) -> None:
    if not os.path.isfile(input_onnx):
        raise FileNotFoundError(f"Input ONNX model not found: {input_onnx}")

    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
        use_legacy_4bits = False
    except ImportError:
        try:
            from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer
            use_legacy_4bits = True
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime quantization tools are required to run export_siglip2_q4.py "
                "(pip install onnx onnxruntime numpy)."
            ) from exc

    tmp_matmul_path = f"{output_onnx}.matmul_q4.tmp.onnx"
    try:
        # Step 1: 4-bit MatMul weights with FP32 activations (accuracy_level=4, block_size=32, symmetric).
        if not use_legacy_4bits:
            quantizer = MatMulNBitsQuantizer(
                model=input_onnx,
                bits=4,
                block_size=32,
                is_symmetric=True,
                accuracy_level=4,
            )
        else:
            quantizer = MatMul4BitsQuantizer(
                model=input_onnx,
                block_size=32,
                is_symmetric=True,
                accuracy_level=4,
            )
        quantizer.process()
        quantizer.model.save_model_to_file(tmp_matmul_path)

        # Step 2: Quantize the 256k x 768 Gather token embedding table.
        if gather_int8_fallback:
            quantize_gather_int8(tmp_matmul_path, output_onnx)
        else:
            quantize_gather_4bit(tmp_matmul_path, output_onnx, block_size=32)
    finally:
        if os.path.exists(tmp_matmul_path):
            os.remove(tmp_matmul_path)

    size_bytes = os.path.getsize(output_onnx)
    sha_hex = compute_sha256(output_onnx)
    print(f"Exported: {output_onnx}")
    print(f"Bytes: {size_bytes}")
    print(f"SHA-256: {sha_hex}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quantize SigLIP 2 text_model.onnx (MatMul Q4 FP32-act + Gather Q4/INT8)."
    )
    parser.add_argument("--input", required=True, help="Local path to onnx/text_model.onnx")
    parser.add_argument("--output", required=True, help="Output path for text_model_q4.onnx")
    parser.add_argument(
        "--gather-int8-fallback",
        action="store_true",
        help="Use INT8 Gather fallback instead of 4-bit GatherBlockQuantized.",
    )
    args = parser.parse_args()
    export_siglip2_text_q4(args.input, args.output, gather_int8_fallback=args.gather_int8_fallback)


if __name__ == "__main__":
    main()
