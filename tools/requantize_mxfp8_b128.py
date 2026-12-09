#!/usr/bin/env python3
"""Requantize a DeepSeek V4.1 MXFP8 [1, 32] checkpoint to FP8 [128, 128].

Uses the smallest power-of-two scale that covers each block's absolute maximum
and rounds E4M3FN values to nearest, ties to even. Unquantized tensors are copied
verbatim, including any existing draft tensors. Requires Python 3.10+ and a C++
compiler on Linux. A hidden sibling directory holds resumable output.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import stat
import subprocess
import tempfile
import time

INDEX = "model.safetensors.index.json"
BINARY_HEADER_LIMIT = 100_000_000
CHUNK = 8 * 1024 * 1024
BLOCK = 128
GROUP = 32


def read_header(file):
    length = struct.unpack("<Q", file.read(8))[0]
    if not 0 < length <= BINARY_HEADER_LIMIT:
        raise ValueError(f"Invalid Safetensors header length in {file.name}: {length}")
    return json.loads(file.read(length)), length + 8


def read_data(file, position, size):
    result = bytearray(size)
    file.seek(position)
    if file.readinto(result) != size:
        raise EOFError(f"Short read in {file.name} at {position}")
    return result


def tensor_shape(info, dtype, dimensions):
    shape = tuple(info["shape"])
    start, end = info["data_offsets"]
    if len(shape) != dimensions or info["dtype"] != dtype or any(n <= 0 for n in shape):
        raise ValueError(f"Unexpected tensor metadata: {info}")
    if end - start != shape[0] * shape[1]:
        raise ValueError(f"Invalid one-byte tensor size: {info}")
    return shape


def output_plan(header, input_keys):
    if set(header).difference({"__metadata__"}) != input_keys:
        raise ValueError("Shard header does not match source index")
    layout = {}
    offset = 0
    for name, info in header.items():
        if name == "__metadata__":
            layout[name] = info
            continue
        dtype, shape = info["dtype"], info["shape"]
        start, end = info["data_offsets"]
        size = end - start
        output_name = name
        if name.endswith(".weight_scale"):
            prefix = name.removesuffix(".weight_scale")
            rows, cols = tensor_shape(header[prefix + ".weight"], "F8_E4M3", 2)
            if cols % GROUP or tensor_shape(info, "U8", 2) != (rows, cols // GROUP):
                raise ValueError(f"Invalid MXFP8 group layout: {name}")
            dtype = "F8_E8M0"
            shape = [(rows + BLOCK - 1) // BLOCK, (cols + BLOCK - 1) // BLOCK]
            size = shape[0] * shape[1]
            output_name = prefix + ".scale"
        if output_name in layout:
            raise ValueError(f"Output tensor name collision: {output_name}")
        layout[output_name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    return layout, offset


def copy_tensor(source, output, position, size):
    source.seek(position)
    while size:
        chunk = source.read(min(CHUNK, size))
        if not chunk:
            raise EOFError(f"Short read in {source.name}")
        output.write(chunk)
        size -= len(chunk)


def load_kernel(build_dir):
    helper = Path(__file__).with_suffix(".cpp")
    library = build_dir / "requantize.so"
    subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-fPIC", "-shared", str(helper), "-o", str(library)],
        check=True,
    )
    kernel = ctypes.CDLL(str(library)).requantize_b128
    kernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    kernel.restype = ctypes.c_int
    return kernel


def quantize_pair(source, position, weight, scale, kernel):
    rows, cols = weight["shape"]
    weight_data = read_data(source, position + weight["data_offsets"][0], rows * cols)
    scale_data = read_data(source, position + scale["data_offsets"][0], rows * (cols // GROUP))
    output = bytearray(len(weight_data))
    output_scale = bytearray(((rows + BLOCK - 1) // BLOCK) * ((cols + BLOCK - 1) // BLOCK))

    def address(data):
        return ctypes.addressof(ctypes.c_char.from_buffer(data))

    result = kernel(address(weight_data), address(scale_data), rows, cols, address(output), address(output_scale))
    if result:
        raise ValueError(
            f"MXFP8 kernel rejected weight at offset {weight['data_offsets'][0]}: "
            f"{['', 'invalid shape', 'NaN scale', 'NaN weight'][result]}"
        )
    return output, output_scale


def check_shard(path, expected, payload_size):
    if not path.exists():
        return False
    with path.open("rb") as file:
        actual, start = read_header(file)
        if actual != expected or os.fstat(file.fileno()).st_size != start + payload_size:
            raise ValueError(f"Existing shard does not match this conversion: {path}")
    return True


def convert_shard(source, stage, shard, input_keys, kernel, link_unchanged):
    started = time.monotonic()
    source_path = source / shard
    output_path = stage / shard
    with source_path.open("rb") as original:
        source_stat = os.fstat(original.fileno())
        header, start = read_header(original)
        layout, size = output_plan(header, input_keys)
        if check_shard(output_path, layout, size):
            return size, "resumed", time.monotonic() - started
        # Source scales may precede the corresponding weights. Reserve their
        # output ranges, then fill the scales while processing each weight.
        temporary = stage / ("." + shard + ".tmp")
        if link_unchanged and layout == header and not any(key.endswith(".weight_scale") for key in input_keys):
            temporary.unlink(missing_ok=True)
            temporary.symlink_to(os.path.relpath(source_path, stage))
            if not check_shard(temporary, layout, size):
                raise RuntimeError(f"Failed to verify {temporary}")
            temporary.rename(output_path)
            return size, "linked", time.monotonic() - started
        raw_header = json.dumps(layout, separators=(",", ":"), ensure_ascii=True).encode()
        raw_header += b" " * (-len(raw_header) % 8)
        with temporary.open("wb", buffering=CHUNK) as output:
            output.write(struct.pack("<Q", len(raw_header)))
            output.write(raw_header)
            base = 8 + len(raw_header)
            for name, info in header.items():
                if name == "__metadata__" or name.endswith(".weight_scale"):
                    continue
                input_start, input_end = info["data_offsets"]
                output.seek(base + layout[name]["data_offsets"][0])
                prefix = name.removesuffix(".weight")
                source_scale = prefix + ".weight_scale"
                if name.endswith(".weight") and source_scale in header:
                    values, scales = quantize_pair(original, start, info, header[source_scale], kernel)
                    output.write(values)
                    output.seek(base + layout[prefix + ".scale"]["data_offsets"][0])
                    output.write(scales)
                else:
                    copy_tensor(original, output, start + input_start, input_end - input_start)
            output.flush()
            os.fsync(output.fileno())
        if not check_shard(temporary, layout, size):
            raise RuntimeError(f"Failed to verify {temporary}")
        current = source_path.stat()
        if (source_stat.st_size, source_stat.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
            raise RuntimeError(f"Input shard changed during conversion: {source_path}")
        temporary.rename(output_path)
    return size, "converted", time.monotonic() - started


def write_json(path, data):
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=True, indent=2) + "\n")
    temporary.replace(path)


def prepare(source):
    config = json.loads((source / "config.json").read_bytes())
    quantization = config.get("quantization_config", {})
    if config.get("model_type") != "deepseek_v41" or (
        quantization.get("quant_method"),
        quantization.get("weight_block_size"),
        quantization.get("scale_fmt"),
    ) != ("mxfp8", [1, 32], "ue8m0"):
        raise ValueError("Expected a DeepSeek V4.1 MXFP8 [1, 32] UE8M0 checkpoint")
    index_bytes = (source / INDEX).read_bytes()
    weights = json.loads(index_bytes)["weight_map"]
    output_weights = {}
    shards = {}
    for key, shard in weights.items():
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid source shard path: {shard}")
        shards.setdefault(shard, set()).add(key)
        if key.endswith(".weight_scale"):
            prefix = key.removesuffix(".weight_scale")
            if weights.get(prefix + ".weight") != shard:
                raise ValueError(f"Weight and scale must be colocated: {key}")
            key = prefix + ".scale"
        if key in output_weights:
            raise ValueError(f"Output index collision: {key}")
        output_weights[key] = shard
    if not any(key.endswith(".weight_scale") for key in weights):
        raise ValueError("No MXFP8 scales found")
    config["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp8",
    }
    return config, output_weights, shards, hashlib.sha256(index_bytes).hexdigest()


def copy_assets(source, stage):
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
        "configuration.json",
        "README.md",
        "LICENSE",
    ):
        if (source / name).is_file():
            shutil.copyfile(source / name, stage / name)
    if (source / "encoding").is_dir():
        shutil.copytree(
            source / "encoding", stage / "encoding", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
        )


def inherit_permissions(source, destination):
    original = source.stat()
    mode = stat.S_IMODE(original.st_mode) & 0o777
    if os.geteuid() == 0:
        os.chown(destination, original.st_uid, original.st_gid)
    elif original.st_uid != os.geteuid():
        mode &= 0o700
    destination.chmod(mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4, help="number of shards converted concurrently")
    parser.add_argument(
        "--link-unchanged",
        action="store_true",
        help="reuse completely unchanged shards via relative symlinks; keep the source available",
    )
    parser.add_argument("--shard", help="convert a single shard into staging and leave the checkpoint unpublished")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents:
        parser.error("output must be outside the source directory")
    if output.exists():
        parser.error(f"output already exists: {output}")
    config, output_weights, shards, source_index_hash = prepare(source)
    if args.shard and args.shard not in shards:
        parser.error(f"shard not present in source index: {args.shard}")
    stage = output.with_name("." + output.name + ".partial")
    stage.mkdir(mode=0o700, exist_ok=True)
    helper = Path(__file__).with_suffix(".cpp")
    identity = {
        "source": str(source),
        "source_index_sha256": source_index_hash,
        "source_config_sha256": hashlib.sha256((source / "config.json").read_bytes()).hexdigest(),
        "converter_sha256": hashlib.sha256(Path(__file__).read_bytes() + helper.read_bytes()).hexdigest(),
        "quantization": config["quantization_config"],
    }
    with (stage / ".lock").open("a") as lock, tempfile.TemporaryDirectory(prefix="mxfp8-b128-") as build:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = stage / "conversion.json"
        if state.exists():
            recorded = json.loads(state.read_text())
            if any(recorded.get(key) != value for key, value in identity.items()):
                raise ValueError(f"Staging directory belongs to a different conversion: {stage}")
        else:
            write_json(state, identity)
        kernel = load_kernel(Path(build))
        selected = [args.shard] if args.shard else sorted(shards, key=lambda name: -(source / name).stat().st_size)
        total = 0
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {
                pool.submit(convert_shard, source, stage, name, shards[name], kernel, args.link_unchanged): name
                for name in selected
            }
            try:
                for i, future in enumerate(as_completed(futures), 1):
                    name = futures[future]
                    size, mode, elapsed = future.result()
                    total += size
                    print(f"[{i}/{len(selected)}] {mode} {name}: {size / 2**30:.2f} GiB in {elapsed:.1f}s", flush=True)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        if args.shard:
            print(f"Staged {args.shard} in {stage}")
            return
        copy_assets(source, stage)
        write_json(stage / "config.json", config)
        write_json(stage / INDEX, {"metadata": {"total_size": total}, "weight_map": output_weights})
        linked_shards = sorted(name for name in shards if (stage / name).is_symlink())
        write_json(
            state,
            {
                **identity,
                "tensor_count": len(output_weights),
                "shard_count": len(shards),
                "linked_shards": linked_shards,
                "payload_bytes": total,
                "has_mtp_weights": any(k.startswith("mtp.") for k in output_weights),
            },
        )
        if output.exists():
            raise FileExistsError(output)
        for path in sorted(stage.rglob("*"), key=lambda path: -len(path.parts)):
            if path.is_symlink():
                continue
            corresponding = source / path.relative_to(stage)
            inherit_permissions(corresponding if corresponding.exists() else source / "config.json", path)
        inherit_permissions(source, stage)
        stage.rename(output)
        (output / ".lock").unlink()
        print(f"Published {output}: {len(shards)} shards, {total / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
