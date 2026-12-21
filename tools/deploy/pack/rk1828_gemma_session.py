"""Stage a locally converted two-stage Gemma4-12B Session on the build host."""

import argparse
import os
import tempfile
from pathlib import Path

from safetensors import safe_open

from tools.deploy.export.rk1828.common.artifacts import digest, link

CAPACITY = 1024
PART = 512 << 20
HEADER = "specferry-gemma4-12b-c{}-w4a16-m128-session-v1"


def rotary(source: Path, dest: Path, capacity: int | None = None):
    """Keep native NC1HWC2 order, independent of safetensors header size or key order."""
    with safe_open(source, framework="np") as reader:
        for kind in ("cos", "sin"):
            for index, width in enumerate((256, 512)):
                name = f"rope_{kind}_cache_{index}"
                tensor = reader.get_tensor(name)
                expected = (1, width // 16, 1, CAPACITY if capacity is None else capacity, 16)
                if tensor.shape != expected or tensor.dtype.str != "<f2":
                    raise ValueError(f"Incompatible rotary input {name} in {source}")
                tensor.tofile(dest / f"{name}.f16")


def segment(model: Path, dest: Path, capacity: int | None = None):
    weight = model.with_suffix(".weight")
    size = weight.stat().st_size
    with model.open("rb") as stream:
        if stream.read(4) != b"RKNX" or model.stat().st_size >= 1 << 30 or not 0 < size < 5 << 30:
            raise ValueError(f"Invalid segment {model}")
    dest.mkdir()
    os.link(model, dest / "model.rknn")
    rotary(model.with_suffix(".safetensors"), dest, capacity)
    with weight.open("rb") as src:
        for index, offset in enumerate(range(0, size, PART)):
            remaining = min(size - offset, PART)
            with (dest / f"weights-{index}").open("xb") as part:
                while remaining:
                    data = src.read(min(remaining, 8 << 20))
                    if not data:
                        raise ValueError(f"Truncated weights in {weight}")
                    part.write(data)
                    remaining -= len(data)
    return f"{dest.name}\t{model.stat().st_size}\t{size}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embedding", type=Path)
    parser.add_argument("segments", type=Path, nargs=2, help="Front and tail .rknn paths")
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity", type=int, choices=(1024, 2048), default=CAPACITY)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        root = Path(temporary)
        link(args.embedding, root / "gemma-4-12b-it.embed.bin", 262144 * 3840 * 2)
        lines = [HEADER.format(args.capacity)]
        for index, model in enumerate(args.segments):
            if not model.name.endswith(f"_seg{index}.rknn"):
                raise ValueError(f"Expected stage {index} model, got {model}")
            lines.append(segment(model, root / f"seg{index}", args.capacity))
        (root / "session.tsv").write_text("\n".join(lines) + "\n")
        files = sorted(path for path in root.rglob("*") if path.is_file())
        (root / "SHA256SUMS").write_text(
            "".join(f"{digest(path)}  {path.relative_to(root)}\n" for path in files)
        )
        root.rename(args.output)


if __name__ == "__main__":
    main()
