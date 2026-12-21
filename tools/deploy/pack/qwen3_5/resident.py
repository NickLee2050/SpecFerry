"""Import source-bound FP16 M16 prefill binaries for the Qwen C128 SoC profile."""

import argparse
import json
import shutil
import struct
import tempfile
from pathlib import Path

from tools.deploy.execute.np101.soc.board_runner import bundle_file, read_json
from tools.deploy.export.checkpoint import sha256
from tools.deploy.pack.np101.qwen import validate_package
from tools.deploy.pack.qwen3_5.compiled import native_manifest


def mixer_record(source, entry, layer):
    """Read public tensor descriptors from the pinned VPMN 1.17 binary format."""
    binary = bundle_file(source, f"{layer}.nb")
    if (
        entry["layer"] != layer
        or entry["binary_sha256"] != sha256(binary)
        or entry["size"] != binary.stat().st_size
    ):
        raise ValueError(f"prefill binary identity differs at layer {layer}")
    attention = layer % 4 == 3
    inputs = 6 if attention else 3
    ports = []
    with binary.open("rb") as stream:
        if stream.read(8) != b"VPMN\x11\x00\x01\x00":
            raise ValueError("unsupported NBG header")
        # A 512-byte header precedes fixed-size descriptors in SDK port order.
        for index in range(inputs + 3):
            stream.seek(512 + 116 * index)
            fields = struct.unpack("<13I", stream.read(52))
            if fields[0] not in (2, 3) or fields[7] not in (0, 1) or fields[8]:
                raise ValueError("unsupported M16 tensor descriptor")
            shape = list(fields[1 : fields[0] + 1])
            ports.append({"shape": shape, "dtype": ("F32", "F16")[fields[7]]})
    if entry["ports"] != [p["shape"] for p in ports]:
        raise ValueError(f"prefill ports differ at layer {layer}")
    record = dict(
        layer=layer,
        path=binary.name,
        graph_version=[1, 1, 35],
        weight_sha256=entry["sources"],
        nbg_sha256=entry["binary_sha256"],
        constant_bytes=entry["size"],
        batch_tokens=16,
        includes_input_norm=True,
        inputs=ports[:inputs],
        outputs=ports[inputs:],
        input_order=list(range(inputs)),
        output_order=list(range(3)),
    )
    if not attention:
        record.update(outer_product="multiply", joint_state_reads=True)
    return record


def import_prefill(source, package, deployment, output):
    """Use the M1 source SDK and verify every layer before publishing the package."""
    if output.exists():
        raise FileExistsError(output)
    weights = deployment / "deployment-manifest.json"
    base = read_json(package / "manifest.json")
    entries = read_json(source / "stream.json")
    if len(entries) != 24 or base["deployment_sha256"] != sha256(weights):
        raise ValueError("expected 24 prefill graphs and a matching M1 deployment")
    graphs = [mixer_record(source, entry, i) for i, entry in enumerate(entries)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary)
        for graph in graphs:
            shutil.copyfile(source / graph["path"], root / graph["path"])
        native = root / "compiled-mixers.txt"
        native.write_text(native_manifest(graphs, mixer=True, sdk=base["sdk"]))
        manifest = dict(
            schema_version=1,
            kind="qwen-delta",
            sdk=base["sdk"],
            graphs=graphs,
            deployment_sha256=base["deployment_sha256"],
            native_manifest_sha256=sha256(native),
        )
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        validate_package(root, read_json(weights), sha256(weights), delta_batch_tokens=16)
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "package", "deployment", "output"):
        parser.add_argument(name, type=Path)
    import_prefill(**vars(parser.parse_args()))
