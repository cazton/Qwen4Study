"""Build the two-pass GGUF loop file used by Test 1 from the published Sushi loop adapter.

The published adapter (loop/loop_adapter_mlx.safetensors inside beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw)
is trained for up to three passes over layers 12 to 27. The looped-qwen4 converter only accepts a
bundle whose pass count matches the request, so this script presents the same file with
num_passes = 2. The converter then writes the shared weights plus the first extra pass. Every
serialized array is compared with the source; contrast (LoopCD) is set to zero.

Usage:
    python export_two_pass.py <pack>/loop <converter.py> <output.gguf>

<converter.py> is the looped-qwen4 module behind `looped-qwen4 gguf-add-loop`, from
github.com/internet-projects/looped-qwen4 at 03eae8c97c8d8367b01ac14e0eeb76e4e8946503.
Needs: pip install gguf numpy safetensors.
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np

SOURCE_SHA256 = "c589e2b94a15703f52f79410dc7d0029502c104d46b4e9c2e6e691ca350ac8fc"
EXPECTED_SHA256 = "0995ed9c51bc0ed3271d62211d9f2dd152b81548ac63453b4e2f315e91a01c8c"


def main(pack, converter, output):
    from importlib.util import module_from_spec, spec_from_file_location
    pack, output = Path(pack), Path(output)
    spec = spec_from_file_location("looped_qwen4_gguf_loop", converter)
    upstream = module_from_spec(spec)
    spec.loader.exec_module(upstream)

    weights = pack / "loop_adapter_mlx.safetensors"
    meta = json.loads((pack / "loop_adapter_mlx.json").read_text())
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    assert digest == meta["sha256"] == SOURCE_SHA256, "Unexpected adapter file"
    assert (meta["num_passes"], meta["core_start"], meta["core_end"]) == (3, 12, 28)
    reference, _ = upstream.bundle_tensors(pack, 2048, 4)
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        (temp / weights.name).symlink_to(weights.resolve())
        (temp / "loop_adapter_mlx.json").write_text(json.dumps({**meta, "num_passes": 2}))
        path = temp / output.name
        upstream.make_loop_file(str(path), [temp], passes=2, omega=0.0)
        tensors = {t.name: t.data for t in gguf.GGUFReader(str(path)).tensors}
        assert tensors.keys() == {k.replace("loop3", "loop2") for k in reference} | {"loop.info.weight"}
        np.testing.assert_array_equal(tensors["loop.info.weight"], [12, 28, 2, 0, 0, 0, 0, 0, 0, 0])
        gates = 0
        for key, source in reference.items():
            actual = tensors[key.replace("loop3", "loop2")]
            if key.endswith(("gs.weight", "gm.weight", "gamma.weight", "opd.weight")):
                assert source.shape[0] == 2
                source = source[:1]
                gates += 1
            np.testing.assert_array_equal(actual, source)
        assert gates == 10
        output.write_bytes(path.read_bytes())
    produced = hashlib.sha256(output.read_bytes()).hexdigest()
    print(json.dumps({"source_sha256": digest, "shared_arrays": len(reference) - gates,
                      "first_extra_pass_arrays": gates, "contrast": 0, "artifact_sha256": produced,
                      "matches_study_artifact": produced == EXPECTED_SHA256}, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:4])
