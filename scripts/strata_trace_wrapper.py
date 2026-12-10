"""Start the Strata server and print the native sampling controls of every generation.

Each generation logs one line such as
    QWEN4_NATIVE_GEN temperature=1.0 top_p=0.95 seed=42 loop_passes=2
so the collector can confirm that the engine itself received the requested pass depth.
The API key is read from STRATA_API_KEY.
"""
from serve.server import StrataEngine, main

original = StrataEngine.sampling_keys


def trace_settings(sampling, **kwargs):
    rendered = original(sampling, **kwargs)
    if kwargs.get("q4s"):
        keys = [word for word in rendered.split()
                if word.split("=", 1)[0] in {"loop_passes", "temperature", "top_p", "seed"}]
        print("QWEN4_NATIVE_GEN " + " ".join(keys), flush=True)
    return rendered


StrataEngine.sampling_keys = staticmethod(trace_settings)
raise SystemExit(main())
