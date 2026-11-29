"""Install the Phase-2 SD adapter in the client and in every spawned vLLM worker.

The lane launcher puts this directory first on PYTHONPATH and sets
VCH2_ADAPTER_BOOTSTRAP to one bootstrap script of phase2/native/<family>/.
"""
import os

if os.environ.get("VCH2_ADAPTER_BOOTSTRAP"):
    try:
        import runpy
        import sys
        _saved = list(sys.path)
        runpy.run_path(os.environ["VCH2_ADAPTER_BOOTSTRAP"], run_name="__vch2_adapter__")
        sys.path[:] = _saved + [p for p in sys.path if p not in _saved]
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(86)
