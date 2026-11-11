"""Private instance of the external backend, isolating benchmark caches.

The original runner patches two functions in conditionalconformal. Loading a
separate instance preserves those optimizations without changing the external
module used by other callers in the same Python process.
"""
import importlib.util
import sys
import conditionalconformal.condconf as upstream

_name = __name__ + "._isolated"
_spec = importlib.util.spec_from_file_location(_name, upstream.__file__)
backend = importlib.util.module_from_spec(_spec)
sys.modules[_name] = backend
_spec.loader.exec_module(backend)

