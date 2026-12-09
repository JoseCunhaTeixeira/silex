"""silex: model architecture, training, evaluation, and data generation for
the Silex dispersion-curve-to-soil-profile Transformer.

Keras's backend is torch unless KERAS_BACKEND names another, set before
anything in this package imports keras: Keras 3 picks its backend at its
first import, and its own default, TensorFlow, has no wheels for Python
3.14. torch is a dependency for it, since keras imports only with a backend
installed. The device keras runs on is the scripts' choice (silex.device).
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import sys

os.environ.setdefault("KERAS_BACKEND", "torch")

if "tensorflow" not in sys.modules:
    # keras's own import machinery (keras.src.tree.optree_impl) and
    # keras-hub's top-level __init__ (what `keras_nlp` re-exports, used by
    # network.py for TransformerEncoder/TransformerDecoder/etc.) both
    # unconditionally import tensorflow-only code paths even when the
    # active backend is torch: a stub of the four names they reach, as
    # sigpipe's algorithms/inversion/dispersion/petro/silex.py installs
    # (its comments say each). Remove once keras/keras-hub stop doing this
    # or TensorFlow ships wheels for your Python version.
    class _StubTensorShape:
        pass

    class _StubDType:
        pass

    class _StubTypeSpec:
        pass

    _tf_stub_spec = importlib.machinery.ModuleSpec("tensorflow", loader=None)
    _tf_stub = importlib.util.module_from_spec(_tf_stub_spec)
    setattr(_tf_stub, "TensorShape", _StubTensorShape)  # noqa: B010
    setattr(_tf_stub, "DType", _StubDType)  # noqa: B010
    setattr(_tf_stub, "TypeSpec", _StubTypeSpec)  # noqa: B010
    setattr(_tf_stub, "dtypes", object())  # noqa: B010
    sys.modules["tensorflow"] = _tf_stub
