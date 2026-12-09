"""Small shims so the code runs on both transformers 4.x (common on Colab) and 5.x."""

from __future__ import annotations


def dtype_kwarg(dtype) -> dict:
    """`dtype=` replaced `torch_dtype=` in transformers 4.56; v5 warns on the old name."""
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}
