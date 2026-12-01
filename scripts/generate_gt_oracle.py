"""Capture PyTorch greater-than results for the browser comparison fixture."""

from __future__ import annotations

import argparse
import importlib
import json
import operator
from collections.abc import Callable, Iterator
from itertools import product
from pathlib import Path
from typing import Protocol, cast


class _OracleTensor(Protocol):
    dtype: object
    shape: tuple[int, ...]
    requires_grad: bool

    def reshape(self, *shape: int) -> _OracleTensor: ...
    def __getitem__(self, index: slice) -> _OracleTensor: ...
    def tolist(self) -> object: ...


class _OracleVersion(Protocol):
    git_version: str


class _OracleModule(Protocol):
    __version__: str
    version: _OracleVersion
    bool: object
    float32: object
    int64: object

    def tensor(self, data: object, *, dtype: object) -> _OracleTensor: ...
    def gt(self, left: object, right: object) -> _OracleTensor: ...
    def set_default_dtype(self, dtype: object) -> None: ...
    def set_num_threads(self, count: int) -> None: ...
    def set_num_interop_threads(self, count: int) -> None: ...


torch = cast(_OracleModule, importlib.import_module("torch"))
# The cases deliberately include numeric values that comparison rejects.
reflected_gt = cast("Callable[[object, object], _OracleTensor]", operator.gt)
VALUES = {
    "bool": (False, True, False),
    "int32": (2, -1, 0),
    "int64": (2**53 + 1, -(2**53), 0),
    "float16": (1.0, -0.0, float("nan")),
    "bfloat16": (1.0, -0.0, float("nan")),
    "float32": (1.0, 0.0, float("nan")),
}
SCALARS = {
    "true": True,
    "negative": -1,
    "int32_wrap": 2**32 + 1,
    "int64_inexact": 2**53 + 1,
    "int64_min": -(2**63),
    "uint64_min": 2**63,
    "uint64_max": 2**64 - 1,
    "negative_overflow": -(2**63) - 1,
    "positive_overflow": 2**64,
    "wrapped_half": 1 - 2**-13,
    "wrapped_bfloat": 1 - 2**-10,
    "negative_zero": -0.0,
    "nan": float("nan"),
    "inf": float("inf"),
    "complex": 2 + 0j,
    "string": "1",
}


def observe(
    operation: Callable[[object, object], _OracleTensor], left: object, right: object
) -> dict[str, object]:
    try:
        result = operation(left, right)
    except (
        TypeError,
        RuntimeError,
        OverflowError,
        ValueError,
        NotImplementedError,
    ) as error:
        return {"error": type(error).__name__}
    assert result.dtype is torch.bool and not result.requires_grad
    return {"shape": list(result.shape), "values": result.tolist()}


def tensor(name: str, form: str, *, left: bool) -> _OracleTensor:
    values = VALUES[name]
    data = values[0] if form == "scalar" else list(values)
    result = torch.tensor(data, dtype=getattr(torch, name))
    if form == "broadcast":
        return result.reshape(3, 1) if left else result.reshape(1, 3)
    if form == "empty":
        return result[:0].reshape(0, 1)
    return result


def tensor_cases() -> Iterator[dict[str, object]]:
    forms = (
        ("scalar", "scalar"),
        ("scalar", "vector"),
        ("vector", "scalar"),
        ("vector", "vector"),
        ("broadcast", "broadcast"),
        ("empty", "broadcast"),
    )
    for left, right, (left_form, right_form) in product(VALUES, VALUES, forms):
        a = tensor(left, left_form, left=True)
        b = tensor(right, right_form, left=False)
        yield {
            "left": [left, left_form],
            "right": [right, right_form],
            "gt": observe(torch.gt, a, b),
        }


def scalar_cases() -> Iterator[dict[str, object]]:
    for dtype, form, (label, value) in product(
        VALUES, ("scalar", "vector"), SCALARS.items()
    ):
        operand = tensor(dtype, form, left=True)
        yield {
            "tensor": [dtype, form],
            "number": label,
            "free": observe(torch.gt, operand, value),
            "reverse_gt": observe(reflected_gt, value, operand),
        }


def integer_rounding_cases() -> Iterator[dict[str, object]]:
    layouts = (("float16", 11), ("bfloat16", 8), ("float32", 24))
    for (target, mantissa), exponent in product(layouts, (15, 23, 31, 54, 62)):
        if (target == "float16" and exponent > 15) or exponent < mantissa:
            continue
        first = 2**exponent
        midpoint = 2 ** (exponent - mantissa)
        for sign in (-1, 1):
            values = [sign * (first + midpoint + offset) for offset in (-1, 0, 1)]
            exact = torch.tensor(values, dtype=torch.int64)
            rounded = torch.tensor([sign * first], dtype=getattr(torch, target))
            yield {
                "target": target,
                "first": str(sign * first),
                "words": [str(value) for value in values],
                "gt": observe(torch.gt, exact, rounded),
                "lt": observe(torch.gt, rounded, exact),
            }


def fixture_text() -> str:
    metadata = {"torch": str(torch.__version__), "commit": torch.version.git_version}
    sections = (
        ("pairs", tensor_cases()),
        ("scalars", scalar_cases()),
        ("integer_rounding", integer_rounding_cases()),
    )
    members = [
        f"  {json.dumps(key)}: {json.dumps(value)}" for key, value in metadata.items()
    ]
    for name, rows in sections:
        encoded = ",\n".join(
            f"    {json.dumps(row, separators=(',', ':'), allow_nan=False)}"
            for row in rows
        )
        members.append(f"  {json.dumps(name)}: [\n{encoded}\n  ]")
    return "{\n" + ",\n".join(members) + "\n}\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    if (
        str(torch.__version__) != "2.14.0"
        or torch.version.git_version != "08187d9e0fba026dc8217405802ab5381dc88d90"
    ):
        raise RuntimeError("This fixture requires the pinned PyTorch 2.14.0 oracle.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32)
    output = (
        Path(__file__).resolve().parents[1]
        / "js-tests/fixtures/promotion-gt-oracle.json"
    )
    generated = fixture_text().encode("utf-8")
    if arguments.check:
        if output.read_bytes() != generated:
            raise SystemExit(
                "The greater-than fixture differs from the native reference."
            )
        print("The greater-than fixture matches the pinned native reference.")
    else:
        output.write_bytes(generated)


if __name__ == "__main__":
    main()
