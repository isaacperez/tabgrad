"""Generate coordinate cases with the pinned native PyTorch CPU oracle."""

import importlib
import json
from collections.abc import Sequence
from typing import Protocol, cast


class _Tensor(Protocol):
    def reshape(self, shape: list[int]) -> "_Tensor": ...
    def tolist(self) -> list[int]: ...


class _Version(Protocol):
    git_version: str


class _Torch(Protocol):
    __version__: str
    version: _Version

    def set_num_threads(self, count: int) -> None: ...
    def tensor(
        self, values: Sequence[float | int | bool], *, dtype: object
    ) -> _Tensor: ...
    def where(self, *, condition: _Tensor) -> tuple[_Tensor, ...]: ...
    def nonzero(self, condition: _Tensor, *, as_tuple: bool) -> tuple[_Tensor, ...]: ...


VERSION = "2.14.0"
REVISION = "08187d9e0fba026dc8217405802ab5381dc88d90"


def build() -> dict[str, object]:
    torch = cast(_Torch, importlib.import_module("torch"))
    if torch.__version__ != VERSION or torch.version.git_version != REVISION:
        raise RuntimeError("The coordinate fixture requires pinned PyTorch.")
    torch.set_num_threads(1)
    cases: list[dict[str, object]] = []

    def record(
        dtype: str, shape: list[int], data: Sequence[bool | int | float | str]
    ) -> None:
        values = [
            int(value)
            if dtype == "int64"
            else float(value)
            if isinstance(value, str)
            else value
            for value in data
        ]
        native_dtype: object = getattr(torch, dtype)
        condition = torch.tensor(values, dtype=native_dtype).reshape(shape)
        expected = [axis.tolist() for axis in torch.where(condition=condition)]
        if expected != [
            axis.tolist() for axis in torch.nonzero(condition, as_tuple=True)
        ]:
            raise AssertionError("Native coordinate overloads disagree.")
        cases.append(dict(dtype=dtype, shape=shape, data=data, axes=expected))

    for dtype, data in (
        ("bool", [False, True, True, False, False, True, True, False]),
        ("float16", ["-0", 2**-24, -(2**-24), 0, "0", "nan", "inf", "-inf"]),
        ("bfloat16", ["-0", 2**-133, -(2**-133), 0, "0", "nan", "inf", "-inf"]),
        ("float32", ["-0", 2**-149, -(2**-149), 0, "0", "nan", "inf", "-inf"]),
        ("int32", [0, -(2**31), -1, 0, 0, 2**31 - 1, 32, 0]),
        (
            "int64",
            ["0", str(-(2**63)), "-1", "0", "0", str(2**63 - 1), str(2**48), "0"],
        ),
    ):
        record(dtype, [2, 1, 1, 1, 2, 1, 1, 2], data)
    record("float32", [], ["-0"])
    record("int64", [], ["-1"])
    record("bool", [0, 2**32 + 2], [])
    record("bool", [2, 3], [False] * 6)
    record("bool", [2, 3], [True] * 6)
    return dict(pytorch=VERSION, revision=REVISION, device="cpu", cases=cases)


if __name__ == "__main__":
    print(json.dumps(build(), separators=(",", ":"), allow_nan=False))
