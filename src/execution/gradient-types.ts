import { TENSOR_DTYPES, type TensorDType } from "../shared/tensor-dtype.js";

export type CompactGradientDType = "float16" | "bfloat16";
export type GradientDType = CompactGradientDType | "float32";
export type GradientCastKind = `gradient-cast-${TensorDType}-${GradientDType}`;

export function isCompactGradientDType(dtype: TensorDType): dtype is CompactGradientDType {
  return dtype === "float16" || dtype === "bfloat16";
}

export function isGradientDType(dtype: TensorDType): dtype is GradientDType {
  return dtype === "float32" || isCompactGradientDType(dtype);
}

const CASTS = new Map<GradientCastKind, Readonly<{ source: TensorDType; target: GradientDType }>>();
for (const source of Object.keys(TENSOR_DTYPES) as TensorDType[]) {
  for (const target of ["float16", "bfloat16", "float32"] as const) {
    if (source !== target && (target !== "float32" || isCompactGradientDType(source))) {
      CASTS.set(`gradient-cast-${source}-${target}`, Object.freeze({ source, target }));
    }
  }
}

export const GRADIENT_CASTS: readonly GradientCastKind[] = Object.freeze([...CASTS.keys()]);

export function gradientCast(kind: string) {
  return CASTS.get(kind as GradientCastKind);
}

export function gradientCastKind(source: TensorDType, target: GradientDType): GradientCastKind {
  return `gradient-cast-${source}-${target}`;
}
