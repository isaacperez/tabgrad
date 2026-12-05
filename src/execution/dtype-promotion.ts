import { TENSOR_DTYPES, type TensorDType } from "../shared/tensor-dtype.js";

type PromotionDType = TensorDType | "uint8" | "int8" | "int16";
type OperandCategory = "dimensional" | "rank-zero" | "wrapped";
interface PromotionOperand<DType extends PromotionDType> {
  readonly dtype: DType;
  readonly category: OperandCategory;
}

const precedence = { dimensional: 2, "rank-zero": 1, wrapped: 0 };
const integerWidths = { uint8: 8, int8: 8, int16: 16, int32: 32, int64: 64 };

function isFloating(dtype: PromotionDType): boolean {
  return dtype === "float16" || dtype === "bfloat16" || dtype === "float32";
}

function join(left: PromotionDType, right: PromotionDType): PromotionDType {
  if (left === right || right === "bool") return left;
  if (left === "bool") return right;
  if (isFloating(left)) return !isFloating(right) ? left : "float32";
  if (isFloating(right)) return right;
  if (left === "uint8" && right === "int8" || left === "int8" && right === "uint8") return "int16";
  return integerWidths[left as keyof typeof integerWidths] > integerWidths[right as keyof typeof integerWidths] ? left : right;
}

/** Within a category join widths. A lower category can raise the numerical kind. */
export function promotePair(left: PromotionOperand<TensorDType>, right: PromotionOperand<TensorDType>): TensorDType;
export function promotePair(left: PromotionOperand<PromotionDType>, right: PromotionOperand<PromotionDType>): PromotionDType;
export function promotePair(left: PromotionOperand<PromotionDType>, right: PromotionOperand<PromotionDType>): PromotionDType {
  if (left.category === right.category) return join(left.dtype, right.dtype);
  const [higher, lower] = precedence[left.category] > precedence[right.category] ? [left.dtype, right.dtype] : [right.dtype, left.dtype];
  return higher === "bool" || !isFloating(higher) && isFloating(lower) ? join(higher, lower) : higher;
}

export function tensorPromotionOperand(tensor: { readonly dtype: TensorDType; readonly shape: readonly number[] }): PromotionOperand<TensorDType> {
  return { dtype: tensor.dtype, category: tensor.shape.length === 0 ? "rank-zero" : "dimensional" };
}

export function* tensorPromotionSignatures() {
  const dtypes = Object.keys(TENSOR_DTYPES) as TensorDType[];
  const categories = ["rank-zero", "dimensional"] as const;
  for (const left of dtypes) for (const right of dtypes) {
    for (const l of categories) for (const r of categories) {
      yield { left, right, common: promotePair({ dtype: left, category: l }, { dtype: right, category: r }) };
    }
  }
}
