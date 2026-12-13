/**
 * Narrow to a non-null, non-array object without inspecting its fields or
 * requiring a plain prototype. Message and diagnostic schemas remain the
 * caller's responsibility; native Errors and null-prototype objects qualify.
 */
export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Capture original dispatch at definition time. Never read a replacement getter. */
export function capturePrototypeDispatch(prototype: object, names: readonly string[] = Object.getOwnPropertyNames(prototype)) {
  const parent = Object.getPrototypeOf(prototype);
  const expected = names.map(name => [name, Object.getOwnPropertyDescriptor(prototype, name)] as const);
  return (instance?: object): boolean => {
    if (Object.getPrototypeOf(prototype) !== parent
      || (instance !== undefined && Object.getPrototypeOf(instance) !== prototype)) return false;
    for (const [name, original] of expected) {
      const current = Object.getOwnPropertyDescriptor(prototype, name);
      if (original === undefined || current === undefined || current.value !== original.value
        || current.get !== original.get || current.set !== original.set
        || (instance !== undefined && Object.hasOwn(instance, name))) return false;
    }
    return true;
  };
}

/** An instanceof check can call a class-specific getter even with intact instance methods. */
export function hasCanonicalInstanceCheck(type: object, parent: object = Function.prototype): boolean {
  return Object.getPrototypeOf(type) === parent && !Object.hasOwn(type, Symbol.hasInstance);
}
