export const gpuSgdResourceProfiles = new Map([
  ["sgd-payload", ["payload", [0, 1, 65, 4096]]],
  ["sgd-parameters", ["parameters", [1, 4, 16]]],
  ["sgd-groups", ["groups", [1, 4, 16]]],
  ["sgd-duplicates", ["duplicates", [1, 4, 16]]],
  ["sgd-aliases", ["aliases", [0, 1, 4]]],
  ["sgd-depth", ["depth", [1, 8, 32]]],
  ["sgd-pending", ["pending", [1, 4, 16]]],
  ["sgd-repetitions", ["repetitions", [1, 8, 32]]],
]);

export function gpuSgdResourceCases(profile) {
  const [dimension, values] = gpuSgdResourceProfiles.get(profile);
  return values.map(value => ({ dimension, value }));
}
