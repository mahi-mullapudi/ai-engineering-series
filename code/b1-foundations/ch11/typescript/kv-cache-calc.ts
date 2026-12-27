/**
 * KV-cache size calculator and arithmetic intensity reporter.
 * Book 1, Chapter 11 — TypeScript port.
 *
 *     node kv-cache-calc.ts
 *     node --test kv-cache-calc.test.ts
 */

// region: config
interface ModelConfig {
  name: string;
  dModel: number;
  nHeads: number;
  nKvHeads: number;
  nLayers: number;
  dtypeBytes: number;
  dHead: number;
}

function modelConfig(
  name: string,
  dModel: number,
  nHeads: number,
  nKvHeads: number,
  nLayers: number,
  dtypeBytes: number = 2,
): ModelConfig {
  return { name, dModel, nHeads, nKvHeads, nLayers, dtypeBytes, dHead: Math.floor(dModel / nHeads) };
}
// endregion: config

// region: kv-cache-size
function kvCacheBytes(config: ModelConfig, seqLen: number, batchSize: number = 1): number {
  const perLayer = 2 * config.nKvHeads * seqLen * config.dHead * config.dtypeBytes;
  return perLayer * config.nLayers * batchSize;
}
// endregion: kv-cache-size

// region: compare
function compareAttentionSchemes(
  dModel: number,
  nHeads: number,
  nLayers: number,
  seqLen: number,
  batchSize: number = 1,
  dtypeBytes: number = 2,
): Record<string, number> {
  const gqaGroups = Math.max(Math.floor(nHeads / 8), 1);
  const configs: Record<string, ModelConfig> = {
    MHA: modelConfig("mha", dModel, nHeads, nHeads, nLayers, dtypeBytes),
    GQA: modelConfig("gqa", dModel, nHeads, gqaGroups, nLayers, dtypeBytes),
    MQA: modelConfig("mqa", dModel, nHeads, 1, nLayers, dtypeBytes),
  };
  const results: Record<string, number> = {};
  for (const [name, c] of Object.entries(configs)) {
    results[name] = kvCacheBytes(c, seqLen, batchSize);
  }
  return results;
}
// endregion: compare

// region: arithmetic-intensity
function attentionArithmeticIntensity(
  seqLen: number,
  dHead: number,
  dtypeBytes: number = 2,
): number {
  const flops = 4 * seqLen * seqLen * dHead;
  const bytesMoved = 4 * seqLen * dHead * dtypeBytes + 2 * seqLen * seqLen * dtypeBytes;
  return bytesMoved > 0 ? flops / bytesMoved : 0.0;
}
// endregion: arithmetic-intensity

function formatBytes(n: number): string {
  if (n >= 1 << 30) return `${(n / (1 << 30)).toFixed(2)} GiB`;
  if (n >= 1 << 20) return `${(n / (1 << 20)).toFixed(2)} MiB`;
  return `${(n / (1 << 10)).toFixed(2)} KiB`;
}

// region: main
function main(): void {
  console.log("=== KV-Cache Size Comparison ===");
  console.log();
  console.log("Model: Llama-3-70B-style (d=8192, 64 heads, 80 layers, FP16)");
  console.log("Sequence length: 4096, Batch size: 32");
  console.log();

  const results = compareAttentionSchemes(8192, 64, 80, 4096, 32, 2);
  for (const [scheme, size] of Object.entries(results)) {
    console.log(`  ${scheme.padEnd(4)}: ${formatBytes(size)}`);
  }
  const mha = results["MHA"];
  const gqa = results["GQA"];
  const mqa = results["MQA"];
  console.log();
  console.log(`  GQA saves ${Math.round((1 - gqa / mha) * 100)}% vs MHA`);
  console.log(`  MQA saves ${Math.round((1 - mqa / mha) * 100)}% vs MHA`);

  console.log();
  console.log("=== Arithmetic Intensity of Attention ===");
  console.log();
  console.log(`  ${"Seq len".padEnd(10)} ${"d_head".padEnd(8)} ${"FLOPs/byte".padEnd(12)} Bound`);
  const ridge = 156.0;
  for (const sl of [128, 512, 2048, 8192]) {
    const ai = attentionArithmeticIntensity(sl, 128, 2);
    const bound = ai > ridge ? "compute" : "memory";
    console.log(`  ${String(sl).padEnd(10)} ${String(128).padEnd(8)} ${ai.toFixed(1).padEnd(12)} ${bound}`);
  }
}

main();
// endregion: main
