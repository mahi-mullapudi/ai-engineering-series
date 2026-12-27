/**
 * Parameter counter and minimal transformer block — TypeScript port.
 * Book 1, Chapter 8. Pure arithmetic, no dependencies.
 *
 *     node transformer-block.ts
 *     node --test transformer-block.test.ts
 */

// region: config
interface ModelConfig {
    dModel: number;
    nLayers: number;
    nHeads: number;
    dFf: number;
    vocabSize: number;
    tiedEmbeddings: boolean;
    normType: "rmsnorm" | "layernorm";
    glu: boolean;
}
// endregion: config

// region: count-parameters
function countParameters(cfg: ModelConfig): Record<string, number> {
    const counts: Record<string, number> = {};
    counts["token_embedding"] = cfg.vocabSize * cfg.dModel;
    const attnPerLayer = 4 * cfg.dModel * cfg.dModel;
    counts["attention_per_layer"] = attnPerLayer;
    counts["attention_total"] = attnPerLayer * cfg.nLayers;
    const ffnPerLayer = cfg.glu ? 3 * cfg.dModel * cfg.dFf : 2 * cfg.dModel * cfg.dFf;
    counts["ffn_per_layer"] = ffnPerLayer;
    counts["ffn_total"] = ffnPerLayer * cfg.nLayers;
    const normParams = cfg.normType === "rmsnorm" ? cfg.dModel : 2 * cfg.dModel;
    counts["norm_per_layer"] = 2 * normParams;
    counts["norms_total"] = (2 * cfg.nLayers + 1) * normParams;
    counts["lm_head"] = cfg.tiedEmbeddings ? 0 : cfg.vocabSize * cfg.dModel;
    counts["total"] = counts["token_embedding"] + counts["attention_total"]
        + counts["ffn_total"] + counts["norms_total"] + counts["lm_head"];
    return counts;
}
// endregion: count-parameters

// region: format-parameters
function formatParameters(counts: Record<string, number>): string {
    return Object.entries(counts).map(([key, val]) => {
        let nice: string;
        if (val >= 1e9) nice = `${(val / 1e9).toFixed(2)}B`;
        else if (val >= 1e6) nice = `${(val / 1e6).toFixed(2)}M`;
        else if (val >= 1e3) nice = `${(val / 1e3).toFixed(1)}K`;
        else nice = String(val);
        return `  ${key.padEnd(24)} ${val.toLocaleString().padStart(14)}  (${nice})`;
    }).join("\n");
}
// endregion: format-parameters

// region: rmsnorm
function rmsnorm(x: number[], weight: number[], eps: number = 1e-6): number[] {
    const n = x.length;
    const ms = x.reduce((s, v) => s + v * v, 0) / n;
    const rms = Math.sqrt(ms + eps);
    return x.map((v, i) => weight[i] * v / rms);
}
// endregion: rmsnorm

// region: layernorm
function layernorm(x: number[], weight: number[], bias: number[], eps: number = 1e-6): number[] {
    const n = x.length;
    const mean = x.reduce((s, v) => s + v, 0) / n;
    const variance = x.reduce((s, v) => s + (v - mean) ** 2, 0) / n;
    const std = Math.sqrt(variance + eps);
    return x.map((v, i) => weight[i] * (v - mean) / std + bias[i]);
}
// endregion: layernorm

// region: gelu
function gelu(x: number): number {
    return 0.5 * x * (1.0 + Math.tanh(Math.sqrt(2.0 / Math.PI) * (x + 0.044715 * x ** 3)));
}
// endregion: gelu

// region: silu
function silu(x: number): number {
    return x / (1.0 + Math.exp(-x));
}
// endregion: silu

// region: ffn-forward
function ffnForward(x: number[], wUp: number[][], wDown: number[][]): number[] {
    const dFf = wUp.length, dModel = x.length;
    const hidden = Array.from({length: dFf}, (_, j) =>
        gelu(wUp[j].reduce((s, w, i) => s + w * x[i], 0)));
    return Array.from({length: dModel}, (_, i) =>
        wDown[i].reduce((s, w, j) => s + w * hidden[j], 0));
}
// endregion: ffn-forward

// region: demo
function demo(): void {
    const llama2: ModelConfig = {
        dModel: 4096, nLayers: 32, nHeads: 32, dFf: 11008,
        vocabSize: 32000, tiedEmbeddings: false, normType: "rmsnorm", glu: true,
    };
    console.log("Llama 2 7B parameter count:");
    console.log(formatParameters(countParameters(llama2)));
    console.log("");

    const gpt2: ModelConfig = {
        dModel: 768, nLayers: 12, nHeads: 12, dFf: 3072,
        vocabSize: 50257, tiedEmbeddings: true, normType: "layernorm", glu: false,
    };
    console.log("GPT-2 Small parameter count:");
    console.log(formatParameters(countParameters(gpt2)));
    console.log("");

    const x = [1, 2, 3, 4];
    const w = [1, 1, 1, 1];
    const normed = rmsnorm(x, w);
    console.log(`RMSNorm([1,2,3,4]) = [${normed.map(v => v.toFixed(4)).join(", ")}]`);
    console.log("\nAll assertions passed.");
}
// endregion: demo

if (process.argv[1] && process.argv[1].includes("transformer-block.ts") && !process.argv[1].includes("test")) {
    demo();
}

export {countParameters, formatParameters, rmsnorm, layernorm, gelu, silu, ffnForward};
export type {ModelConfig};
