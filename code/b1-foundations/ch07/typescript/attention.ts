/**
 * Scaled dot-product attention from scratch — TypeScript port.
 * Book 1, Chapter 7, Project P3: Attention Visualizer.
 * Pure arithmetic, no dependencies.
 *
 *     node attention.ts
 *     node --test attention.test.ts
 */

// region: softmax
function softmax(xs: number[]): number[] {
    const mx = Math.max(...xs);
    const exps = xs.map(x => Math.exp(x - mx));
    const total = exps.reduce((a, b) => a + b, 0);
    return exps.map(e => e / total);
}
// endregion: softmax

// region: dot
function dot(a: number[], b: number[]): number {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
}
// endregion: dot

// region: matmul
function matmul(a: number[][], b: number[][]): number[][] {
    const nCols = b[0].length;
    const bt: number[][] = Array.from({length: nCols}, (_, j) => b.map(row => row[j]));
    return a.map(row => bt.map(col => dot(row, col)));
}
// endregion: matmul

// region: transpose
function transpose(m: number[][]): number[][] {
    if (m.length === 0) return [];
    return m[0].map((_, j) => m.map(row => row[j]));
}
// endregion: transpose

// region: scaled-dot-product-attention
function scaledDotProductAttention(
    Q: number[][], K: number[][], V: number[][], causal: boolean = false
): {output: number[][], weights: number[][]} {
    const dK = Q[0].length;
    const scale = Math.sqrt(dK);
    const KT = transpose(K);
    let scores = matmul(Q, KT).map(row => row.map(s => s / scale));

    if (causal) {
        for (let i = 0; i < scores.length; i++) {
            for (let j = i + 1; j < scores[i].length; j++) {
                scores[i][j] = -Infinity;
            }
        }
    }

    const weights = scores.map(row => softmax(row));
    const output = matmul(weights, V);
    return {output, weights};
}
// endregion: scaled-dot-product-attention

// region: split-heads
function splitHeads(X: number[][], nHeads: number): number[][][] {
    const dModel = X[0].length;
    const dK = dModel / nHeads;
    const heads: number[][][] = [];
    for (let h = 0; h < nHeads; h++) {
        const start = h * dK;
        heads.push(X.map(row => row.slice(start, start + dK)));
    }
    return heads;
}
// endregion: split-heads

// region: merge-heads
function mergeHeads(heads: number[][][]): number[][] {
    const seqLen = heads[0].length;
    return Array.from({length: seqLen}, (_, t) =>
        heads.flatMap(h => h[t])
    );
}
// endregion: merge-heads

// region: multi-head-attention
function multiHeadAttention(
    Q: number[][], K: number[][], V: number[][], nHeads: number, causal: boolean = false
): {output: number[][], allWeights: number[][][]} {
    const qHeads = splitHeads(Q, nHeads);
    const kHeads = splitHeads(K, nHeads);
    const vHeads = splitHeads(V, nHeads);
    const outputs: number[][][] = [];
    const allWeights: number[][][] = [];
    for (let h = 0; h < nHeads; h++) {
        const {output, weights} = scaledDotProductAttention(qHeads[h], kHeads[h], vHeads[h], causal);
        outputs.push(output);
        allWeights.push(weights);
    }
    return {output: mergeHeads(outputs), allWeights};
}
// endregion: multi-head-attention

// region: render-attention
function renderAttention(
    weights: number[][],
    rowLabels?: string[],
    colLabels?: string[]
): string {
    const seqQ = weights.length;
    const seqK = weights[0]?.length ?? 0;
    if (!rowLabels) rowLabels = Array.from({length: seqQ}, (_, i) => String(i));
    if (!colLabels) colLabels = Array.from({length: seqK}, (_, i) => String(i));

    const maxRowW = Math.max(...rowLabels.map(r => r.length));
    const colW = Math.max(...colLabels.map(c => c.length), 1);

    function pickChar(v: number): string {
        if (v < 0.05) return " ";
        if (v < 0.20) return ".";
        if (v < 0.50) return "o";
        if (v < 0.80) return "O";
        return "#";
    }

    function center(s: string, w: number): string {
        const pad = w - s.length;
        const left = Math.floor(pad / 2);
        return " ".repeat(left) + s + " ".repeat(pad - left);
    }

    const lines: string[] = [];
    const header = " ".repeat(maxRowW + 1) + colLabels.map(c => center(c, colW + 1)).join("");
    lines.push(header);

    for (let i = 0; i < seqQ; i++) {
        const label = rowLabels[i].padStart(maxRowW);
        const cells = weights[i].map(w => center(pickChar(w), colW + 1)).join("");
        lines.push(`${label} ${cells}`);
    }
    return lines.join("\n");
}
// endregion: render-attention

// region: demo
function demo(): void {
    const seqLen = 5, dModel = 4, nHeads = 2;
    const X: number[][] = Array.from({length: seqLen}, (_, i) =>
        Array.from({length: dModel}, (_, j) => (i + 1) * (j + 1) / (dModel * seqLen))
    );
    const tokens = ["The", "cat", "sat", "on", "mat"];

    const {allWeights} = multiHeadAttention(X, X, X, nHeads, true);

    for (let h = 0; h < allWeights.length; h++) {
        console.log(`Head ${h}:`);
        console.log(renderAttention(allWeights[h], tokens, tokens));
        console.log("");
    }

    for (const w of allWeights) {
        for (const row of w) {
            const s = row.reduce((a, b) => a + b, 0);
            if (Math.abs(s - 1.0) > 1e-9) throw new Error(`row sum ${s}`);
        }
    }
    for (const w of allWeights) {
        for (let i = 0; i < w.length; i++) {
            for (let j = i + 1; j < w[i].length; j++) {
                if (w[i][j] !== 0) throw new Error(`causal mask broken at (${i},${j})`);
            }
        }
    }
    console.log("All assertions passed.");
}
// endregion: demo

demo();

export {softmax, dot, matmul, transpose, scaledDotProductAttention, splitHeads, mergeHeads, multiHeadAttention, renderAttention};
