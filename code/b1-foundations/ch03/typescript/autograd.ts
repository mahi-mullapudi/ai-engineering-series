/**
 * A dependency-free scalar reverse-mode autograd engine and two-layer MLP.
 * Book 1, Chapter 3 — TypeScript port. Exact parity with the Python version.
 *
 *     node autograd.ts
 *     node --test autograd.test.ts
 */

// region: value
class Value {
  data: number;
  grad: number;
  private _backward: () => void;
  private _prev: Set<Value>;
  label: string;

  constructor(data: number, _children: Value[] = [], label: string = "") {
    this.data = data;
    this.grad = 0.0;
    this._backward = () => {};
    this._prev = new Set(_children);
    this.label = label;
  }

  add(other: Value | number): Value {
    const o = other instanceof Value ? other : new Value(other);
    const out = new Value(this.data + o.data, [this, o]);
    out._backward = () => {
      this.grad += out.grad;
      o.grad += out.grad;
    };
    return out;
  }

  mul(other: Value | number): Value {
    const o = other instanceof Value ? other : new Value(other);
    const out = new Value(this.data * o.data, [this, o]);
    out._backward = () => {
      this.grad += o.data * out.grad;
      o.grad += this.data * out.grad;
    };
    return out;
  }

  pow(n: number): Value {
    const out = new Value(this.data ** n, [this]);
    out._backward = () => {
      this.grad += n * this.data ** (n - 1) * out.grad;
    };
    return out;
  }

  neg(): Value {
    return this.mul(-1);
  }

  sub(other: Value | number): Value {
    const o = other instanceof Value ? other : new Value(other);
    return this.add(o.neg());
  }

  tanh(): Value {
    const t = Math.tanh(this.data);
    const out = new Value(t, [this]);
    out._backward = () => {
      this.grad += (1 - t * t) * out.grad;
    };
    return out;
  }

  relu(): Value {
    const out = new Value(Math.max(0, this.data), [this]);
    out._backward = () => {
      this.grad += (this.data > 0 ? 1.0 : 0.0) * out.grad;
    };
    return out;
  }

  backward(): void {
    const topo: Value[] = [];
    const visited = new Set<Value>();

    const build = (v: Value) => {
      if (!visited.has(v)) {
        visited.add(v);
        for (const child of v._prev) {
          build(child);
        }
        topo.push(v);
      }
    };

    build(this);
    this.grad = 1.0;
    for (let i = topo.length - 1; i >= 0; i--) {
      topo[i]._backward();
    }
  }
}
// endregion: value

// region: neuron
function seededRandom(seed: number): () => number {
  let s = seed;
  return () => {
    s = (s * 1664525 + 1013904223) & 0xffffffff;
    return (s >>> 0) / 0xffffffff * 2 - 1;
  };
}

class Neuron {
  w: Value[];
  b: Value;

  constructor(nIn: number, rng: () => number) {
    this.w = Array.from({ length: nIn }, () => new Value(rng()));
    this.b = new Value(0.0);
  }

  call(x: Value[]): Value {
    let act = this.b as Value;
    for (let i = 0; i < this.w.length; i++) {
      act = act.add(this.w[i].mul(x[i]));
    }
    return act.tanh();
  }

  parameters(): Value[] {
    return [...this.w, this.b];
  }
}
// endregion: neuron

// region: mlp
class Layer {
  neurons: Neuron[];

  constructor(nIn: number, nOut: number, rng: () => number) {
    this.neurons = Array.from({ length: nOut }, () => new Neuron(nIn, rng));
  }

  call(x: Value[]): Value[] {
    return this.neurons.map((n) => n.call(x));
  }

  parameters(): Value[] {
    return this.neurons.flatMap((n) => n.parameters());
  }
}

class MLP {
  layers: Layer[];

  constructor(nIn: number, layerSizes: number[], seed: number = 42) {
    const rng = seededRandom(seed);
    const sizes = [nIn, ...layerSizes];
    this.layers = [];
    for (let i = 0; i < layerSizes.length; i++) {
      this.layers.push(new Layer(sizes[i], sizes[i + 1], rng));
    }
  }

  call(x: number[]): Value[] {
    let xv: Value[] = x.map((xi) => new Value(xi));
    for (const layer of this.layers) {
      xv = layer.call(xv);
    }
    return xv;
  }

  parameters(): Value[] {
    return this.layers.flatMap((l) => l.parameters());
  }
}
// endregion: mlp

// region: train
function main(): void {
  const xs = [[2.0, 3.0], [-1.0, -2.0], [3.0, -1.0], [-2.0, 1.5]];
  const ys = [1.0, 1.0, -1.0, -1.0];

  const model = new MLP(2, [4, 1], 42);
  const lr = 0.1;

  let loss: Value = new Value(0);
  for (let step = 0; step < 200; step++) {
    const preds = xs.map((x) => model.call(x)[0]);
    loss = preds.reduce(
      (acc, p, i) => acc.add(p.sub(ys[i]).pow(2)),
      new Value(0)
    );

    for (const p of model.parameters()) p.grad = 0.0;
    loss.backward();

    for (const p of model.parameters()) p.data -= lr * p.grad;

    if (step % 40 === 0) {
      console.log(`step ${String(step).padStart(3)} | loss = ${loss.data.toFixed(6)}`);
    }
  }
  console.log(`step 199 | loss = ${loss.data.toFixed(6)}`);
}
// endregion: train

main();
