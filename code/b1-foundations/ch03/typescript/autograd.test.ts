import { describe, it } from "node:test";
import assert from "node:assert/strict";

// Inline minimal Value for testing (same logic as autograd.ts)
class Value {
  data: number;
  grad: number;
  private _backward: () => void;
  private _prev: Set<Value>;

  constructor(data: number, _children: Value[] = []) {
    this.data = data;
    this.grad = 0.0;
    this._backward = () => {};
    this._prev = new Set(_children);
  }

  add(other: Value | number): Value {
    const o = other instanceof Value ? other : new Value(other);
    const out = new Value(this.data + o.data, [this, o]);
    out._backward = () => { this.grad += out.grad; o.grad += out.grad; };
    return out;
  }

  mul(other: Value | number): Value {
    const o = other instanceof Value ? other : new Value(other);
    const out = new Value(this.data * o.data, [this, o]);
    out._backward = () => { this.grad += o.data * out.grad; o.grad += this.data * out.grad; };
    return out;
  }

  pow(n: number): Value {
    const out = new Value(this.data ** n, [this]);
    out._backward = () => { this.grad += n * this.data ** (n - 1) * out.grad; };
    return out;
  }

  neg(): Value { return this.mul(-1); }
  sub(other: Value | number): Value {
    const o = other instanceof Value ? other : new Value(other);
    return this.add(o.neg());
  }

  tanh(): Value {
    const t = Math.tanh(this.data);
    const out = new Value(t, [this]);
    out._backward = () => { this.grad += (1 - t * t) * out.grad; };
    return out;
  }

  backward(): void {
    const topo: Value[] = [];
    const visited = new Set<Value>();
    const build = (v: Value) => {
      if (!visited.has(v)) { visited.add(v); for (const c of v._prev) build(c); topo.push(v); }
    };
    build(this);
    this.grad = 1.0;
    for (let i = topo.length - 1; i >= 0; i--) topo[i]._backward();
  }
}

describe("Value", () => {
  it("add backward", () => {
    const a = new Value(2.0), b = new Value(3.0);
    const c = a.add(b);
    c.backward();
    assert.equal(a.grad, 1.0);
    assert.equal(b.grad, 1.0);
  });

  it("mul backward", () => {
    const a = new Value(2.0), b = new Value(-3.0);
    const c = a.mul(b);
    c.backward();
    assert.equal(a.grad, -3.0);
    assert.equal(b.grad, 2.0);
  });

  it("tanh backward", () => {
    const x = new Value(0.0);
    const y = x.tanh();
    y.backward();
    assert(Math.abs(x.grad - 1.0) < 1e-7);
  });

  it("chain rule", () => {
    const a = new Value(2.0), b = new Value(3.0);
    const c = a.mul(b);
    const d = c.add(a);
    d.backward();
    assert(Math.abs(a.grad - 4.0) < 1e-7);
    assert(Math.abs(b.grad - 2.0) < 1e-7);
  });
});
