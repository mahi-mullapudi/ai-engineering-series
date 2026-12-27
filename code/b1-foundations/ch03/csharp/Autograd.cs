#:property PublishAot=false
using System.Diagnostics;
// A dependency-free scalar reverse-mode autograd engine and two-layer MLP.
// Book 1, Chapter 3 — C# port. Exact parity with the Python version.
//
//     dotnet run Autograd.cs
//     dotnet run Autograd.cs -- test

// region: train
if (args.Length > 0 && args[0] == "test")
{
    var a = new Value(2.0);
    var b = new Value(3.0);
    var c = a.Add(b);
    c.Backward();
    Debug.Assert(Math.Abs(a.Grad - 1.0) < 1e-7);
    Debug.Assert(Math.Abs(b.Grad - 1.0) < 1e-7);

    var a2 = new Value(2.0);
    var b2 = new Value(-3.0);
    var c2 = a2.Mul(b2);
    c2.Backward();
    Debug.Assert(Math.Abs(a2.Grad - (-3.0)) < 1e-7);
    Debug.Assert(Math.Abs(b2.Grad - 2.0) < 1e-7);

    Console.WriteLine("All tests passed.");
}
else
{
    double[][] xs = { new[] { 2.0, 3.0 }, new[] { -1.0, -2.0 }, new[] { 3.0, -1.0 }, new[] { -2.0, 1.5 } };
    double[] ys = { 1.0, 1.0, -1.0, -1.0 };

    var model = new MLP(2, new[] { 4, 1 }, seed: 42);
    double lr = 0.1;
    Value loss = new Value(0);

    for (int step = 0; step < 200; step++)
    {
        var preds = xs.Select(x => model.Call(x)[0]).ToArray();
        loss = new Value(0);
        for (int i = 0; i < preds.Length; i++)
            loss = loss.Add(preds[i].Sub(ys[i]).Pow(2));

        foreach (var p in model.Parameters()) p.Grad = 0.0;
        loss.Backward();

        foreach (var p in model.Parameters()) p.Data -= lr * p.Grad;

        if (step % 40 == 0)
            Console.WriteLine($"step {step,3} | loss = {loss.Data:F6}");
    }
    Console.WriteLine($"step 199 | loss = {loss.Data:F6}");
}
// endregion: train

// region: value
class Value
{
    public double Data;
    public double Grad;
    private Action _backward = () => { };
    private readonly HashSet<Value> _prev;

    public Value(double data, Value[]? children = null)
    {
        Data = data;
        Grad = 0.0;
        _prev = children != null ? new HashSet<Value>(children) : new HashSet<Value>();
    }

    public Value Add(Value other)
    {
        var self = this;
        var o = new Value(self.Data + other.Data, new[] { self, other });
        o._backward = () => { self.Grad += o.Grad; other.Grad += o.Grad; };
        return o;
    }

    public Value Add(double other) => Add(new Value(other));

    public Value Mul(Value other)
    {
        var self = this;
        var o = new Value(self.Data * other.Data, new[] { self, other });
        o._backward = () => { self.Grad += other.Data * o.Grad; other.Grad += self.Data * o.Grad; };
        return o;
    }

    public Value Mul(double other) => Mul(new Value(other));

    public Value Pow(double n)
    {
        var self = this;
        var o = new Value(Math.Pow(self.Data, n), new[] { self });
        o._backward = () => { self.Grad += n * Math.Pow(self.Data, n - 1) * o.Grad; };
        return o;
    }

    public Value Neg() => Mul(-1);
    public Value Sub(Value other) => Add(other.Neg());
    public Value Sub(double other) => Add(new Value(-other));

    public Value Tanh()
    {
        var self = this;
        double t = Math.Tanh(self.Data);
        var o = new Value(t, new[] { self });
        o._backward = () => { self.Grad += (1 - t * t) * o.Grad; };
        return o;
    }

    public void Backward()
    {
        var topo = new List<Value>();
        var visited = new HashSet<Value>();

        void Build(Value v)
        {
            if (visited.Add(v))
            {
                foreach (var child in v._prev) Build(child);
                topo.Add(v);
            }
        }

        Build(this);
        Grad = 1.0;
        for (int i = topo.Count - 1; i >= 0; i--) topo[i]._backward();
    }
}
// endregion: value

// region: neuron
class SeededRng
{
    private uint _state;
    public SeededRng(int seed) { _state = (uint)seed; }
    public double Next()
    {
        _state = _state * 1664525 + 1013904223;
        return (_state / (double)uint.MaxValue) * 2 - 1;
    }
}

class Neuron
{
    public Value[] W;
    public Value B;

    public Neuron(int nIn, SeededRng rng)
    {
        W = Enumerable.Range(0, nIn).Select(_ => new Value(rng.Next())).ToArray();
        B = new Value(0.0);
    }

    public Value Call(Value[] x)
    {
        Value act = B;
        for (int i = 0; i < W.Length; i++) act = act.Add(W[i].Mul(x[i]));
        return act.Tanh();
    }

    public IEnumerable<Value> Parameters() => W.Append(B);
}
// endregion: neuron

// region: mlp
class Layer
{
    public Neuron[] Neurons;

    public Layer(int nIn, int nOut, SeededRng rng)
    {
        Neurons = Enumerable.Range(0, nOut).Select(_ => new Neuron(nIn, rng)).ToArray();
    }

    public Value[] Call(Value[] x) => Neurons.Select(n => n.Call(x)).ToArray();
    public IEnumerable<Value> Parameters() => Neurons.SelectMany(n => n.Parameters());
}

class MLP
{
    public Layer[] Layers;

    public MLP(int nIn, int[] layerSizes, int seed = 42)
    {
        var rng = new SeededRng(seed);
        var sizes = new[] { nIn }.Concat(layerSizes).ToArray();
        Layers = new Layer[layerSizes.Length];
        for (int i = 0; i < layerSizes.Length; i++)
            Layers[i] = new Layer(sizes[i], sizes[i + 1], rng);
    }

    public Value[] Call(double[] x)
    {
        Value[] xv = x.Select(xi => new Value(xi)).ToArray();
        foreach (var layer in Layers) xv = layer.Call(xv);
        return xv;
    }

    public IEnumerable<Value> Parameters() => Layers.SelectMany(l => l.Parameters());
}
// endregion: mlp
