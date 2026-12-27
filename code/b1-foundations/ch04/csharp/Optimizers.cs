#:property PublishAot=false
// SGD, SGD+momentum, Adam, and AdamW on a shared deterministic objective.
// Book 1, Chapter 4 — C# port. Exact parity with the Python version.
//
//     dotnet run Optimizers.cs
//     dotnet run Optimizers.cs -- test

// region: train
if (args.Length > 0 && args[0] == "test")
{
    double wd = 0.1;
    var pAdam = new Param[] { new(5.0), new(5.0) };
    var pAdamW = new Param[] { new(5.0), new(5.0) };
    var adam = new Adam(pAdam, 0.1, 0.9, 0.999, 1e-8, wd);
    var adamw = new AdamW(pAdamW, 0.1, 0.9, 0.999, 1e-8, wd);
    for (int s = 0; s < 30; s++)
    {
        adam.ZeroGrad(); QuadraticWithNoise(pAdam, s); adam.Step();
        adamw.ZeroGrad(); QuadraticWithNoise(pAdamW, s); adamw.Step();
    }
    System.Diagnostics.Debug.Assert(Math.Abs(pAdam[0].Data - pAdamW[0].Data) > 1e-4);
    Console.WriteLine("All tests passed.");
}
else
{
    (string name, Func<Param[], IOptimizer> make)[] configs = {
        ("SGD", p => new SGD(p, 0.01)),
        ("SGD+momentum", p => new SGDMomentum(p, 0.01, 0.9)),
        ("Adam", p => new Adam(p, 0.1)),
        ("AdamW", p => new AdamW(p, 0.1, 0.9, 0.999, 1e-8, 0.01)),
    };

    foreach (var (name, make) in configs)
    {
        var parameters = new Param[] { new(5.0), new(5.0) };
        var opt = make(parameters);
        double startLoss = 0, endLoss = 0;
        for (int step = 0; step < 100; step++)
        {
            opt.ZeroGrad();
            double loss = QuadraticWithNoise(parameters, step);
            if (step == 0) startLoss = loss;
            endLoss = loss;
            opt.Step();
        }
        Console.WriteLine($"{name,-14} | start={startLoss,8:F4} | end={endLoss,8:F4}");
    }
}
// endregion: train

// region: objective
static double QuadraticWithNoise(Param[] parameters, int seedOffset)
{
    double x = parameters[0].Data, y = parameters[1].Data;
    double noise = Math.Sin(seedOffset * 0.1) * 0.01;
    parameters[0].Grad = 20.0 * x;
    parameters[1].Grad = 2.0 * y;
    return 10.0 * x * x + y * y + noise;
}
// endregion: objective

// region: schedule
static double CosineWithWarmup(int step, int totalSteps, int warmupSteps)
{
    if (step < warmupSteps) return (double)step / warmupSteps;
    double progress = (double)(step - warmupSteps) / Math.Max(1, totalSteps - warmupSteps);
    return 0.5 * (1.0 + Math.Cos(Math.PI * progress));
}
// endregion: schedule

// region: clip
static double ClipGradGlobalNorm(Param[] parameters, double maxNorm)
{
    double totalNorm = Math.Sqrt(parameters.Sum(p => p.Grad * p.Grad));
    if (totalNorm > maxNorm)
    {
        double scale = maxNorm / totalNorm;
        foreach (var p in parameters) p.Grad *= scale;
    }
    return totalNorm;
}
// endregion: clip

// region: optimizers
class Param
{
    public double Data;
    public double Grad;
    public Param(double data) { Data = data; Grad = 0.0; }
}

interface IOptimizer { void Step(); void ZeroGrad(); }

class SGD : IOptimizer
{
    private readonly Param[] _params;
    private readonly double _lr;
    public SGD(Param[] p, double lr = 0.01) { _params = p; _lr = lr; }
    public void Step() { foreach (var p in _params) p.Data -= _lr * p.Grad; }
    public void ZeroGrad() { foreach (var p in _params) p.Grad = 0; }
}

class SGDMomentum : IOptimizer
{
    private readonly Param[] _params;
    private readonly double _lr, _momentum;
    private readonly double[] _v;
    public SGDMomentum(Param[] p, double lr = 0.01, double momentum = 0.9) {
        _params = p; _lr = lr; _momentum = momentum; _v = new double[p.Length];
    }
    public void Step() {
        for (int i = 0; i < _params.Length; i++) {
            _v[i] = _momentum * _v[i] + _params[i].Grad;
            _params[i].Data -= _lr * _v[i];
        }
    }
    public void ZeroGrad() { foreach (var p in _params) p.Grad = 0; }
}

class Adam : IOptimizer
{
    private readonly Param[] _params;
    private readonly double _lr, _beta1, _beta2, _eps, _wd;
    private readonly double[] _m, _v;
    private int _t;
    public Adam(Param[] p, double lr = 0.001, double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8, double wd = 0.0) {
        _params = p; _lr = lr; _beta1 = beta1; _beta2 = beta2; _eps = eps; _wd = wd;
        _m = new double[p.Length]; _v = new double[p.Length];
    }
    public void Step() {
        _t++;
        for (int i = 0; i < _params.Length; i++) {
            double g = _params[i].Grad;
            if (_wd != 0) g += _wd * _params[i].Data;
            _m[i] = _beta1 * _m[i] + (1 - _beta1) * g;
            _v[i] = _beta2 * _v[i] + (1 - _beta2) * g * g;
            double mH = _m[i] / (1 - Math.Pow(_beta1, _t));
            double vH = _v[i] / (1 - Math.Pow(_beta2, _t));
            _params[i].Data -= _lr * mH / (Math.Sqrt(vH) + _eps);
        }
    }
    public void ZeroGrad() { foreach (var p in _params) p.Grad = 0; }
}

class AdamW : IOptimizer
{
    private readonly Param[] _params;
    private readonly double _lr, _beta1, _beta2, _eps, _wd;
    private readonly double[] _m, _v;
    private int _t;
    public AdamW(Param[] p, double lr = 0.001, double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8, double wd = 0.01) {
        _params = p; _lr = lr; _beta1 = beta1; _beta2 = beta2; _eps = eps; _wd = wd;
        _m = new double[p.Length]; _v = new double[p.Length];
    }
    public void Step() {
        _t++;
        for (int i = 0; i < _params.Length; i++) {
            double g = _params[i].Grad;
            _m[i] = _beta1 * _m[i] + (1 - _beta1) * g;
            _v[i] = _beta2 * _v[i] + (1 - _beta2) * g * g;
            double mH = _m[i] / (1 - Math.Pow(_beta1, _t));
            double vH = _v[i] / (1 - Math.Pow(_beta2, _t));
            // Decay and the adaptive step both apply to the same theta_t: the
            // decay term must not see the theta already moved by the adaptive
            // step, or it decays the new point instead of the old one.
            _params[i].Data = (1 - _lr * _wd) * _params[i].Data - _lr * mH / (Math.Sqrt(vH) + _eps);
        }
    }
    public void ZeroGrad() { foreach (var p in _params) p.Grad = 0; }
}
// endregion: optimizers
