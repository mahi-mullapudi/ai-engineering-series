# Book 1: Foundations

Code, tests and exercise solutions for *Foundations: How Language Models
Actually Work*. Run everything from the `code/` folder, or run a single file
from the repository root exactly as the book prints it.

```bash
cd code
python -m pip install -r requirements/core.txt -r requirements/torch.txt
python check-env.py --chapter b1-ch12
python run-examples.py --book b1-foundations
```

Python 3.12 runs everything. The TypeScript and C# ports also need Node.js 24
and the .NET 10 SDK. Only chapters 5 and 12 need PyTorch.

| Chapter | Topic | Languages | Answers |
|---|---|---|---|
| [1](ch01) | Why language models work | Python, TypeScript, C# | [solutions](ch01/solutions) |
| [2](ch02) | The math you actually need | Python, TypeScript, C# | [solutions](ch02/solutions) |
| [3](ch03) | Neural networks from scratch | Python, TypeScript, C# | [solutions](ch03/solutions) |
| [4](ch04) | Training that converges | Python, TypeScript, C# | [solutions](ch04/solutions) |
| [5](ch05) | PyTorch for practitioners | Python, TypeScript, C# | [solutions](ch05/solutions) |
| [6](ch06) | Representing language | Python, TypeScript, C# | [solutions](ch06/solutions) |
| [7](ch07) | Attention | Python, TypeScript, C# | [solutions](ch07/solutions) |
| [8](ch08) | The transformer block | Python, TypeScript, C# | [solutions](ch08/solutions) |
| [9](ch09) | Training a language model | Python, TypeScript, C# | [solutions](ch09/solutions) |
| [10](ch10) | Generating text | Python, TypeScript, C# | [solutions](ch10/solutions) |
| [11](ch11) | Modern architecture variants | Python, TypeScript, C# | [solutions](ch11/solutions) |
| [12](ch12) | Capstone: build TinyGPT | Python | [solutions](ch12/solutions) |
| [13](ch13) | Where you go next | Python, TypeScript, C# | [solutions](ch13/solutions) |

`ch12/python/sample_stages.py` reproduces the sampled text printed in chapters
10 and 12.
