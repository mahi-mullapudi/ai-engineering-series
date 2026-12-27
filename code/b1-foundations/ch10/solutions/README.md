# Book 1, Chapter 10 — Worked Solutions

Attempt the exercise before you read the answer.

---

## Exercise 1

**Why is the most likely sequence not the sequence of most likely tokens? Give a
2-token example where greedy fails.**

Greedy commits to the best first token without looking at what follows it. A
sequence's probability is a product, so a slightly less likely first token can
open the way to a much more likely second one.

Take a vocabulary of two tokens, A and B:

| Distribution | A | B |
|---|---|---|
| Token 1 | 0.55 | 0.45 |
| Token 2 after A | 0.55 | 0.45 |
| Token 2 after B | 0.90 | 0.10 |

Greedy takes A, then A: 0.55 × 0.55 = 0.3025. The sequence B, A has
0.45 × 0.90 = 0.405, and greedy never sees it.

## Exercise 2

**Derive what happens to softmax as temperature approaches 0 and as it
approaches infinity. Show the ratio P(a)/P(b) in each limit.**

With `p_i = exp(z_i / τ) / Σ_j exp(z_j / τ)`, the denominator cancels in any
ratio:

    P(a) / P(b) = exp((z_a - z_b) / τ)

- **τ → 0+:** if `z_a > z_b` the exponent goes to +∞ and the ratio goes to ∞.
  If `z_a < z_b` the ratio goes to 0. Every token below the maximum loses all
  its mass relative to the top one, so softmax becomes one-hot on the argmax.
  Tokens tied for the maximum keep a ratio of 1 and split the mass equally.
- **τ → ∞:** the exponent goes to 0, so the ratio goes to 1 for every pair and
  the distribution becomes uniform, 1/V each.

## Exercise 3

**Given logits [3.0, 1.0, 0.5, -1.0, -3.0], compute the probability of each token
at temperatures 0.5, 1.0, and 2.0. Verify your answer against the companion
code.**

Divide the logits by τ, then apply softmax:

| τ | Scaled logits | Probabilities |
|---|---|---|
| 0.5 | [6, 2, 1, -2, -6] | 0.9752, 0.0179, 0.0066, 0.0003, 0.0000 |
| 1.0 | [3, 1, 0.5, -1, -3] | 0.8076, 0.1093, 0.0663, 0.0148, 0.0020 |
| 2.0 | [1.5, 0.5, 0.25, -0.5, -1.5] | 0.5436, 0.2000, 0.1558, 0.0736, 0.0271 |

To check against the companion code, run this from
`code/b1-foundations/ch10/python`:

```python
from sampling import apply_temperature, softmax

for t in (0.5, 1.0, 2.0):
    probs = softmax(apply_temperature([3.0, 1.0, 0.5, -1.0, -3.0], t))
    print(t, [f"{p:.4f}" for p in probs])
```

The top token holds 98% of the mass at τ = 0.5 and 54% at τ = 2.0.

## Exercise 4

**For the distribution [0.5, 0.2, 0.12, 0.1, 0.06, 0.02], compute which tokens
survive under top-k with k=3, under top-p with p=0.9 and under min-p with
min_p=0.1. Show that the three methods keep different sets.**

Number the tokens 0 to 5.

- **Top-k, k = 3:** keeps the three largest, {0, 1, 2}.
- **Top-p, p = 0.9:** the running sums are 0.50, 0.70, 0.82 and 0.92. The sum
  first reaches 0.9 at token 3, so it keeps {0, 1, 2, 3}.
- **Min-p, 0.1:** the threshold is 0.1 × 0.5 = 0.05. Tokens 0 to 4 clear it
  (0.06 ≥ 0.05) and token 5 (0.02) does not, so it keeps {0, 1, 2, 3, 4}.

The three rules keep three, four and five tokens.

## Exercise 5

**Implement min-p sampling. Show a case where it keeps different tokens than
top-p at p=0.9.**

Min-p is a filter in front of the ordinary draw. The companion code's
`apply_min_p` is this, plus a shortcut for `min_p <= 0`:

```python
from sampling import softmax

def min_p_filter(logits, min_p):
    probs = softmax(logits)
    threshold = min_p * max(probs)
    return [z if p >= threshold else float("-inf")
            for z, p in zip(logits, probs)]
```

Take logits [5.0, 2.0, 1.9, 1.8, -5.0]. Their probabilities are
[0.8806, 0.0438, 0.0397, 0.0359, 0.0000]. Top-p at 0.9 needs a second token
(0.8806 + 0.0438 = 0.9244), so it keeps {0, 1}. Min-p at 0.1 sets the threshold
at 0.0881, so only token 0 survives.

## Exercise 6

**Show that applying temperature before top-p gives different results than
applying top-p before temperature. Construct a logit vector where the surviving
top-p set changes after temperature scaling.**

Temperature preserves ranking. Top-k selects by rank, so it keeps the same set
in either order and ends with the same distribution. Top-p selects by cumulative
probability, which temperature changes.

Take logits [2.0, 1.0, 0.5, -1.0, -2.0], τ = 2.0 and p = 0.7.

- **Top-p first**, on the τ = 1 distribution
  [0.6027, 0.2217, 0.1345, 0.0300, 0.0110]: the running sum passes 0.7 at
  token 1, so it keeps {0, 1}. Temperature then rescales the two survivors to
  [0.6225, 0.3775].
- **Temperature first:** softmax([1.0, 0.5, 0.25, -0.5, -1.0]) =
  [0.4103, 0.2488, 0.1938, 0.0915, 0.0555]. The running sums are 0.4103, 0.6591
  and 0.8529, so it keeps {0, 1, 2}, renormalised to [0.4810, 0.2918, 0.2272].

The set and the probabilities both change, so the two orders are different
samplers.

## Exercise 7

**Why is "temperature 0" not actually reproducible across batch sizes? What
determines the output when logits are tied?**

Temperature 0 means argmax, and argmax over one fixed logit vector is
deterministic. The logits are what move. Floating-point addition is not
associative, and most GPU kernels are not batch-invariant: a different batch
size, padded length or prefill chunking splits the sums differently and changes
the last bits of some logits. If the top two are closer than that difference,
the winner changes.

An exact tie is settled by the argmax implementation's rule, not by chance. This
chapter's `greedy` and `torch.argmax` both return the first maximal index. Only
near-ties are fragile. The fix is batch-invariant kernels, or serving requests
one at a time on fixed hardware and software. A seed does not help, because
greedy decoding draws no random number.

## Exercise 8

**Implement repetition penalty and explain, with an example, why it penalises
"the" and "is" alongside the repetition you actually want to suppress.**

Apply it to the logits before temperature and the filters:

```python
def apply_repetition_penalty(logits, context_ids, rho=1.2):
    out = list(logits)
    for i in set(context_ids):
        out[i] = out[i] / rho if out[i] > 0 else out[i] * rho
    return out
```

Suppose the context is "the cat is very very very tired and", with a toy
vocabulary and these logits for the next token:

| Token | Logit | In context? | After ρ = 1.2 |
|---|---|---|---|
| the | 2.0 | yes | 1.67 |
| very | 2.4 | yes | 2.00 |
| is | 1.6 | yes | 1.33 |
| sleepy | 1.7 | no | 1.70 |

Before the penalty "the" beats "sleepy", and after it "sleepy" beats "the". The
penalty cut the logits of "the" and "is", which grammar needs, by the same 17%
as "very", and "very" still ranks first. It reads token IDs, not intent: any
token already in the context is penalised, and function words are in almost
every context.

## Exercise 9

**Your chatbot produces bland text despite being trained on diverse data.
Diagnose the problem and recommend specific parameter changes with reasons.**

With diverse training data, suspect the decoder first: bland output usually
means it keeps taking the safest continuation. Check for greedy or near-zero
temperature, beam search, or a very small top-p or top-k.

- Turn beam search off and sample.
- Set τ to 0.7 to 0.8, so plausible alternatives get drawn.
- Add top-p 0.9, which cuts the long low tail that a higher temperature would
  otherwise promote.
- If loops remain, add a presence penalty of 0.3 to 0.6.
- Do not jump to τ = 1.5 or more, where the tail floods in and the output stops
  making sense.

Confirm the change on a fixed prompt set with many samples each. If the text
stays bland at sensible settings, look upstream at the system prompt and at
post-training.

## Exercise 10

**Compare top-p = 0.9 and min-p = 0.1 on 3 distributions of your choice (peaked,
flat, bimodal). Which method gives better results for each, and why?**

| Distribution | Top-p 0.9 keeps | Min-p 0.1 keeps |
|---|---|---|
| Peaked: [0.92, 0.04, 0.02, 0.01, 0.01] | token 0 | token 0 |
| Flat: 25 tokens at 0.04 each | 23 tokens | all 25 |
| Bimodal: [0.46, 0.42, 0.035, 0.03, 0.025, 0.02, 0.01] | tokens 0, 1, 2 | tokens 0, 1 |

- **Peaked:** no difference. One token carries the mass, so both rules stop
  there.
- **Flat:** min-p is better. The model has no preference among these tokens, and
  top-p drops two of them for no reason but sort order.
- **Bimodal:** min-p is cleaner. It keeps the two real candidates, while top-p
  has to reach 0.9 and pulls in one token from the tail.

"Better" depends on the task. For creative writing you may want some tail, from
top-p or from a lower min-p.

## Exercise 11

**Interview drill: "Why does temperature change output diversity?" Answer in 60
seconds.**

"Temperature divides the logits before softmax. Softmax exponentiates, so the
ratio between two tokens is exp((z_a - z_b) / τ). A small τ magnifies every gap
and the top token takes nearly all the mass. A large τ shrinks the gaps and many
tokens get a turn. The model's scores are unchanged. Temperature only decides
how sharply you follow them."
