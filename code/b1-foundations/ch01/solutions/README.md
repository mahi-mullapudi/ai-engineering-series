# Book 1, Chapter 1 — worked solutions

Attempt the exercise before you read the answer. The code blocks import from
`ngram_model.py`, so run them from the `python/` directory.

---

## Exercise 1

**Name the three transitions in Figure 1.1 and state what each one changed.**

N-grams to RNNs and LSTMs: context became learned instead of a fixed window of
counted symbols. RNNs to attention: the model could look directly at every
input position instead of squeezing the history through one fixed-size state
one step at a time. Attention to scale: attention runs as parallel matrix
operations, which made it practical to train far larger models on far more
data.

## Exercise 2

**Explain why self-supervised learning removed the data bottleneck that limited
supervised approaches.**

In supervised learning every example needs a human-provided label, so the
dataset grows only as fast as annotators work. In self-supervised language
modelling the label is the next token, which is already in the text. The
dataset grows as fast as you can collect text, with no annotation step.

## Exercise 3

**State the Chinchilla finding in one sentence, and explain what it meant for
models trained before 2022.**

As the compute budget grows, parameters and training tokens should grow
together, roughly one doubling of each for the other. Many earlier models,
GPT-3 and Gopher among them, had too few training tokens for their size. For
the same training compute, Chinchilla spent less on parameters and more on
data, beat Gopher on downstream benchmarks, and was cheaper to run.

## Exercise 4

**Modify the n-gram code to build a 4-gram model. Does perplexity on the
training corpus improve? Explain why it may not improve on held-out text.**

The functions already take `n`, so the change is one tuple in the loop inside
`main`: add `(4, "4-gram")`. Training perplexity improves from 2.69 (bigram)
and 1.41 (trigram) to 1.33. The gain is memorisation. Of the 48
three-character contexts, 43 have only one continuation in the 96-character
corpus.

On held-out text a longer context is more likely to meet a transition it has
never seen, and without smoothing one is enough for infinite perplexity.
`the cat of` scores 1.53 with the trigram and infinity with the 4-gram.

## Exercise 5

**Add Laplace smoothing (add-1) to the bigram counts over the training
vocabulary, then normalise the rows for scoring and sampling. Compare
perplexity to the unsmoothed version on text that uses only training characters
but contains an unseen pair.**

```python
from collections import Counter

from ngram_model import (CORPUS, build_ngram_counts, counts_to_probs,
                         perplexity, sample)

counts = build_ngram_counts(CORPUS, 2)
vocab = sorted(set(CORPUS))
smoothed = counts_to_probs({
    context: Counter({
        ch: counts.get(context, Counter())[ch] + 1 for ch in vocab
    })
    for context in vocab
})
unsmoothed = counts_to_probs(counts)

for text in ("a dog sat", CORPUS):
    print(perplexity(text, unsmoothed, 2), perplexity(text, smoothed, 2))
print(sample(smoothed, 2, 60, seed=42))
```

`a dog sat` contains `a` followed by a space, which never occurs in the corpus.
Unsmoothed, it scores infinity. Smoothed, it scores 7.94. The price shows on
the training corpus itself, where perplexity rises from 2.69 to 5.55: add-1
puts 15 pseudo-counts on every row, which swamps rows with few real
observations.

## Exercise 6

**Sample up to 200 characters from both the bigram and trigram with seed 42.
Which output looks more like English? Identify patterns the trigram captures
and the bigram misses, and explain why the trigram stops early.**

```python
from ngram_model import CORPUS, build_ngram_counts, counts_to_probs, sample

for n in (2, 3):
    probs = counts_to_probs(build_ngram_counts(CORPUS, n))
    text = sample(probs, n, 200, seed=42)
    print(n, len(text), text)
```

The bigram returns 201 characters, starting
`log thendog athe the at t the ton the og candond sathend`. The trigram returns
80:

```text
log to to the mat on the mat on to the dog rand the log the mat and the dog road
```

The trigram looks far more like English. Every word but `rand` appears in the
corpus, and words such as `the` and `dog` come out whole. The bigram only knows
which character follows which, so it loses word boundaries (`thendog`,
`candond`). `rand` shows the limit of two characters of context: after `ran`
the model sees `an`, which in the corpus is also the start of `and`.

The trigram stops early because it emits `road`. Its context is then `ad`,
which occurs only at the very end of the corpus, so there is no row to sample
from.

## Exercise 7

**Using the formula $C \approx 6ND$, compute the approximate FLOPs for training
a 7B parameter model on 2 trillion tokens. Express the result in scientific
notation.**

$C \approx 6 \times 7 \times 10^9 \times 2 \times 10^{12} = 8.4 \times 10^{22}$
FLOPs. At an assumed 1 PFLOP/s per GPU, that is $8.4 \times 10^7$ GPU-seconds,
or about 970 GPU-days at full utilisation.

## Exercise 8

**Compute the entropy of the bigram distribution conditioned on the character
"t" in the demo corpus. Interpret the number in terms of predictability.**

```python
import math

from ngram_model import CORPUS, build_ngram_counts

row = build_ngram_counts(CORPUS, 2)["t"]
total = sum(row.values())
print(dict(row))
print(-sum(c / total * math.log2(c / total) for c in row.values()))
```

In the corpus, `t` is followed by `h` 8 times, a space 5 times and `o` once.
The entropy is 1.26 bits. Since $2^{1.26} \approx 2.4$, the next character
after `t` is about as uncertain as a choice among 2.4 equally likely options:
`h` and the space carry almost all the probability.

## Exercise 9

**Explain why perplexity is often lower on the training data. Construct a
held-out string whose perplexity beats the training score.**

The rows are the training text's own frequencies, so no other table of the same
order gives that text a higher probability. New text tends to use rarer
transitions, or unseen ones, which make this unsmoothed model's perplexity
infinite. A held-out string built from common transitions can still beat the
training average:

```python
from ngram_model import (CORPUS, build_ngram_counts, counts_to_probs,
                         perplexity)

text = "the dog sat on the mat"
assert text not in CORPUS
for n in (2, 3):
    probs = counts_to_probs(build_ngram_counts(CORPUS, n))
    print(n, perplexity(text, probs, n), perplexity(CORPUS, probs, n))
```

It scores 2.46 with the bigram (training 2.69) and 1.35 with the trigram
(training 1.41).

## Exercise 10

**A trigram model over a 50,000-word vocabulary has how many possible contexts?
Compute the number. If each context requires 8 bytes of storage, how much
memory is needed? Explain why this makes large n-grams impractical.**

A trigram context is two words, so there are $50{,}000^2 = 2.5 \times 10^9$
contexts. At 8 bytes each that is $2 \times 10^{10}$ bytes, or 20 GB, before
storing a single next-word count. A 5-gram has
$50{,}000^4 = 6.25 \times 10^{18}$ contexts, which is 50 exabytes at the same
rate. No corpus could fill such a table: a trillion-token corpus visits at most
a trillion of those contexts, fewer than one in six million.

## Exercise 11

**A colleague says "GPT-4 is just a next-token predictor, so it cannot really
understand language." Construct the strongest version of their argument, then
the strongest rebuttal. Take a position.**

Open, no single key. The strongest version of the argument: the objective
rewards predicting surface forms, and nothing in it requires a representation of
meaning, reference or truth. Understanding may need grounding in the world that
text alone cannot supply. The strongest rebuttal: predicting text well at scale
pushes a model to represent syntax, facts and reasoning internally, and you can
probe for those representations. A good answer picks a side and says what
evidence would change its mind.

## Exercise 12

**Read the Schaeffer et al. (2023) paper on emergent abilities. Design an
experiment that would distinguish between "the capability appears abruptly" and
"the metric hides gradual improvement." Specify the metric you would use.**

Run one task across a ladder of model sizes trained the same way. Pythia's
suite is convenient: eight sizes from 70M to 12B parameters, trained on public
data in a fixed order. Score each model two ways on a fixed evaluation set:
exact match, and a continuous metric such as the log-probability of the correct
answer. If the continuous metric climbs steadily with size while exact match
jumps, the jump comes from the metric. If the continuous metric jumps too, the
capability itself changed. Use enough examples that the error bars at each size
do not hide the shape.
