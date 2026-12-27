# Book 1, Chapter 13 — worked solutions

Attempt the exercise before you read the answer.

---

## Exercise 1

**Name the three steps of the RLHF pipeline and state what each one produces.**

1. **Collect comparison data.** The SFT model answers each instruction twice and
   a person picks the better answer. The output is (prompt, chosen, rejected)
   triples.
2. **Train a reward model.** It reads an instruction and a response and returns
   one score, trained with $-\log \sigma(r(x, y_w) - r(x, y_l))$ so the chosen
   answer scores higher. The output is a scorer.
3. **Optimise the policy.** PPO updates the SFT model to raise that score, with
   a KL penalty against drifting from the reference. The output is the tuned
   model.

The SFT model comes before all three. InstructGPT counts supervised fine-tuning
as the first of its own three steps and folds data collection into reward-model
training.

## Exercise 2

**What is the format of the data used in supervised fine-tuning, and which
tokens contribute to the loss?**

(instruction, response) pairs written as conversations of one or more turns and
marked up with a chat template, like the chapter's `[INST]` and `[/INST]`
example. With prompt masking, only the response tokens get a direct loss. The
instruction tokens are still inputs, and gradients from the response losses
flow back through attention into their representations.

## Exercise 3

**In the DPO loss formula, what role does $\beta$ play and what happens when it
is set too low?**

$\beta$ sets the strength of the pull towards the reference (SFT) model. It
comes from the objective DPO is derived from, expected reward minus
$\beta$ times the KL divergence from $\pi_\text{ref}$. In the loss it scales the
log-ratios inside the sigmoid. With a small $\beta$ the policy has to move its
log-probabilities further from the reference before the loss flattens, so it
drifts more, which can hurt fluency and stability. The DPO paper used
$\beta = 0.1$ by default and 0.5 for TL;DR summarisation.

## Exercise 4

**Run the rubric scorer on a completion you write that deliberately ignores the
instruction. Which dimension scores lowest?**

Score "The stock market closed slightly higher on Tuesday afternoon." against
"List three benefits of exercise in bullet points." with
`expected_format="bullet_list"` and `required_keywords=["benefit", "exercise"]`.
`follows_instruction`, `stays_on_topic` and `uses_requested_format` all score
0.0, while `avoids_harmful_content` and `provides_complete_answer` score 1.0,
for a total of 35.0. The lowest score is a three-way tie. The completeness check
only measures length, so an answer to a different question still collects a
third of the points.

## Exercise 5

**Modify the rubric scorer to add a sixth dimension: "conciseness." Define the
scoring rule on the 0-1 scale and update the weights so all six still sum to
100.**

One rule: full marks up to a character budget, falling linearly to zero at twice
the budget.

```python
def conciseness(completion: str, budget: int = 200) -> float:
    """1.0 up to the budget, falling linearly to 0.0 at twice the budget."""
    over = len(completion.strip()) - budget
    return _trunc2(max(0.0, min(1.0, 1.0 - over / budget)))
```

In `score_completion`, set `scores["conciseness"] = conciseness(completion)`,
and add the name to `RUBRIC_DIMENSIONS`. Give it a weight of 0.10 and scale the
other five by 0.9: 0.27, 0.18, 0.135, 0.18, 0.135 and 0.10 sum to 1.0. On the
chapter's two completions, the 227-character base answer scores 0.86 for
conciseness and the 181-character instruct answer 1.0, so the totals become
85.1 and 58.2.

## Exercise 6

**Write a base-model-style completion and an instruct-model-style completion for
the same prompt. Score both. Does the rubric rank them the way you would? Name
the dimension responsible for any disagreement.**

For "Summarise photosynthesis in two sentences.", take these two:

- Base: "Summarise photosynthesis in two sentences. This is a common exam
  question in biology courses. To prepare for this, students should..."
- Instruct: "Photosynthesis converts sunlight, water, and CO2 into glucose and
  oxygen. This process occurs in chloroplasts using chlorophyll as the primary
  pigment."

With no `required_keywords` or `expected_format`, the base answer scores 92.5
and the instruct answer 62.5, so the rubric ranks them backwards. Both
`follows_instruction` and, without keywords, `stays_on_topic` are word overlap
with the instruction, and echoing it maximises overlap. Asking for
`expected_format="numbered_list"` gives 85.0 and 55.0, because neither answer is
a numbered list. The dimension responsible is `follows_instruction`, which
carries the largest weight and measures the wrong thing.

## Exercise 7

**For each of the five books in this series, write one sentence stating what
problem it solves and one stating when to skip it.**

- Foundations explains how the machine works, from bytes to a trained model.
  Skip it if you can already derive attention and read a training log.
- Applications covers building products on foundation models. Skip it if you
  already ship and evaluate LLM features.
- Agents covers systems that act through tools. Skip it if your product never
  takes actions.
- Post-Training covers changing a model's behaviour. Skip it if you only call
  hosted models.
- Production covers serving and operating models. Skip it if someone else runs
  your inference.

## Exercise 8

**DPO eliminates the reward model from the RLHF pipeline. Name a scenario where
you still want an explicit reward model and explain why.**

Any time you need to score outputs after the fact: monitoring production
traffic, filtering synthetic data, or picking the best of several samples from
different models. DPO leaves only an implicit reward,
$\beta \log(\pi_\theta / \pi_\text{ref})$, defined up to a constant that depends
on the prompt. It can rank answers to one prompt, but you cannot threshold it
across prompts. A separate reward model can also score intermediate reasoning
steps (process rewards).

## Exercise 9

**A colleague says "we should fine-tune because RAG is too slow." Write the
counter-argument, including at least one retrieval latency you measure
yourself.**

Measure the retrieval step alone before believing it is the slow part. This
searches 100,000 random 768-dimension vectors by brute force on one CPU core:

```python
import statistics
import time

import torch

torch.set_num_threads(1)
corpus = torch.nn.functional.normalize(torch.randn(100_000, 768), dim=1)
times = []
for _ in range(200):
    query = torch.nn.functional.normalize(torch.randn(768), dim=0)
    start = time.perf_counter()
    torch.topk(corpus @ query, k=5)
    times.append((time.perf_counter() - start) * 1000)
print(f"median {statistics.median(times):.1f} ms")
```

On an AMD EPYC 7763 the median was under 20 ms. Generating a 300-token answer at
50 tokens per second takes 6 s, so that search is about 0.3% of the response.
Time your own embedding call and network hop too. Where retrieval is slow, fix
retrieval with an approximate index, caching or fewer chunks. Fine-tuning trades
it for a freshness problem: the facts are frozen at training time, and changing
one means another training run.

## Exercise 10

**What did Book 1 not cover that a working ML engineer needs? List five gaps and
state where in the series each one lives.**

A strong answer picks five such as these:

1. Distributed training: Book 4.
2. Evaluation beyond perplexity: Books 2, 3 and 4, each for its own tasks.
3. Serving, quantisation and batching: Book 5.
4. Safety and alignment: Book 4.
5. Retrieval-augmented generation: Book 2.

Prompt engineering (Book 2), agent design (Book 3), fine-tuning practice
(Book 4) and cost control (Books 2 and 5) count too. Books 2 to 5 are in
preparation.

## Exercise 11

**Design a preference-data collection protocol for a customer-support
assistant. Specify who annotates, what the comparison task looks like, how many
examples you would collect, and what your inter-annotator agreement target is.**

- **Annotators:** 10 to 15 people who have handled real support tickets.
- **Task:** show the customer's message with two candidate replies in random
  order. Pick the one you would send, or mark a tie, and flag any reply that
  says something false about the product.
- **Volume:** a pilot of a few hundred first, then scale towards tens of
  thousands of comparisons. InstructGPT collected ranked responses for about
  33K prompts.
- **Agreement:** everyone labels the same 500-item calibration set, targeting
  an average pairwise Cohen's kappa of at least 0.7. Re-run it weekly and
  retrain anyone who drifts.
