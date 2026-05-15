# From Fine-Tuning to Attention — Project Review

A deep walkthrough of what was built, what was probed, and what we learned —
from the data we synthesized, through the two fine-tuned models, to the
attention mechanism we implemented from scratch.

---

## 1. The premise

Modern language models are powerful generalists, but most real-world uses need
a *narrow*, consistent behaviour: respond in a certain style, follow a certain
format, adapt to a certain audience. There are two ways to bend a model toward
that behaviour — engineer the prompt, or change the weights. This project
explores the second path on a concrete problem: making a small LLM answer a
question at a chosen explanation level (a child, a student, or a domain
expert). The same project also opens the hood and rebuilds the attention
mechanism that gives Transformers their behaviour in the first place, so that
the fine-tuning above isn't a black box.

The setup is intentionally modest — two small models, a few hundred training
examples, free-tier GPU — because the interesting question is not "can we
match GPT-4?" but "can a tiny model genuinely learn a new behaviour from a
small, carefully built dataset, on a single consumer GPU, using only adapter
weights?" The answer turns out to be yes, with caveats.

---

## 2. Building the dataset

We started from the Databricks Dolly-15k corpus and filtered it down to
open-ended `why / how / what is / explain` questions in the `open_qa`
category — about 580 high-quality knowledge questions, each with a single
reference answer. The reference answers are written for a generic adult
reader; the project's goal is to produce *three* versions of each.

We treated a strong external model (Llama-3.3-70B running on Nebius AI Studio)
as a *labeller* rather than as a generator at inference time. For each
question, it received the original Dolly reference and was asked to rewrite
the answer at three levels — simple-and-intuitive for a child, balanced
educational for a student, precise-and-technical for an expert — returned as
a single JSON object.

A few design choices matter here:

- **JSON-mode with a graceful fallback.** When the endpoint supports
  `response_format=json_object`, we use it; if not, the code automatically
  retries without it and extracts the JSON object from free-text using a
  tolerant regex. This is what kept the run reliable across model swaps.
- **A small pilot before the full sweep.** Three questions were generated and
  printed first, so any structural problem (missing keys, malformed JSON,
  authentication issues) would surface on a 6-second probe rather than during
  the 15-minute full run.
- **Two on-disk formats from one record.** A causal LM wants a single text
  blob (`### Question / ### Expertise level / ### Answer`), while a seq2seq
  model wants explicit `input` and `target` strings. Both views are produced
  from the same canonical record, so the dataset stays consistent across
  models.
- **Strict train/test separation.** The 20 test examples were drawn from
  questions *after* the training slice, so the test set is held-out by
  construction and was reviewed for quality before use.

The artifact is two JSONL files and two DataFrames, with every example
carrying its question, its requested level, and its level-appropriate answer.

---

## 3. Fine-tuning two very different architectures

We deliberately fine-tuned two models that are structurally different:

- **SmolLM2-360M-Instruct** — a decoder-only causal LM, already
  instruction-tuned, ~360M parameters. The natural fit for open-ended,
  style-controlled generation.
- **flan-t5-small** — an encoder-decoder model, ~80M parameters, very strong
  at clean transductions but with limited generation capacity.

Both were fine-tuned with **QLoRA** — the same recipe, just adapted to each
architecture's task type and module names.

### What QLoRA actually does

The base weights of each model were loaded in **4-bit NF4** quantization with
double quantization. That alone shrinks a model's memory footprint roughly
four to eight times compared with fp16; the weights are de-quantized on the
fly during forward and backward passes but never need to be stored in higher
precision. We then attached **LoRA adapters** — small, low-rank update
matrices that sit beside the frozen attention projection layers — and trained
*only* those adapters. The base model never moves.

Two consequences are easy to overlook but central to why this works at all:

1. The optimizer state — which usually dominates memory during training —
   tracks only the few-million adapter parameters, not the hundreds of
   millions of frozen base parameters. That's why a 360M model trains
   comfortably on a T4 that couldn't full-fine-tune even a tenth of that.
2. The behaviour we teach lives entirely in the adapter weights. We can ship
   them as a few-MB file alongside the base model, swap them in and out at
   inference time, and keep multiple specialisations of the same base.

We also automated bf16/fp16 selection — T4 GPUs don't support bf16, but
newer cards do, and the same notebook should run on both. The code probes
`torch.cuda.is_bf16_supported()` and switches accordingly.

The two trainers differ in shape but not in spirit:

- The decoder-only model uses `trl.SFTTrainer` on a single `text` field,
  treating the whole prompt-plus-answer as one autoregressive sequence.
- The encoder-decoder model uses `Seq2SeqTrainer` with a
  `DataCollatorForSeq2Seq`, tokenising the input and the target separately so
  the encoder sees the question-plus-level and the decoder sees the answer.

After training, both adapters are saved to disk.

---

## 4. Measuring what changed

Evaluation is where the project gets interesting, because the question
"is the fine-tuned model better?" only has meaning if we can compare it
honestly with the *same* model before training.

The clean trick we used: a `PeftModel` exposes a `disable_adapter()` context
manager. Inside that context, the model behaves exactly as the frozen
quantised base; outside, it behaves as the fine-tuned model. No second model
load, no version drift, no risk of comparing apples to oranges — just two
generations from the same object on the same hardware.

For each of the 20 test examples we generated:

- A **base output** (adapter disabled).
- A **fine-tuned output** (adapter enabled).

Both were then fed, along with the expected answer, to an **LLM judge** (the
same Llama-3.3-70B we used as labeller). The judge returned a structured
verdict — `"Yes" / "No" / "Similar"` plus a one-sentence note — and those
verdicts populated the comparison tables.

Using an LLM judge here is pragmatic: 20 examples × 2 models × 2 outputs =
80 generations whose subjective quality would otherwise need manual rating.
A judge isn't a perfect oracle — it correlates with human preference but can
miss factual errors — so we kept the raw outputs visible in the table. A
human can re-grade any row at will; the judge just provides the default.

---

## 5. What the comparison revealed

Two consistent patterns showed up across the rubric.

**The fine-tuned models actually learned the level conditioning.** Before
fine-tuning, the `expertise level` field in the prompt was largely cosmetic —
the model would answer the question, but the same answer would come back
whether you asked for `child` or `expert`. After fine-tuning, the conditioning
took hold: simpler vocabulary, shorter sentences, and analogies for `child`;
balanced educational tone for `student`; technical, precise, vocabulary-dense
text for `expert`. This is exactly the behaviour our dataset was constructed
to teach.

**Architecture decides the ceiling.** The decoder-only SmolLM2 produced
longer, more fluent, more stylistically distinct answers across levels — its
capacity and decoder-only training objective are well matched to free-form,
style-controlled continuation. The much smaller flan-t5 followed the *format*
of the target exactly (encoder-decoder training rewards that), but its three
levels often looked similar, and the `expert` outputs sometimes felt clipped.
This is not a bug — it's the predictable consequence of an 80M-parameter
encoder-decoder being asked to produce nuanced expository prose.

A more subtle observation: the seq2seq model rarely *hallucinated structure*
(it always emitted a clean target string), but it did sometimes hallucinate
*facts* under capacity pressure. The decoder-only model was less prone to
factual drift but more prone to over-generation — continuing past a clean
stopping point. Both behaviours improved after fine-tuning, which taught the
models to respect the prompt format and to stop after the answer.

---

## 6. The bigger lessons about adaptation

Stepping back from the tables, the project surfaces a few transferable
points about modern fine-tuning:

- **Prompting and fine-tuning are not competitors — they're a stack.** A good
  prompt can elicit behaviour the model already has. Fine-tuning teaches
  behaviour the model resists, makes it consistent across many inputs, and
  bakes it in so prompts can be shorter (and inference cheaper). Use prompts
  for what they're good at; reach for QLoRA only when prompts visibly stop
  working.
- **The dataset is the lever.** Two small, deliberate signals in our dataset
  — clear differences between the three levels, and consistent format
  conventions — produced visible behavioural change. We didn't need more
  parameters; we needed clearer training signal.
- **The frozen base does most of the work.** Adapters are tiny because they
  don't need to relearn language — they need to bias the existing
  representations toward a new behaviour. That's why QLoRA achieves so much
  with so few trainable parameters.
- **Rank is a regulariser.** Raising the LoRA rank gives more adaptive
  capacity but also more room to memorise the small training set. On a
  dataset of a few hundred examples, the sweet spot is small (we used 16);
  on tens of thousands of examples, higher ranks pay off.

---

## 7. Opening up the attention mechanism

The second half of the project rebuilds the operation that makes all of the
above possible. We implemented scaled dot-product attention from scratch in
PyTorch:

1. Compute pairwise dot products between every query and every key.
2. Divide by `√d_k` — without this scaling, large dot-product magnitudes push
   softmax into a near-one-hot regime where the gradient through softmax
   vanishes, and training stalls.
3. Optionally apply a mask (set masked positions to `-∞` *before* softmax so
   they receive zero probability).
4. Softmax over the key axis to get attention weights — each query gets a
   probability distribution over keys.
5. Take a weighted sum of value vectors using those weights.

A sanity check confirms the output and weight shapes are correct, and that
every row of weights sums to one (a softmax invariant).

### Visualising what attention "sees"

We then took the sentence *"the cat sat on the mat"*, embedded it with random
vectors, fed it as Q, K, and V, and plotted the 6×6 attention matrix as a
heatmap with tokens on both axes. This made one thing very concrete:
attention is just *learned soft pointers between positions*, and the heatmap
shows exactly which positions a given query position is pointing at and how
strongly.

### Probing how attention reacts

Two small experiments turned the static picture into something we could
interrogate.

**Sensitivity to input.** We rebuilt the heatmap for *"the dog sat on the
mat"* — one word swapped. To make the comparison meaningful we used a small
per-word embedding dictionary so that shared words kept identical vectors;
only `cat → dog` actually changed. The attention pattern shifted, as
expected, but the shift wasn't confined to that token's row and column:
because softmax normalises across the whole row, every other token's
distribution drifted slightly. We also printed the maximum absolute
difference between the two matrices as a numeric witness. The point: *every
embedding influences every other entry*, even if only one token actually
changed.

**Multiple heads see different things.** We created two attention heads, each
with its own `W_Q, W_K, W_V` projection matrices, and plotted the resulting
attention matrices side-by-side. The two heads produced visibly different
patterns. This is exactly the rationale for multi-head attention in real
Transformers: each head projects the same input into a different subspace, so
the layer can simultaneously model several different kinds of relationship —
local syntax, longer-range semantics, positional structure — at the cost of
making each head a little smaller. The concatenation and output projection
(which we didn't expand into) then mix the heads' contributions.

---

## 8. Three insights from rebuilding the mechanism

Doing this by hand brought a few things into focus that a library call hides.

- **The √d_k scaling is not cosmetic.** It exists for numerical reasons that
  only become visible when you remove it: distributions sharpen, softmax
  saturates, gradients vanish. The scaling is a tiny line of code holding the
  entire training stack together at higher dimensions.
- **Attention is a soft routing operation.** It doesn't compute features; it
  *gathers* them. Each query position decides where to look, and how much,
  and the result is a context-mixed vector. This is why attention generalises
  so well across modalities — the operation doesn't assume language.
- **Heads diverge because their projections do.** Without head-specific
  projection matrices, multiple heads would be redundant. The diversity in
  the heatmaps is entirely a consequence of `W_Q, W_K, W_V` being
  independent — a small architectural decision with outsized representational
  payoff.

---

## 9. Pulling it together

The two halves of the project mirror each other. In the first half we used a
quantised, partially trainable Transformer to teach a small model a new
behaviour cheaply, treating it largely as a black box. In the second half we
opened the mechanism that does the actual work inside that box and showed,
on six tokens, why it can learn things at all. The same operation — softmax
of scaled dot products, weighted by independent projections, repeated across
heads and layers — underwrites everything from the level-adaptive QA system
above to the labeller model that generated its training data.

The practical result is a notebook that runs end-to-end on a free Colab T4,
produces two fine-tuned adapters, generates and judges its own evaluation
table, and visualises attention from first principles. The pedagogical
result, hopefully, is a slightly less mysterious view of how modern LLMs are
adapted and how they work.
