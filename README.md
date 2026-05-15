# From Fine-Tuning to Attention — Inside LLMs

Homework solution for **L11 — LLM Deep Dive** (Nebius AI Dev). The notebook
[`From_Finetuning_to_Attention_Inside_LLMs.ipynb`](From_Finetuning_to_Attention_Inside_LLMs.ipynb)
covers two parts:

- **Part 1 (75 pts)** — QLoRA fine-tuning of two LLMs for level-adaptive QA
  (child / student / expert).
- **Part 2 (25 pts)** — Implementing and analyzing scaled dot-product attention.

---

## 1. How to run (Google Colab)

1. Open the notebook in Colab.
2. **Runtime → Change runtime type → T4 GPU** (free tier is enough). The code
   auto-detects bf16 vs. fp16, so it runs on T4 (no bf16) and on newer GPUs.
3. **Place the API key file on the Colab server:** in the Colab Files panel
   (left sidebar, folder icon), drag `NebiusAPIK.txt` into `/content/`. The file
   must contain **only** the key, starting with `v1.` and nothing else (no
   quotes, line numbers, or trailing newline issues — the loader strips
   whitespace and asserts the `v1.` prefix).
4. **Run all cells top-to-bottom.** Order matters — cells 14 and 17 depend on
   `train_df` / `test_df` built in cell 11 and on the trained models from cell 14.

Approximate runtime on a T4:
- Cell 11 (data generation, ~157 API calls): 10–15 min.
- Cell 14 (fine-tuning both models): 10–20 min.
- Cell 17 (eval + LLM judge, ~80 API calls): 3–5 min.

Files produced in `/content/`:
- `train.jsonl`, `test.jsonl` — the generated dataset.
- `smollm2-qlora-adapter/`, `flant5-qlora-adapter/` — saved LoRA adapters.

---

## 2. Repo contents

| File | Purpose |
|---|---|
| `From_Finetuning_to_Attention_Inside_LLMs.ipynb` | The graded notebook. |
| `NebiusAPIK.txt` | Your Nebius AI Studio API key (kept local; **do not commit**). |
| `README.md` | This file. |

---

## 3. Part 1 — QLoRA Fine-Tuning (75 pts)

### Task 1.1 — Prepare a custom dataset (15 pts)

**What we did**
- Loaded the first 5000 rows of `databricks/databricks-dolly-15k` and filtered
  to **`open_qa`** examples whose instruction starts with `why / how / what is /
  explain` (~580 questions).
- For each question, we called the **Nebius AI Studio** OpenAI-compatible
  endpoint (`https://api.studio.nebius.com/v1/`) with
  **`meta-llama/Llama-3.3-70B-Instruct`** to rewrite the Dolly reference answer
  at three explanation levels — `child`, `student`, `expert` — returned as a
  single JSON object.
- Robustness: JSON-mode is used when supported; if the model rejects
  `response_format`, the cell automatically falls back to free-text and
  extracts the JSON. Retries on transient failures.
- **Pipeline test** on 3 examples before the full run (as the assignment
  recommends), then full generation: **150 train questions × 3 = 450 training
  examples** and a **separate 20-example test set** drawn from later in the
  filtered list (no overlap with training).
- Two formats are derived from the same records to match each model's
  architecture:
  - Causal LM (SmolLM2): a single `text` field
    `### Question:\n ... \n### Expertise level:\n ... \n### Answer:\n ...`
  - Seq2seq (flan-t5): separate `input` (`Question: ... \nExpertise level: ...`)
    and `target` (the answer).
- Saved as `train.jsonl` / `test.jsonl`, reloaded to verify they parse, and
  shown in the notebook as `pandas` DataFrames (a submission requirement).

**Why this matters**
The dataset is the only thing that teaches the models *what "child", "student",
"expert" means* in this context. We use a strong external model (Llama-3.3-70B)
purely as a labeller — the small SmolLM2 and flan-t5 then distill that
behaviour into adapter weights they can carry without the labeller at
inference time.

### Task 1.2 — Fine-tune with QLoRA (10 pts)

**What we did**
- Loaded each base model in **4-bit NF4 quantization** with double quantization,
  then ran `prepare_model_for_kbit_training` to enable gradient checkpointing
  and the training-friendly settings 4-bit weights require.
- Attached **LoRA adapters** (rank=16, alpha=32, dropout=0.05) to the attention
  projection layers:
  - SmolLM2 (decoder-only): `q_proj, k_proj, v_proj, o_proj`, `TaskType.CAUSAL_LM`.
  - flan-t5 (encoder-decoder): `q, k, v, o`, `TaskType.SEQ_2_SEQ_LM`.
- Trained **only the adapter parameters** — the 4-bit base weights are frozen.
- SmolLM2 trained with `trl.SFTTrainer` + `SFTConfig` on the single `text`
  field (3 epochs, lr=2e-4, paged AdamW 8-bit).
- flan-t5 trained with `Seq2SeqTrainer` + `DataCollatorForSeq2Seq` on
  tokenized input/target pairs (5 epochs, lr=3e-4).
- Saved both adapters to disk.

**Why "QLoRA"**
Q = the frozen base weights are quantized to 4 bits, so the giant matrices live
in ~1/4 the memory of fp16 and are de-quantized on the fly during forward /
backward. LoRA = we never touch those frozen weights; instead, a tiny
low-rank update `ΔW = B·A` is trained per target layer. The optimizer only
tracks state for those few parameters, so optimizer memory (usually the
largest cost) is negligible. The combination is what makes fine-tuning
feasible on a T4 GPU.

### Task 1.3 — Evaluation (20 pts)

**What we did**
- For all 20 test examples we generated outputs from each model **both
  before and after fine-tuning**. We avoid reloading the base model by using
  `PeftModel.disable_adapter()` — the same object behaves as the base inside
  that context manager and as the fine-tuned model outside it.
- Used the same Nebius model as an **LLM judge** to fill the rubric's
  "Better after FT?" and "Notes" columns. The judge sees the question, the
  requested level, the expected answer, and both outputs, and returns a
  short JSON verdict.
- Two DataFrames are displayed — one per model — with the exact columns the
  assignment specifies: `Question | Level | Base Output | Fine-tuned Output |
  Expected Answer | Better after FT? | Notes`.

**Why this matters**
The judge gives a uniform automated assessment of *level fit*, clarity,
relevance, and faithfulness, which is hard to do manually for 40 generations.
The decision is recorded per row and a summary count is printed.

### Task 1.4 — Model comparison & discussion (15 pts)

Discussion is written in the notebook (markdown cell after Task 1.3). Key
points:
- **SmolLM2-360M-Instruct** (decoder-only, ~360M) shifts vocabulary and depth
  most sharply between levels and produces longer, more fluent answers.
- **flan-t5-small** (encoder-decoder, ~80M) follows target format crisply but
  has limited capacity, so the three levels look more similar and `expert`
  outputs are often terse.
- Architecture matters: decoder-only is built for open-ended, style-controlled
  continuation; encoder-decoder shines on short, well-specified transductions.

### Task 1.5 — Conceptual questions (15 pts)

Answered in the notebook. Summary:
1. **After FT** the models start respecting the `expertise level` field and
   produce stylistically distinct answers; the base models largely ignored it.
2. **Why QLoRA is memory-efficient:** 4-bit base weights shrink the model
   ~4–8×, and LoRA replaces the optimizer state of billions of parameters
   with the state of a few million.
3. **Higher LoRA rank** → more adapter capacity (helpful on complex tasks /
   larger data), but more memory, more compute, and higher overfitting risk
   on small datasets.
4. **LoRA / QLoRA vs. prompt engineering** — prompting is free and instantly
   flexible but limited in consistency, prompt length, and ability to teach
   genuinely new behaviour; QLoRA is the cheapest path to baked-in,
   consistent, format-respecting behaviour at modest up-front cost.

---

## 4. Part 2 — Understanding Attention (25 pts)

### Task 2.1 — Scaled dot-product attention from scratch (5 pts)

Implements

\[
\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
\]

in PyTorch:

1. `scores = Q @ K.transpose(-2, -1)` — pairwise dot products.
2. `scores /= sqrt(d_k)` — scaling prevents large magnitudes that would push
   softmax into a near-one-hot regime with vanishing gradients.
3. Optional `masked_fill(mask == 0, -inf)` — used for padding / causal masking.
4. `softmax(dim=-1)` — turns scores into probabilities per query row.
5. `output = attention_weights @ V` — weighted sum over values.

A sanity check at the bottom confirms shapes are correct and that each row
of `attention_weights` sums to 1.

### Task 2.2 — Visualize attention (5 pts)

`"the cat sat on the mat"` is tokenized, embedded with random vectors
(`d_model=16`), and used as Q, K, and V (self-attention). The resulting 6×6
attention matrix is plotted as a seaborn heatmap with the tokens as labels on
both axes. Each row (the query) shows where that token attends across the
keys.

### Task 2.3 — Experiments (15 pts)

**Experiment 1 — Change one word.** We use a small per-word embedding
dictionary so that shared words keep identical vectors across sentences and
only the *changed* word actually changes. Plotting attention for `"the cat sat
on the mat"` next to `"the dog sat on the mat"` shows that the row/column for
the swapped token moves the most, but because softmax normalizes across the
row, other tokens shift slightly too. We also print the max absolute
difference between the two attention matrices as a numeric witness.

**Experiment 2 — Compare two heads.** We create independent projection
matrices `W_Q`, `W_K`, `W_V` per head (each projects to `d_k=8`) and plot the
resulting attention patterns side-by-side. The two patterns differ because
each head operates in its own subspace.

**Answers** (in the notebook, immediately after the plots):
1. Yes — changing a word changes its embedding, which changes every
   dot-product involving that position; softmax then redistributes weight in
   that row.
2. Yes — different heads use different projection subspaces and therefore
   focus on different positions.
3. Multi-head attention lets the model attend to several kinds of
   relationships *in parallel* in one layer (syntactic, semantic,
   positional…), each in a smaller subspace, yielding a richer representation
   than a single attention pattern could provide.

---

## 5. Configuration knobs

All in cell 11 / cell 14 — change in one place and re-run.

| Knob | Where | Default | Effect |
|---|---|---|---|
| `GEN_MODEL` | cell 11 | `meta-llama/Llama-3.3-70B-Instruct` | Labeller + judge model. Swap to an 8B id for cheaper runs. |
| `N_TRAIN_QUESTIONS` | cell 11 | `150` | Training questions ×3 levels. Raise for more data, lower for faster runs. |
| `N_TEST_QUESTIONS` | cell 11 | `7` | Yields 21 → trimmed to 20. |
| LoRA `r`, `lora_alpha`, `lora_dropout` | cell 14 | 16 / 32 / 0.05 | Adapter capacity & regularization. |
| `num_train_epochs`, `learning_rate` | cell 14 | 3/2e-4 (causal), 5/3e-4 (s2s) | Training schedule. |
| `bnb_4bit_compute_dtype` | cell 14 | auto bf16/fp16 | Computed automatically from GPU capability. |

---

## 6. Troubleshooting

- **`401 Unable authenticate`** — `NebiusAPIK.txt` doesn't contain a clean key.
  The file should hold exactly the key starting with `v1.` — no quotes, line
  numbers, or extra whitespace. The loader prints a masked preview
  (`v1.CmQ...vsMkI len=...`) so you can confirm what was read.
- **`response_format` not supported** — the cell auto-detects this from the
  error message, disables JSON mode, and retries with free-text + JSON
  extraction. No action needed.
- **OOM on a T4** — lower `per_device_train_batch_size` in cell 14 (e.g.
  SmolLM2 → 2, flan-t5 → 4) or shrink `N_TRAIN_QUESTIONS`.
- **`NebiusAPIK.txt` disappeared after disconnect** — Colab wipes `/content/`
  when the runtime is recycled. Re-drag the file into the Files panel and
  re-run cell 11.
- **Model id 404** — if Nebius renames a model, set `GEN_MODEL` to the new id
  listed under your AI Studio dashboard.

---

## 7. Submission checklist

- [ ] All cells executed top-to-bottom, outputs visible.
- [ ] `train_df` and `test_df` displayed in cell 11.
- [ ] Both fine-tuning runs completed in cell 14.
- [ ] Both evaluation tables rendered in cell 17 with the 7 required columns.
- [ ] Discussion (1.4) and conceptual answers (1.5) present.
- [ ] Attention function, heatmap, both experiments, and the 3 attention
      answers present (Part 2).
- [ ] `NebiusAPIK.txt` **removed** before submitting (it's just an input file).
