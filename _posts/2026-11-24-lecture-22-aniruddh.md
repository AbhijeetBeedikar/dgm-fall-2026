---
layout: distill
title: "Lecture 22: Parameter-Efficient Fine-tuning: LoRA, Adapters, and Prompting"
description: "Adapting a big pretrained model cheaply: adapters, LoRA, soft prompts, and retrieval, followed by the lecture's open questions on open vs. closed AI, evaluation, and trust."
date: 2026-11-24

lecturers:
  - name: Ben Lengerich
    url: "https://adaptinfer.org"

authors:
  - name: Aniruddh Eramangalath
    url: "#"

editors: []

abstract: >
  Full fine-tuning updates every weight of a large model, which is expensive
  in memory and storage and can erase what the base model already knows.
  This lecture presents parameter-efficient fine-tuning (PEFT): freeze the
  pretrained weights and train a small add-on, on the order of 1% of the
  parameters or fewer. We cover adapters, LoRA and its merging trick, BitFit,
  prompt and prefix tuning, and the choice between fine-tuning and retrieval
  (RAG). The second half of the lecture is discussion: open vs. closed
  weights, which skills AI makes more valuable, looped transformers, and how
  to decide which numbers and reasoning traces to trust.
---

**Scope.** These notes follow Lecture 22, "Adapting Big Models, and Some Opinions" (November 24, 2026). Part 1 is technical: parameter-efficient fine-tuning and retrieval. Part 2 collects the lecture's opinion and discussion material; positions attributed to the lecturer are marked as such. This material was announced as not on the final exam, and HW5 Part C implements LoRA.

## 1. Why not just fine-tune everything?

Training a model with Adam in mixed precision requires storing, for every parameter, the weight itself, its gradient, and two optimizer moments. For a 7B-parameter model:

| Method | Memory per parameter | Memory to train (7B) |
| --- | --- | --- |
| Full fine-tuning (Adam, mixed precision) | $\approx$ 16 bytes | $\approx$ 112 GB |
| LoRA (base frozen in bf16) | $\approx$ 2 bytes | $\approx$ 14 GB |
| QLoRA (base frozen in 4 bits) | $\approx$ 0.5 bytes | $\approx$ 3.5 GB |

<figure id="memory-7b" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-22/memory-7b.png' | relative_url }}" alt="Bar chart of training memory for a 7B model: full fine-tuning about 112 GB at 16 bytes per parameter, LoRA about 14 GB at 2 bytes per parameter, QLoRA about 3.5 GB at 0.5 bytes per parameter." />
  <figcaption>
    <strong>Figure 1. Training memory for a 7B model.</strong>
    Full fine-tuning stores weights, gradients, and two Adam moments at mixed precision, roughly 16 bytes per parameter, about 112 GB for a 7B model. Training only a low-rank adapter drops this to about 14 GB, and QLoRA's 4-bit base weights to about 3.5 GB. Original figure computed for these notes from the per-parameter costs in the table above.
  </figcaption>
</figure>


Memory is only one of three practical problems:

- **Memory.** Gradients and Adam state must be kept for every trainable weight.
- **Storage.** Full fine-tuning produces a complete copy of the model for every task or user.
- **Forgetting.** Updating every weight on a small dataset can erase capabilities the base model already had.

There is also a hypothesis that motivates everything below: fine-tuning datasets are small, so the *change* a task needs is probably small too. PEFT methods are different ways of parameterizing a small change.

## 2. Where can the new parameters go?

All PEFT methods freeze the pretrained weights $W_0$ and train $\lesssim 1\%$ as many parameters, so one frozen base model can serve many small task-specific add-ons. The methods differ in where the trainable part lives:

- **Inside the weights:** $W_0 + \Delta W$ with $\Delta W$ low-rank (LoRA).
- **New modules:** small networks inserted into each block (adapters).
- **In the input:** learned virtual tokens (prompt tuning, prefix tuning).
- **A subset of the existing weights:** e.g., only the bias terms (BitFit <d-cite key="benzaken2022bitfit"></d-cite>).

The extreme point of the spectrum is in-context learning (Lecture 19), which trains nothing at all.

## 3. Adapters

Adapters <d-cite key="houlsby2019parameter"></d-cite> insert a small bottleneck MLP, with its own residual connection, into each transformer block. The bottleneck projects the hidden state down to a much smaller dimension, applies a nonlinearity, and projects back up.

Two properties matter:

- **Near-identity start.** The adapter is initialized so that it starts close to the identity function, so training starts from the pretrained model rather than a perturbed version of it.
- **Strong results, few parameters.** On GLUE, adapters came within 0.4% of full fine-tuning while adding only 3.6% parameters per task.

The cost is structural: adapters are extra layers, so they add latency at inference time, on every forward pass, forever. This is the cost LoRA is designed to avoid.

## 4. LoRA: learn a low-rank change to each weight

LoRA <d-cite key="hu2021lora"></d-cite> keeps $W_0$ frozen and learns the update as a product of two small matrices. For a weight matrix $W_0$, the adapted forward pass is

<d-math block>
h = W_0 x + \frac{\alpha}{r} B A x,
</d-math>

where $A$ and $B$ are trainable, the inner dimension $r$ is the **rank**, and $r \ll \min(d, k)$ for a $d \times k$ matrix.

- **Hypothesis.** The change a new task requires has low *intrinsic rank*: a few directions in weight space suffice.
- **Initialization.** $A$ is random and $B = 0$, so $BA = 0$ at the start and training begins exactly at the pretrained model.
- **Scaling.** The factor $\alpha / r$ keeps the size of the update steady as $r$ changes, so rank can be swept without the update's scale changing with it.

### 4.1 Counting LoRA parameters

A full $4096 \times 4096$ matrix has $16{,}777{,}216$ parameters. LoRA trains $r(d + k)$ parameters instead, which grows *linearly* in $r$ and $d$ rather than quadratically in $d$:

| Method | Trainable parameters | Fraction |
| --- | --- | --- |
| Full fine-tuning | 16,777,216 | 1 |
| LoRA, $r = 1$ | 8,192 | 1/2048 |
| LoRA, $r = 4$ | 32,768 | 1/512 |
| LoRA, $r = 16$ | 131,072 | 1/128 |
| LoRA, $r = 64$ | 524,288 | 1/32 |

At GPT-3 scale (175B), LoRA used 10,000$\times$ fewer trainable parameters and 3$\times$ less GPU memory than full fine-tuning.

<figure id="lora-params-vs-rank" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-22/lora-params-vs-rank.png' | relative_url }}" alt="Line chart of LoRA trainable parameters against rank for one 4096 by 4096 matrix: 8,192 parameters at rank 1 rising linearly to 524,288 at rank 64, versus 16,777,216 for full fine-tuning." />
  <figcaption>
    <strong>Figure 2. LoRA's parameter count grows linearly in the rank.</strong>
    For one $4096 \times 4096$ weight matrix, LoRA trains $r(d + k) = 8192r$ parameters: even rank 64 needs only 524,288, about 3% of the 16,777,216 parameters of the full matrix. Original figure computed for these notes.
  </figcaption>
</figure>


### 4.2 Merging: free inference

<figure id="lora-merge" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-22/lora-merge.png' | relative_url }}" alt="Diagram of LoRA merging: the frozen pretrained weight W0 plus the trained scaled low-rank update alpha over r times BA equals the merged weight that is deployed." />
  <figcaption>
    <strong>Figure 3. Merging a LoRA adapter.</strong>
    After training, the adapter can be folded into the base weight, $W_{\text{merged}} = W_0 + \frac{\alpha}{r} BA$, so the deployed model is a single ordinary weight matrix with no adapter latency. Keeping the adapter separate instead lets one frozen base serve many tasks. Original figure drawn for these notes.
  </figcaption>
</figure>


Because $BA$ has the same shape as $W_0$, after training the update can be folded back into the base weights:

<d-math block>
W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A.
</d-math>

The merged model is architecturally identical to the original, produces exactly the same outputs as the unmerged model, and has **no extra inference cost**, unlike adapters. Merging also makes task swapping easy: subtract one task's $BA$ and add another's. Alternatively, keep the base unmerged and maintain many small per-user $(A, B)$ pairs against one shared base model.

### 4.3 Why does low rank work, and what does it cost?

- **Why it works.** The base model already contains the features; a task mostly needs a small change in direction, so even $r = 1$ was competitive when adapting GPT-3. Rank $r$ acts as a capacity knob, analogous to an adapter's bottleneck width.
- **What it costs.** On harder targets such as code and math, LoRA *learns less* than full fine-tuning, and *forgets less* of what the base model could do <d-cite key="biderman2024lora"></d-cite>. These are two sides of the same constraint.
- **A caveat on the story.** The weight changes produced by full fine-tuning have 10--100$\times$ higher rank than typical LoRA updates, so low rank is an approximation, not a description of what full fine-tuning does.

The practical consequence for evaluation (and for HW5): measure both sides, e.g., the loss on the target distribution you trained on (Austen) against the loss on a distribution you did not train on (Shakespeare), to see learning and forgetting separately. QLoRA <d-cite key="dettmers2023qlora"></d-cite> pushes the memory savings further by freezing the base in 4-bit precision.

## 5. From hard prompts to soft prompts

A **hard prompt** is made of real tokens ("Classify the sentiment: ..."), chosen by hand or by search; nothing is trained. **Prompt tuning** <d-cite key="lester2021power"></d-cite> instead prepends $k$ *learned* vectors to the input embeddings:

- The vectors need not correspond to any real word.
- They are trained by gradient descent with the model frozen.
- The parameter count is tiny: $k \times d$, e.g., $20 \times 4096 = 81{,}920$ parameters for the whole model.
- Prompt tuning becomes competitive with full fine-tuning once models reach billions of parameters.

**Prefix tuning** <d-cite key="li2021prefix"></d-cite> goes further and learns keys and values at *every* layer, rather than vectors only at the input, at the cost of longer attention throughout the network.

## 6. Comparing the options

| Method | What is trained | Extra inference cost | Merge into $W_0$? |
| --- | --- | --- | --- |
| Full fine-tuning | Every weight | None | n/a (a new model) |
| BitFit | Bias terms only | None | Yes |
| Adapters | Small MLPs in each block | Extra layers (latency) | No |
| LoRA | Low-rank $B, A$ per weight matrix | None once merged | Yes |
| Prompt tuning | $k$ input embeddings | $k$ extra tokens | No |
| Prefix tuning | Keys/values at every layer | Longer attention | No |
| In-context learning | Nothing | A long prompt | n/a |

## 7. Fine-tune or retrieve?

Retrieval-augmented generation (RAG) <d-cite key="lewis2020retrieval"></d-cite> changes the *context*, not the weights. The lecture's rule of thumb:

| Retrieve (RAG) | Fine-tune (e.g., LoRA) |
| --- | --- |
| Facts that change or must be cited | Behavior, style, format |
| Private documents, recent events | Domain skills and vocabulary |
| Update by editing the document store | Update by training again |
| No training; weights unchanged | Cheap to serve once merged |

Often the answer is both: a fine-tuned model that is good at using retrieved documents.

**Part 1 summary.** Freeze the big model and train a small add-on ($\lesssim 1\%$ of parameters). Adapters add bottleneck modules and inference latency. LoRA learns $h = W_0 x + \frac{\alpha}{r} BAx$ with $B = 0$ at initialization and merges into $W_0$ for free. Prompt and prefix tuning learn vectors in the input or at every layer. The standing trade-off is that PEFT learns less and forgets less, so evaluate both. RAG changes the context, not the weights.

---

## 8. Part 2: Opinions and open questions

The second half of the lecture is a set of semi-technical questions without settled answers: in practice, should you prompt, retrieve, or fine-tune? Which skills last? Open vs. closed: who gets to build and adapt AI? And what society and institutions do we want to build?

### 8.1 Moral lenses

Four lenses were used throughout the discussion:

- **Consequences:** who benefits, and who bears the cost?
- **Consent and rights:** what did the people affected agree to?
- **Responsibility:** if it goes wrong, who answers for it?
- **Character:** what would you be proud to have built?

### 8.2 AI makes statistical thinking more important

A model can find that patients on a treatment have worse outcomes, but cannot tell you alone whether the treatment *causes* harm (sicker patients get treated). It can find a shortcut that scores well on the test set, but cannot tell you whether the shortcut survives a new site or an intervention, or whether the data were a biased sample. The better models get at finding patterns, the more it matters to know which patterns mean something you want to encode.

### 8.3 In practice: climb one rung at a time

<figure id="adaptation-ladder" class="l-body-outset">
  <img src="{{ 'assets/img/notes/lecture-22/adaptation-ladder.png' | relative_url }}" alt="The adaptation ladder: prompt first, then retrieve with RAG, then LoRA, and full fine-tuning only if the lower rungs fail." />
  <figcaption>
    <strong>Figure 4. The adaptation ladder.</strong>
    Try the cheap, reversible rungs first: prompt, then retrieval, then a small adapter, and only then full fine-tuning. Original figure drawn for these notes, after the Lecture 22 slides.
  </figcaption>
</figure>


1. **Prompt** (minutes; nothing trained, Lecture 19).
2. **Retrieve** (hours; facts that change, RAG).
3. **LoRA** (about a GPU-day; behavior and format; $\lesssim 1\%$ of weights).
4. **Full fine-tune** (expensive; new skills, and more forgetting).

The lecturer's take: most teams reach for fine-tuning one rung too early, and knowledge you need to check and keep current belongs outside the weights. Build the evaluation set *before* choosing a rung; it outlives every model you try. Move up only when the evaluation shows the lower rung has plateaued.

### 8.4 Which skills get cheaper, which get more valuable?

Getting cheaper: writing a model implementation, generating experiments, producing an analysis, writing tests. Getting more valuable: knowing whether it is the right model, designing informative experiments, recognizing a misleading analysis ("diagnose the curves"), and knowing what correctness means. The lecturer's take: coding agents will write more of the code, but you are still responsible for whether the result is right; use AI coding tools aggressively, but not to skip building your own judgment.

### 8.5 Old ideas keep coming back: recurrence and looped transformers

Latent feedback, where position $t$ reads position $t-1$'s hidden state, is recurrence again, and it gives up the parallel training that let transformers replace RNNs (Lecture 18). Architectures cycle; the fundamentals (BPTT, gradient flow, what parallelizes) keep paying off.

A **looped transformer** applies the same block $K$ times: the parameters of one block, the compute of $K$. This is weight sharing again, across depth instead of time, as in an RNN. Training it means backpropagating through $K$ loops of one block, much like BPTT, with the same vanishing/exploding gradient risks; residual paths help. An open question raised in lecture: if a model reasons in loops instead of written tokens, there is no chain of thought to read. Is that worse, or was the text never faithful anyway?

**Example: Inkling 2 Mini.** A prelude, loop, and coda: layers 0--5 and 18--23 run once, while the 12-layer core runs 3 times with shared weights, giving 48 layer visits from 24 stored layers. Two different savings should not be confused: mixture-of-experts activates 8 of 128 experts per token (3.4B of 26.4B parameters active), saving compute; looping reuses weights but still pays compute on every pass. Counting all three passes, active parameters per token rise from 3.4B to 5.4B while total parameters stay at 26.4B, because looping revisits the same weights rather than adding new ones. The model otherwise uses familiar parts: residual connections, RMSNorm, SwiGLU feed-forward layers, grouped-query and sliding-window attention.

**Parameters or passes?** A bigger model stores more facts and skills but pays full compute on every token, easy or hard, and its memory and serving cost grow with $N$. Looping or thinking longer reuses the same weights, and techniques like chain of thought and best-of-$k$ spend tokens on hard questions (Lecture 21), but no amount of extra compute can recall a fact the model never stored. Since compute grows with the active parameters used per token ($C \approx 6ND$, Lecture 19), looping and longer thinking buy more compute per answer without storing more weights.

### 8.6 Suppose an agent writes your training run

A coding agent can now write and run an entire training pipeline. Discussion questions from the lecture: Which parts of this course would you still insist on doing, or checking, yourself? Which mistakes might an agent make that a loss curve would reveal? What would you need to see before trusting its result? What should a deep-learning course teach in 2030? And the moral question: if the agent's model later harms someone, who is responsible: you, the agent, or its vendor?

### 8.7 Who builds AI? Closed vs. open weights

| Closed (API access) | Open weights |
| --- | --- |
| GPT, Claude, Gemini | Llama, Qwen, DeepSeek, Mistral, Gemma |
| Usually the strongest models | Download, inspect, adapt with LoRA |
| Provider controls use, updates, safeguards | Results can be reproduced |
| Weights cannot be inspected or freely adapted | Once released, cannot be recalled |

PEFT is what makes open weights usable by everyone: QLoRA adapts a 65B model on a single GPU.

Openness is a **spectrum**: API only (query the model); open weights (data usually withheld); data and code too (reproduce the recipe); checkpoints and logs too (study training itself). As an example at the far end, K2-Horizon (Nov 2026) released six fully open models, from a 0.9B dense model to a 375B MoE with 23B active parameters, together with the 22T-token corpus, checkpoints, and training logs. The data matters because you can check memorization and test-set contamination and read real training curves. Discussion: which level of openness answers the safety argument, and which answers the science argument?

The framing question for the whole debate: should the weights of the next frontier model be released openly? Who gains, and who bears the risk? Does your answer change if the model is 10$\times$ more capable? Is training on a closed model's outputs (distillation) fair game? And who should get to make this decision for everyone else?

### 8.8 Which numbers would you trust?

Four checks on any reported number: **Contaminated?** Was the test set in the training data? **Optimized for?** Was the model tuned to this benchmark (Goodhart's law)? **Comparable?** Same prompts, sampling, hardware, and baselines? **Relevant?** Does it measure your task?

### 8.9 Accuracy is not correctness

- **Accuracy:** how often is the system right? (e.g., 95% on the test set)
- **Reliability:** when can we expect it to be right? (right on common cases, wrong on rare patients)
- **Verifiability:** can we tell whether *this* answer is right? (code with tests: errors are cheap to catch)

A 95%-accurate model can be useless, and an 80%-accurate one transformative, if its mistakes are cheap to catch.

### 8.10 Training on model outputs: help or harm?

It **helps** when the output can be checked (math, code with tests; RLVR, Lecture 21), in distillation (a strong teacher trains a small student, Lectures 20--21), and for filling gaps in rare formats, languages, and edge cases. It can **hurt** because maximum likelihood fits the corpus, not the world, so generated errors become targets; because model after model trained on the previous one can lose the rare cases ("model collapse"); and because generated text, once on the web, is hard to filter out. K2-Horizon's data pipelines generated about 10T tokens of synthetic pretraining data. The lecture's question: would you rather have more data, or more checked data?

### 8.11 Can you trust a reasoning trace?

There is an unverified claim that a closed model's visible reasoning does not match how it reaches its answers, possibly so that distillation fails. Independently of that claim, faithfulness (Lecture 21) is a real issue: a written chain of thought need not be the real reason for an answer. This matters for distillation, which does SFT on a stronger model's outputs: if the trace is not the real process, the student imitates the wrong thing. Two tests were proposed: edit the trace and see whether the answer changes, and distill on traces vs. answers only and compare.

### 8.12 Opinion: AI should show its work

The lecturer's position: ask for **artifacts you can check**, not a transcript you have to trust. A chain of thought can leave out what actually drove the answer, disappears when the session ends, and is tied to one model and one provider. Saved rules, mappings, and checks can be read by an expert, argued with, fixed, and reused when you switch models. Evidence from the lecturer's work at Intelligible: AI analyzes a company's data and works out rules, mappings, and checks; saved and checked, these let models reproduce all 8 known decisions in a finance pilot on every run, while written instructions alone got 1 to 4.

### 8.13 Discussion: accurate or intelligible? And what would you refuse?

Model A is 2% more accurate, but nobody can say why it makes any given prediction. Model B is slightly worse, but a domain expert can read and correct it. Which do you deploy? Does the answer change for medical triage, loan approval, or ad ranking? What evidence would make you trust Model A? Is 2% on the test set the right comparison (Goodhart's law, Lecture 20)? Does the person the model decided about have a right to an explanation they can contest?

Closing exercise: name one thing you could now build with what you learned in this course that you would refuse to build, and why. Which lens did you use (consequences, consent, responsibility, or character)? Does your answer change if someone else would build it anyway, or if your employer asked you to build it?

## 9. Key takeaways

- Full fine-tuning is expensive in memory ($\approx$ 112 GB for a 7B model with Adam), storage (a full copy per task), and forgetting. PEFT freezes $W_0$ and trains $\lesssim 1\%$ as many parameters.
- Adapters insert bottleneck MLPs (near-identity start, GLUE within 0.4% of full fine-tuning at 3.6% added parameters) but add inference latency.
- LoRA learns a low-rank update $h = W_0 x + \frac{\alpha}{r} BAx$ with $B = 0$ at initialization; it merges back into $W_0$ for zero extra inference cost, learns less and forgets less than full fine-tuning, and its parameter count grows linearly in $r$ and $d$.
- Prompt tuning learns $k$ input vectors and matches full fine-tuning at billion-parameter scale; prefix tuning learns keys and values at every layer; BitFit trains only biases.
- Choose the adaptation rung in order: prompt, retrieve, LoRA, full fine-tune, and build the evaluation set first. RAG changes the context, not the weights; facts go in retrieval, behavior goes in weights.
- Part 2's standing questions: what level of openness is right, which numbers deserve trust (contamination, Goodhart, comparability, relevance), accuracy vs. reliability vs. verifiability, whether reasoning traces are faithful, and whether you demand checkable artifacts over transcripts.
