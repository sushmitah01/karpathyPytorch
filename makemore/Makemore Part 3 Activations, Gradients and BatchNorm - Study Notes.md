# Makemore Part 3: Activations, Gradients and BatchNorm - Study Notes

Notes on the `makemore_3` notebook (character-level name generator, MLP + Batch Normalization). Covers the theory, what each section of the notebook does, and a complete reference of every PyTorch function used.

## 1. Big picture

The notebook builds a **character-level language model**: given the previous 3 characters, predict the next one. Trained on 32,033 names, it learns to generate new name-like strings.

The real lesson is not the model itself but **how to keep a neural network healthy while it trains**:

- Start with a sensible initial loss.
- Keep activations from saturating.
- Keep gradients at a similar scale across layers.
- Use **Batch Normalization** to make training robust to the initialization scale.
- Use diagnostics (histograms, update-to-data ratios) to verify the network is learning properly.

The notebook has two parts: (A) a 1-hidden-layer MLP with BatchNorm written by hand, and (B) a deeper 6-layer network built from small reusable classes (`Linear`, `BatchNorm1d`, `Tanh`) that mimic `torch.nn`.

## 2. Data pipeline

### Vocabulary

- `chars = sorted(list(set(''.join(words))))` collects the 26 unique letters.
- `stoi` maps each character to an integer (`a→1 ... z→26`) and `'.'→0`. `itos` is the reverse mapping.
- `.` is a special token marking both the **start and end** of a name. `vocab_size = 27`.

### Context window (`block_size = 3`)

For the name `emma`, the model sees 3 characters and predicts the next:

- `...` → `e`
- `..e` → `m`
- `.em` → `m`
- `emm` → `a`
- `mma` → `.`

The window slides by `context = context[1:] + [ix]` (drop oldest, append newest).

### Dataset shapes

- `X` has shape `(N, 3)`: integer character indices (the inputs).
- `Y` has shape `(N,)`: the target next-character index.
- Correct sizes: train `[182625, 3]`, dev `[22655, 3]`, test `[22866, 3]`.

### Train / dev / test split (80 / 10 / 10)

- **Train**: used to learn weights.
- **Dev (validation)**: used to make decisions (architecture, learning rate). Because you tune against it, it slowly becomes "seen" by your choices.
- **Test**: touched rarely, for a final honest estimate.
- Words are shuffled first (`random.shuffle` with a fixed seed) so the splits are not biased by the file's ordering.
- **Common bug:** if `torch.tensor(X)` / `return` are indented inside the `for w in words` loop, the function returns after the first word, giving a dataset of \~7 examples. The model then memorizes one name. Always check the printed shapes.

## 3. The model (Part A: MLP with manual BatchNorm)

**Pipeline:**

`3 chars → embedding lookup (C) → concatenate → Linear (W1) → BatchNorm → tanh → Linear (W2) → logits → softmax/cross-entropy`

### Embeddings

- `C` is a `(27, 10)` matrix: every character has a learned 10-dimensional vector.
- `C[Xb]` looks up rows. A `(32, 3)` index tensor produces a `(32, 3, 10)` tensor.
- Indexing is mathematically equivalent to multiplying a one-hot vector by `C`, but far cheaper.
- `.view(32, -1)` flattens each example's 3 embeddings into one 30-number vector.

### Shapes through the network (batch of 32)

- `Xb`: (32, 3)
- `emb`: (32, 3, 10)
- `embcat`: (32, 30)
- `W1`: (30, 200), so `hpreact`: (32, 200)
- `bnmeani`, `bnstdi`: (1, 200)
- `h`: (32, 200)
- `W2`: (200, 27), so `logits`: (32, 27)

### Parameter count: 12,097

- `C`: 27 × 10 = 270
- `W1`: 30 × 200 = 6,000
- `W2`: 200 × 27 = 5,400
- `b2`: 27
- `bngain`: 200
- `bnbias`: 200

The running mean/std are **not** parameters (no gradients).

## 4. Training loop theory

Each step does:

1. **Sample a minibatch** of 32 random examples (stochastic gradient descent). A minibatch gives a noisy but cheap estimate of the true gradient.
2. **Forward pass**: compute predictions and the loss.
3. **Zero gradients**: `p.grad = None`. PyTorch *accumulates* gradients, so old ones must be cleared.
4. **Backward pass**: `loss.backward()` computes the gradient of the loss with respect to every parameter (backpropagation, via the chain rule).
5. **Update**: `p.data += -lr * p.grad` (step against the gradient).

**Learning rate decay:** `lr = 0.1` for the first half, then `0.01`. A large rate makes fast early progress; a small rate lets the model settle into a better minimum.

**Loss tracking:** the notebook stores `loss.log10()` because on a log scale the curve is easier to read.

### Cross-entropy loss

Given logits, softmax turns them into probabilities: `p_i = exp(z_i) / sum_j exp(z_j)`. The loss is `-log(p_correct)`, averaged over the batch. It is low when the model gives high probability to the true next character.

`F.cross_entropy` is preferred over writing this by hand because it is **numerically stable** (internally subtracts the max logit before exponentiating), fused (faster), and has a simple gradient: `softmax(logits) - one_hot(target)`.

## 5. Initialization theory

### Initial loss should be about 3.29

With 27 classes and no knowledge, the best guess is uniform: `-ln(1/27) = ln(27) ≈ 3.296`. If the first loss is much higher (e.g. 20+), the network is **confidently wrong** at initialization: logits are large and random, so softmax puts almost all probability on a wrong character. Training then wastes steps shrinking logits (the "hockey stick" loss curve).

**Fix:** make the output layer tiny at init (`W2 * 0.01`, `b2 * 0`; in the deep model, `layers[-1].gamma *= 0.1`).

### Tanh saturation

- `tanh` outputs values in (-1, 1). Its derivative is `1 - tanh(x)²`.
- If pre-activations are large, tanh outputs sit near ±1, the derivative is ≈ 0, and gradients **vanish**. A neuron saturated on every example is *dead* and never learns.
- If pre-activations are tiny, tanh acts almost linearly and the network loses its non-linear power.
- Goal: pre-activations with a moderate spread (roughly unit Gaussian).

### Kaiming (He) initialization

Each output is a sum of `fan_in` products `w·x`, so variances add: `Var(out) = fan_in · Var(w) · Var(x)`. Setting `Var(w) = 1/fan_in` (weights `randn / sqrt(fan_in)`) keeps the output variance equal to the input variance.

**Gain:** tanh squashes values and shrinks the spread layer after layer, so a gain compensates. Recommended gain for tanh is **5/3**. (ReLU: √2. Linear: 1.)

The notebook's log of results shows each fix helping: original → fix confidently-wrong softmax → fix saturated tanh → Kaiming init → add BatchNorm.

## 6. Batch Normalization

### The problem it solves

Activations in a deep network can drift to scales that saturate nonlinearities or blow up. Careful initialization helps, but it is fragile. BatchNorm **forces** the scale to be sensible at every layer, regardless of the initial weights.

### The algorithm (per neuron, over the batch)

1. Batch mean: `μ = mean(x)`
2. Batch variance: `σ² = var(x)`
3. Normalize: `x̂ = (x - μ) / sqrt(σ² + ε)`
4. Scale and shift: `y = γ · x̂ + β`

- `γ` (gain) and `β` (bias) are **learnable** parameters. They let the network undo the normalization if that is better (e.g. to allow some tanh saturation).
- `ε = 1e-5` prevents division by zero when variance is tiny.
- Statistics are computed **per neuron across the batch dimension** (`mean(0, keepdim=True)`).

### Placement

Typically `Linear → BatchNorm → nonlinearity`.

### Why the bias before BatchNorm is useless

A bias adds the same constant to a neuron for every example, shifting the batch mean by that constant. BatchNorm subtracts the mean, cancelling it exactly. `β` provides the shift instead. That is why the notebook uses `bias=False` in every `Linear` that feeds a BatchNorm.

### Training vs. inference

- **Training:** use the current batch's mean and variance.
- **Inference:** a single example has no meaningful batch statistics (variance of one sample is undefined), and predictions should not depend on other examples. So use **running estimates** collected during training.

**Running average (exponential moving average):**

`running = (1 - momentum) · running + momentum · batch_stat`

- Part A uses momentum 0.001 (averages over about 1000 batches, smooth).
- Part B (class) uses momentum 0.1 (PyTorch's default, adapts faster).
- Updated under `torch.no_grad()` so autograd does not build a graph through the bookkeeping.

**Alternative: calibration.** After training, pass the entire training set through once and compute the exact mean/std (`bnmean`, `bnstd`). The running average gives nearly the same result without the extra pass.

### Parameters vs. buffers

- **Parameters** (`gamma`, `beta`): trained by gradient descent.
- **Buffers** (`running_mean`, `running_var`): updated by the moving-average rule, never by gradients. In real PyTorch they are registered with `register_buffer`, saved in `state_dict`, but excluded from `parameters()`.

### Side effects and caveats

- Examples in a batch become **coupled** (each output depends on the whole batch). This acts as a mild regularizer but can cause subtle bugs.
- Fails at batch size 1 in training mode (NaN from variance).
- Forgetting to switch to eval mode (`training = False`) changes results.
- Forward activations become insensitive to weight scale, but **gradients are not**: scaling weights up by a factor makes their gradient smaller by that factor. So the learning rate still interacts with weight scale, which is why the update-to-data ratio is still monitored.
- `std` vs `var`: `torch.std`/`torch.var` use the unbiased (N-1) estimate by default.

## 7. Evaluation

- `@torch.no_grad()` on `split_loss` disables graph building (saves memory and time).
- A dictionary maps the split name to its `(X, Y)` pair.
- Part A uses the running statistics (`bnmean_running`, `bnstd_running`).
- Part B puts every layer in eval mode (`layer.training = False`) before measuring.

**Results in the notebook:**

- Part A (200k steps): train ≈ 2.067, val ≈ 2.106. The small gap between them means little overfitting.
- Part B printed train ≈ 2.40 / val ≈ 2.40 because the debug `break` stops training after about 1,000 steps. Remove it to train fully (then expect about 2.0 / 2.1).

## 8. "PyTorchifying": building reusable layers (Part B)

The classes follow the `torch.nn.Module` pattern.

### `Linear(fan_in, fan_out, bias=True)`

- Weights: `randn((fan_in, fan_out)) / sqrt(fan_in)` (Kaiming-style).
- Bias: zeros, or `None`.
- `__call__` computes `x @ weight (+ bias)` and stores `self.out`.
- `parameters()` returns the trainable tensors.

### `BatchNorm1d(dim, eps, momentum)`

- Parameters: `gamma = ones`, `beta = zeros`.
- Buffers: `running_mean = zeros`, `running_var = ones`.
- `training` flag switches between batch statistics and running statistics.
- Updates the running buffers only in training mode.

### `Tanh`

Wraps `torch.tanh`, stores `self.out`, has no parameters.

### The deep network

- Five hidden blocks of `[Linear(…, 100) → BatchNorm1d → Tanh]`, then `Linear(100, 27) → BatchNorm1d(27)` as the output layer.
- Total parameters: **47,024** (embedding 270 + weights 3,000 + 4 × 10,000 + 2,700, plus BatchNorm gamma/beta for each BN layer).
- Forward pass is just a loop: `for layer in layers: x = layer(x)`.
- `layers[-1].gamma *= 0.1` makes the output less confident at init (the BatchNorm-era equivalent of scaling down `W2`).
- `parameters = [C] + [p for layer in layers for p in layer.parameters()]` collects every trainable tensor with a nested list comprehension.

## 9. Diagnostics (checking network health)

These tools let you see problems instead of guessing.

### Activation histograms and saturation

- Plot the distribution of each tanh layer's output. Healthy: similar mean/std across layers, little saturation.
- Saturation = fraction of outputs with `|t| > 0.97`.
- In the notebook: std ≈ 0.65 and saturation ≈ 1.7% to 2.8% in all layers. That is healthy and consistent across depth.

### Gradient histograms

- Plot the gradient flowing into each tanh layer's output (needs `retain_grad()`).
- Healthy: similar scale across layers (here std ≈ 2e-3 in every layer). If the scale shrinks with depth: vanishing gradients; if it grows: exploding gradients.

### Weight gradient-to-data ratio

`grad.std() / weight.std()` for each weight matrix. Tells you how large the gradient is relative to the weight.

### Update-to-data ratio (the key one)

`log10( std(lr · grad) / std(weight) )`, tracked over training.

- Rule of thumb: about **-3** (each step changes a weight by about 0.1% of its size).
- Much higher (e.g. -1): learning rate too large, unstable.
- Much lower (e.g. -5): learning rate too small, slow learning.
- The notebook plots a black reference line at -3.

## 10. Sampling (generating names)

1. Start with context `[0, 0, 0]` (all start tokens).
2. Forward pass (layers in eval mode) to get logits.
3. `softmax` to get probabilities.
4. `torch.multinomial` samples one next character in proportion to its probability.
5. Slide the window, append the character, repeat.
6. Stop when the model samples `.` (index 0). Decode with `itos`.

**Why sample rather than take the argmax?** Argmax would produce the same name every time. Sampling gives variety while still favoring likely characters.

## 11. Notebook gotchas

- **`if i >= 1000: break` (marked `AFTER_DEBUG`)**: leftover debug line. Delete it to train all 200,000 steps.
- **Indentation bug in `build_dataset`**: dataset collapses to one word (see section 2).
- **`UserWarning: Converting a tensor with requires_grad=True to a scalar`**: harmless. It appears because the histogram print uses tensors that still track gradients. Use `.detach()` to silence it.
- **`retain_grad()` in the training loop** is only needed for diagnostics and slows training; remove it for real runs.
- **Re-running cells**: always re-run from the data cell onward after fixing a bug, since old tensors and trained weights are built from the old data.
- **`torch.manual_seed` and generators** make runs reproducible, but results can still differ slightly across PyTorch versions or hardware.

## 12. Complete PyTorch function reference

### Creating tensors

- **`torch.tensor(data)`**: builds a tensor from a Python list. Used to turn the lists `X`, `Y` into tensors. Integer lists become `int64`.
- **`torch.randn(shape, generator=g)`**: tensor of random numbers from a standard normal distribution (mean 0, std 1). Used to initialize weights.
- **`torch.randint(low, high, size, generator=g)`**: random integers in `[low, high)`. Used to pick minibatch indices.
- **`torch.ones(shape)`**: tensor of ones. Used for `gamma`, `bngain`, `running_var`.
- **`torch.zeros(shape)`**: tensor of zeros. Used for `beta`, `bnbias`, `running_mean`, bias vectors.
- **`torch.Generator()`**: a dedicated random number generator object. Passing it to random functions isolates their randomness.
- **`.manual_seed(n)`**: sets the generator's seed so random numbers are reproducible.

### Tensor properties and shape operations

- **`.shape`**: the tensor's dimensions, e.g. `torch.Size([32, 3, 10])`.
- **`.ndim`**: number of dimensions. Used to select 2-D weight matrices (`p.ndim == 2`).
- **`.nelement()`**: total number of elements. Summed over parameters to count them.
- **`.view(a, b, ...)`**: reshapes a tensor **without copying** (shares memory). `-1` means infer this dimension. Requires contiguous memory.
- **Indexing `T[idx]`**: advanced (integer-tensor) indexing. `C[Xb]` is the embedding lookup; `Xtr[ix]` selects a minibatch.
- **Slicing `[:-1]`**: standard Python-style slicing on tensors.
- **Broadcasting**: arithmetic between shapes like `(32, 200)` and `(1, 200)` automatically expands the smaller one. Used throughout BatchNorm.

### Math and reductions

- **`@` (matrix multiplication)**: `(a, b) @ (b, c) → (a, c)`. The core of every linear layer.
- **`.mean(dim, keepdim=True)`**: average along a dimension. `dim=0` averages over the batch, giving one value per neuron. `keepdim=True` keeps the reduced dimension as size 1 so broadcasting works.
- **`.std(dim, keepdim=True)`**: standard deviation along a dimension (unbiased, N-1, by default).
- **`.var(dim, keepdim=True)`**: variance along a dimension (unbiased by default).
- **`torch.sqrt(x)`**: elementwise square root. Used in `sqrt(var + eps)`.
- **`torch.tanh(x)`**: elementwise hyperbolic tangent, squashes to (-1, 1). The nonlinearity.
- **`.abs()`**: elementwise absolute value. Used to find saturated activations (`|t| > 0.97`).
- **`.log10()`**: elementwise base-10 logarithm. Used for loss and update-ratio plots.
- **Comparison (`>`)**: elementwise comparison, returns a boolean tensor.
- **`.float()`**: converts dtype to float. Turns booleans into 0.0/1.0 so `.mean()` gives a percentage.
- **In-place ops (`*=`, `+=`)**: modify the tensor directly, e.g. `layer.weight *= 1.0`, `gamma *= 0.1`.

### Neural network functions (`torch.nn.functional`, imported as `F`)

- **`F.cross_entropy(logits, targets)`**: softmax + negative log-likelihood, averaged over the batch. Takes raw logits and integer class indices. Numerically stable and efficient.
- **`F.softmax(logits, dim=1)`**: converts logits to probabilities summing to 1 along `dim`. Used in sampling.

### Autograd (automatic differentiation)

- **`requires_grad = True`**: tells PyTorch to record operations on this tensor so gradients can be computed.
- **`loss.backward()`**: runs backpropagation, filling `.grad` on every tensor that requires gradients.
- **`.grad`**: the stored gradient of the loss with respect to that tensor.
- **`p.grad = None`**: clears the gradient (gradients accumulate otherwise).
- **`.data`**: the raw values of a tensor, detached from autograd. Used for the manual update `p.data += -lr * p.grad`.
- **`torch.no_grad()`**: turns off gradient tracking. Used as a **context manager** (`with torch.no_grad():`) for BatchNorm running updates and calibration, and as a **decorator** (`@torch.no_grad()`) on `split_loss`.
- **`.retain_grad()`**: normally gradients of intermediate (non-leaf) tensors are discarded to save memory. This keeps them so they can be inspected.
- **`.detach()`**: returns a tensor sharing data but cut from the computation graph. Used before plotting.
- **`.item()`**: converts a single-element tensor into a Python number.

### Sampling and statistics utilities

- **`torch.multinomial(probs, num_samples=1, generator=g)`**: samples indices according to a probability distribution. Used to pick the next character.
- **`torch.histogram(t, density=True)`**: returns `(counts, bin_edges)`. With `density=True` the counts are normalized. Because there is one more edge than bins, plots use `hx[:-1]`.
- **`isinstance(layer, Linear)`** (Python built-in): checks a layer's type, to apply gain only to `Linear` layers.

### Matplotlib (plotting)

- **`plt.figure(figsize=(w, h))`**: creates a figure of a given size.
- **`plt.plot(x, y)`**: draws a line plot.
- **`plt.legend(labels)`**: adds a legend.
- **`plt.title(text)`**: sets the title.

## 13. Python concepts used in the notebook

- **`set`, `sorted`, `list`**: unique characters → sorted list.
- **`enumerate`**: gives `(index, item)` pairs when building `stoi`.
- **Dictionary comprehension**: `{s: i+1 for i, s in enumerate(chars)}` and the reversed `{i: s for s, i in stoi.items()}`.
- **List slicing**: `context[1:] + [ix]` slides the window.
- **List comprehension (nested)**: `[p for layer in layers for p in layer.parameters()]`.
- **Classes and `__call__`**: makes an object callable like a function (`layer(x)`), the same idea as `nn.Module.forward`.
- **Decorators**: `@torch.no_grad()` wraps a function so it runs with gradients disabled.
- **`random.seed` / `random.shuffle`**: reproducible shuffling of the word list.
- **f-strings**: formatted printing, e.g. `f'{i:7d}/{max_steps:7d}: {loss.item():.4f}'`.

## 14. Formula cheat sheet

- Softmax: `p_i = exp(z_i) / Σ_j exp(z_j)`
- Cross-entropy: `L = -(1/N) Σ log p_correct`
- Expected initial loss: `ln(vocab_size) = ln(27) ≈ 3.296`
- Kaiming init: `W = randn · gain / sqrt(fan_in)` (tanh gain = 5/3)
- tanh derivative: `1 - tanh(x)²`
- BatchNorm: `y = γ · (x - μ_B) / sqrt(σ²_B + ε) + β`
- Running average: `r ← (1 - m) · r + m · batch_stat`
- SGD update: `w ← w - lr · ∂L/∂w`
- Update-to-data ratio: `log10( std(lr · grad) / std(w) ) ≈ -3`
- Linear-layer backprop: if `c = b @ a` then `a.grad = bᵀ @ c.grad` and `b.grad = c.grad @ aᵀ`

## 15. Self-check questions

1. Why is the expected initial loss about 3.29, and what does a much larger value signal?
2. Why do we drop the bias before a BatchNorm layer?
3. Why do we need running statistics, and why update them under `torch.no_grad()`?
4. What is the difference between a parameter and a buffer?
5. What happens to gradients when tanh is saturated?
6. Why divide weights by `sqrt(fan_in)`, and why does tanh need a gain of 5/3?
7. Why does BatchNorm still leave the gradients dependent on weight scale?
8. What does an update-to-data ratio of about 1e-3 mean, and what if it is 1e-1?
9. Why sample with `multinomial` instead of `argmax`?
10. Why must you reset `p.grad` every step, and what changes if you forget?
