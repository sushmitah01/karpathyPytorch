# PyTorch Notes: makemore Part 2 (MLP)

*Notes on makemore_part2_mlp.ipynb, in notebook order, in simple words. Each topic or function has a short "what" and "why".*

## The Big Picture

In Part 1 the model looked at **1 previous character**. That is too little. Here we look at the **last 3 characters** (`block_size = 3`) to predict the next one.

To do this we build a small neural network called an **MLP** (Multi-Layer Perceptron):

```
3 previous characters
   -> embedding lookup (each character becomes a small vector)
   -> join the 3 vectors into one long vector
   -> hidden layer (matrix multiply + bias + tanh)
   -> output layer (matrix multiply + bias) = logits
   -> softmax + loss
```

---

## Part A: Key Concepts

**Context length (`block_size`)**
How many previous characters the model sees. With `block_size = 3`, to predict the 4th letter it looks at the 3 letters before it. A longer context gives better predictions but needs more parameters.

**Embedding**
Instead of one-hot vectors, each character gets a small list of numbers (for example 2 or 10 numbers) that the model **learns**. Characters that behave alike end up with similar numbers. Think of it as a "personality card" for every letter.

**Embedding matrix `C`**
A table with one row per character (27 rows) and one column per embedding number. Looking up character 5 means taking row 5 of `C`.

**Hidden layer**
A middle layer between input and output. It mixes the information from the 3 characters, and `tanh` lets it learn non-linear patterns.

**Weights (`W1`, `W2`) and biases (`b1`, `b2`)**
Weights decide how strongly each input affects each output. A bias is a number added at the end that shifts the result, so the neuron can fire even when inputs are zero.

**Hyperparameters**
Settings you choose by hand, not learned by the model: `block_size`, embedding size (2 then 10), hidden layer size (100 then 200), learning rate, number of steps.

**Parameters**
All numbers the model learns: `C`, `W1`, `b1`, `W2`, `b2`. In the notebook the final model has about 11,000 parameters (computed with `nelement`).

**Minibatch**
Instead of using the whole dataset at every step, we use a small random group (32 examples). Each step is much faster, and the gradient is a good-enough estimate. The loss looks noisier but training is far quicker.

**Learning rate and learning rate decay**
The learning rate is the step size of gradient descent. The notebook finds a good value by trying many (see `linspace`), uses `0.1` for the first 100,000 steps, then drops to `0.01` so the model can settle into a better spot.

**Train / dev / test split (80% / 10% / 10%)**
- **Train:** used to learn the weights.
- **Dev (validation):** used to tune hyperparameters, like embedding size.
- **Test:** used rarely, at the very end, to report the true quality.

Why: a model can memorize the training data (**overfitting**). Checking on data it has not trained on shows whether it truly learned.

**Overfitting**
When train loss is much lower than dev loss. The model memorized examples instead of learning patterns. More parameters make this more likely.

**Cross entropy**
The loss for classification. It is the same negative log likelihood from Part 1, just computed in one function.

---

## Part B: Building the Dataset

**`random.seed(42)` and `random.shuffle(words)`**
Shuffles the list of names in place with a fixed seed. Shuffling makes sure the train, dev and test parts have a similar mix of names. The seed keeps the split the same on every run.

**`int(0.8 * len(words))`**
Finds the index where the first 80% ends. Used as `words[:n1]` for train, `words[n1:n2]` for dev and `words[n2:]` for test. The split is done on words, not on rows, so the same name is never in two splits.

**`context = [0] * block_size`**
A list of 3 zeros. Index 0 is the `.` symbol, so the start of every name looks like `...`.

**`context = context[1:] + [ix]`**
Slides the window: drops the oldest character and adds the new one. For "emma" the pairs are `... -> e`, `..e -> m`, `.em -> m`, `emm -> a`, `mma -> .`.

**`torch.tensor(X)`**
Turns the Python lists into tensors. `X` has shape `(number of examples, 3)` and `Y` has shape `(number of examples,)`. Both hold integers (`int64`).

**`X.shape, X.dtype`**
Quick check of the size and type. In this dataset there are about 228,000 examples from the 32,000 names.

---

## Part C: Embeddings

**`torch.randn((27, 2))`**
Creates `C` with random numbers (normal distribution). 27 characters, 2 numbers each at first. Training will change them into useful values.

**`C[X]` (indexing with a tensor)**
Looks up rows of `C` for every number in `X`. If `X` is `(32, 3)`, then `C[X]` is `(32, 3, 2)`: for each of 32 examples, 3 characters, each with 2 numbers. This one line replaces the one-hot and matrix multiply from Part 1, and it is the same result but much faster.

**`C[5]` vs one-hot**
`one_hot(5) @ C` gives row 5 of `C`. Direct indexing is the shortcut for it.

---

## Part D: Hidden Layer

**`torch.randn((6, 100))` for `W1`**
Weights of the hidden layer. 6 inputs (3 characters x 2 numbers) and 100 neurons. Later it becomes `(30, 200)` because the embedding grows to 10 numbers (3 x 10 = 30).

**`torch.randn(100)` for `b1`**
One bias per hidden neuron.

**`emb.view(-1, 6)`**
Reshapes `(32, 3, 2)` into `(32, 6)` so that the 3 embeddings of an example sit side by side in one row. `-1` means "figure this size out for me". `view` does not copy data, it only changes how the same memory is read, which is why it is fast and memory-efficient.

**`@` and `+ b1`**
`emb.view(-1, 6) @ W1` gives `(32, 100)`. Adding `b1` of shape `(100,)` works through **broadcasting**: the same bias row is added to every example.

**`torch.tanh(...)`**
Squashes each value to between -1 and 1. This is the non-linearity that gives the hidden layer its power. The result `h` has shape `(32, 100)` and each value is the "activation" of one neuron.

**`h.shape`**
Used to check that shapes line up before the next layer.

> **About `torch.cat` and `torch.unbind`:** these two do not appear in the cells of this file, but they are the lecture's "manual" way to do the same job as `view`. `torch.unbind(emb, 1)` splits `(32, 3, 2)` into 3 tensors of `(32, 2)`, and `torch.cat(..., 1)` glues them together into `(32, 6)`. It works but creates a new tensor in memory, so `view` is preferred.

---

## Part E: Output Layer and Loss

**`W2 = torch.randn((100, 27))`, `b2 = torch.randn(27)`**
Output layer: from 100 hidden neurons to 27 scores, one per possible next character.

**`logits = h @ W2 + b2`**
Raw scores of shape `(32, 27)`. Bigger score means the model thinks that character is more likely.

**`logits.exp()` then `counts / counts.sum(1, keepdims=True)`**
Manual **softmax**. `exp` makes everything positive, dividing by the row sum makes each row add to 1, so each row is a set of probabilities.

**`prob[torch.arange(32), Y].log().mean()` with a minus sign**
Picks the probability given to the correct next character in each example, takes the log, averages it and negates. This is the negative log likelihood loss. Here `32` is hardcoded because the first test uses only 32 examples.

### `F.cross_entropy(logits, Y)` (the better way)

Replaces the whole manual block above (exp, normalize, pick, log, mean) with a single call. You pass the **raw logits** and the correct class indices.

Why it is better:
1. **Less memory and faster.** It does not create the intermediate `counts` and `prob` tensors, and PyTorch fuses the steps into optimized code.
2. **Cleaner backward pass.** The gradient has a simple, efficient formula.
3. **Numerically safe.** If logits are very large, `exp()` can overflow to `inf` and give `nan`. PyTorch subtracts the largest logit first (this does not change the result), so it never overflows.

Do **not** apply softmax before `cross_entropy`. It does it inside.

**`F.softmax(logits, dim=1)`**
Turns logits into probabilities. Used when **sampling**, where we actually need the probabilities, not the loss. `dim=1` means "normalize across each row".

---

## Part F: Setting Up for Training

**`torch.Generator().manual_seed(2147483647)`**
A random number generator with a fixed seed. Passing `generator=g` to `randn` makes the starting weights the same on every run, so results can be compared.

**`parameters = [C, W1, b1, W2, b2]`**
Puts all learnable tensors in one list, so loops can zero gradients and update every one without repeating code.

**`sum(p.nelement() for p in parameters)`**
`nelement()` returns how many numbers are inside a tensor. Summing it over all parameters gives the model size.

**`p.requires_grad = True`**
Tells PyTorch to track gradients for each parameter. Without it `loss.backward()` fails. It is set in a loop over `parameters`.

---

## Part G: Finding the Learning Rate

**`torch.linspace(-3, 0, 1000)`**
Makes 1000 evenly spaced numbers from -3 to 0.

**`lrs = 10**lre`**
Turns them into learning rates from `0.001` to `1`. Spacing the **exponent** evenly (instead of the rate) tests small and large rates fairly.

**The idea**
Train for 1000 steps, using the next learning rate each step, and record the loss. Plot loss against the learning rate. The best rate is in the "valley" where the loss falls fastest, before it blows up. Here that was around `0.1`. The tracking lists (`lri`, `lossi`, `stepi`) store these values for plotting.

---

## Part H: The Training Loop

```python
for i in range(200000):
    ix = torch.randint(0, Xtr.shape[0], (32,))   # minibatch
    emb = C[Xtr[ix]]                              # (32, 3, 10)
    h = torch.tanh(emb.view(-1, 30) @ W1 + b1)    # (32, 200)
    logits = h @ W2 + b2                          # (32, 27)
    loss = F.cross_entropy(logits, Ytr[ix])

    for p in parameters: p.grad = None
    loss.backward()

    lr = 0.1 if i < 100000 else 0.01
    for p in parameters: p.data += -lr * p.grad
```

**`torch.randint(0, Xtr.shape[0], (32,))`**
Picks 32 random row numbers from the training set. Using them as `Xtr[ix]` and `Ytr[ix]` gives a random minibatch.

**`C[Xtr[ix]]`**
Looks up embeddings only for the 32 chosen examples.

**`emb.view(-1, 30)`**
Flattens 3 characters x 10 numbers into 30 numbers per example.

**`p.grad = None`**
Clears old gradients before each backward pass, because PyTorch adds new gradients to old ones.

**`loss.backward()`**
Computes the gradient of the loss for every parameter.

**`p.data += -lr * p.grad`**
Gradient descent: moves each parameter a small step in the direction that lowers the loss.

**`loss.log10().item()`**
`.item()` converts the loss tensor to a normal number for storing. `log10` is used when plotting so the curve is easier to read, because the loss spans a wide range.

**`plt.plot(stepi, lossi)`**
Draws the loss curve. It looks thick and jagged because each point comes from a small minibatch. It should go down over time.

---

## Part I: Evaluating the Model

**Loss on the whole train set**
`C[Xtr]` and `F.cross_entropy(logits, Ytr)` with **all** examples, not a minibatch, give the true training loss.

**Loss on the dev set**
Same code with `Xdev` and `Ydev`. If dev loss is close to train loss, the model is not overfitting much. If dev is much higher, it is.

**Why no `backward()` here?**
We only want to measure, not learn. (For bigger models you would wrap this in `with torch.no_grad():` to save memory.)

**Underfitting vs overfitting**
If train loss and dev loss are both high and similar, the model is too small (**underfitting**), so make it bigger. If train is low and dev is higher, it is overfitting, so use more data or a smaller model.

---

## Part J: Visualizing the Embeddings

```python
plt.figure(figsize=(8,8))
plt.scatter(C[:,0].data, C[:,1].data, s=200)
for i in range(C.shape[0]):
    plt.text(C[i,0].item(), C[i,1].item(), itos[i], ha="center", va="center", color='white')
plt.grid('minor')
```

**`plt.scatter(x, y, s=200)`**
Draws a dot for each point. `s` is the dot size.

**`C[:,0]` and `C[:,1]`**
Takes column 0 and column 1 of every row: the first two embedding numbers of all 27 characters. This only gives a flat 2D picture of a vector that may have more numbers.

**`.data`**
Gives the tensor without gradient tracking, so matplotlib can plot it.

**`plt.text(...)`**
Writes the character on its dot. In a trained model, vowels tend to cluster together and the `.` symbol sits far away, which shows the model discovered structure by itself.

---

## Part K: Sampling New Names

**`torch.Generator().manual_seed(2147483647 + 10)`**
A different seed so we get different samples, but still repeatable.

**`C[torch.tensor([context])]`**
Wraps the context in a list so it becomes a tensor of shape `(1, block_size)`, and the lookup returns `(1, 3, 10)`: a batch with one example.

**`emb.view(1, -1)`**
Flattens to `(1, 30)`. `-1` lets PyTorch work out the size.

**`F.softmax(logits, dim=1)`**
Converts the 27 logits to probabilities.

**`torch.multinomial(probs, num_samples=1, generator=g).item()`**
Randomly picks one next character using those probabilities. `.item()` turns it into a plain integer.

**`context = context[1:] + [ix]`**
Slides the window so the new character becomes part of the next prediction.

**`if ix == 0: break`**
Stops when the model produces the end symbol `.`.

**`''.join(itos[i] for i in out)`**
Turns the list of indices back into a readable name.

The generated names look much more name-like than Part 1 because the model sees 3 characters of history.

---

## Shape Cheat Sheet

| Step | Shape |
|------|-------|
| `X` (inputs) | `(N, 3)` |
| `C[X]` embeddings | `(N, 3, 10)` |
| `emb.view(-1, 30)` | `(N, 30)` |
| `W1`, `b1` | `(30, 200)`, `(200,)` |
| `h` after tanh | `(N, 200)` |
| `W2`, `b2` | `(200, 27)`, `(27,)` |
| `logits` | `(N, 27)` |
| `Y` (targets) | `(N,)` |

`N` is 32 during minibatch training.

## Quick Function Summary

| Function | One-line purpose |
|----------|------------------|
| `random.shuffle` | Shuffle the names before splitting |
| `torch.tensor` | Convert lists to tensors |
| `torch.randn` | Random starting weights |
| `C[X]` | Embedding lookup by indexing |
| `.view(-1, n)` | Reshape without copying |
| `torch.tanh` | Non-linearity for the hidden layer |
| `F.cross_entropy` | Loss from logits, fast and numerically safe |
| `F.softmax` | Logits to probabilities (for sampling) |
| `torch.randint` | Random minibatch indices |
| `torch.linspace` | Evenly spaced numbers for the learning rate search |
| `.nelement()` | Count numbers in a tensor |
| `requires_grad = True` | Track gradients |
| `loss.backward()` | Compute gradients |
| `torch.multinomial` | Randomly pick the next character |
| `.item()` | Tensor value to Python number |
| `torch.cat` / `torch.unbind` | Manual way to join embeddings (`view` is better) |
