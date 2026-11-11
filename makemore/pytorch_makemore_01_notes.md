# PyTorch Notes: makemore Bigram Model

*Every function used in makemore_01.ipynb, in notebook order, with a short reason for why it was used.*

## The Big Picture

The notebook builds a **character-level bigram model**: given one character, predict the next one. It does this twice: first by **counting** pairs in a table, then by training a tiny **neural network** that learns the same table with gradient descent.

## Key Concepts Introduced

**Language model**
A model that predicts what comes next in a sequence. Here the sequence is the characters of a name, and the model learns which letters usually follow which.

**Bigram**
A pair of two consecutive characters, like `(e, m)` in "emma". A bigram model looks only at the previous character to guess the next one, so it has very short memory.

**Start and end tokens**
Special symbols (`<s>`, `<e>`, later a single `.`) that mark where a name begins and ends. Without them the model could not learn first letters or when to stop.

**Encoding (stoi / itos)**
Mapping characters to integers and back. Models work with numbers, so text is converted to indices going in and to characters coming out.

**Counting model**
Count how often each pair appears, then turn counts into probabilities. It is simple, needs no training, and works as a baseline to compare the neural network against.

**Probability distribution**
A set of non-negative numbers that add up to 1. Each row of the model says how likely every next character is.

**Sampling**
Picking an outcome at random, weighted by its probability. Repeating this letter by letter generates new, name-like words.

**Model smoothing**
Adding a small count (here +1) to every pair so no probability is exactly 0. It avoids `log(0)` and lets the model handle pairs never seen in the data.

**Likelihood**
How probable the real data is under the model. A better model gives the training data a higher likelihood.

**Log likelihood and NLL**
Multiplying many small probabilities underflows, so we sum their logs instead. Negating gives the negative log likelihood (NLL), which is the loss: lower means a better model.

**Loss function**
One number that tells how wrong the model is. Training tries to push it down.

**One-hot encoding**
Represents a category as a vector with a single 1 and zeros elsewhere. It lets a network treat each letter as its own category, with no false ordering like "b is bigger than a".

**Logits**
The raw, unnormalized scores from the network. They can be negative or positive, and are read as log-counts.

**Softmax**
`exp` on the logits followed by dividing by the row sum. It converts any scores into positive values that sum to 1, i.e. probabilities.

**Neural network (here: one linear layer)**
Just a weight matrix `W` (27 x 27) that is multiplied with the input. Its weights are learned to reproduce the bigram probabilities.

**Weights and random initialization**
`W` starts with random numbers (`randn`), so the first predictions are poor and the loss is high. Training then improves them.

**Forward pass**
Running the input through the model to get predictions and the loss.

**Backpropagation and gradients**
Autograd works out how much each weight affects the loss. This sensitivity is the gradient, stored in `W.grad`.

**Gradient descent and learning rate**
Update each weight a little in the direction that lowers the loss: `W -= lr * grad`. The learning rate (`0.1`) sets the step size. Too big overshoots, too small is slow.

**Reproducibility (seed)**
A fixed random seed makes random numbers repeat, so results can be compared and shared.

**Key result**
After enough training steps, the neural network's loss approaches the loss of the counting model. Both learn the same bigram probabilities, one by counting and one by optimization.

## 1. Loading and Exploring Data (Python basics)

**`open(file).read().splitlines()`**
Reads the whole file as one string, then splits it into a list of lines. Result: one name per list item.

**`len(x)`, `min()`, `max()`**
`len` counts items. `min`/`max` with `(len(w) for w in words)` find the shortest and longest name. Used to get a feel for the data.

**`words[:10]` (slicing)**
Takes the first 10 items. A quick way to peek at data without printing everything.

## 2. Building Bigrams

**`list(w)`**
Turns a string into a list of characters: `"emma"` becomes `['e','m','m','a']`.

**`["<s>"] + list(w) + ["<e>"]`**
Adds start and end markers. This lets the model learn which letters begin a name and when a name ends.

**`zip(chs, chs[1:])`**
Pairs each item with the next one. This produces every consecutive character pair (a bigram) without index handling.

**`dict.get(key, 0)`**
Returns the current count, or 0 if the key is missing. Used as `b[bigram] = b.get(bigram, 0) + 1` to count pairs safely.

**`sorted(b.items())` and `sorted(..., key=lambda kv: -kv[1])`**
`.items()` gives (key, value) pairs. `key=lambda kv: -kv[1]` sorts by count, highest first, so you see the most common bigrams.

## 3. Characters to Numbers

**`set(''.join(words))`**
`''.join` merges all names into one string. `set` removes duplicates, giving the unique letters.

**`sorted(list(set(...)))`**
Gives the alphabet in a fixed order, so the same letter always gets the same number.

**`enumerate(chars)`**
Gives `(index, item)` pairs. Used to assign each letter a number.

**`stoi` and `itos` (dict comprehensions)**
`stoi` maps string to integer (`'a'` to 1). `itos` is the reverse (1 to `'a'`). Neural nets only understand numbers, so you need both directions: encode on input, decode on output.

**`"."` as index 0**
One special symbol replaces `<s>` and `<e>`. This gives 26 letters + 1 = 27 symbols, so the table is 27 x 27.

## 4. The Count Table with PyTorch

**`torch.zeros((27, 27), dtype=torch.int32)`**
Creates a 27 x 27 grid of zeros to hold bigram counts. `int32` is used because counts are whole numbers.

**`N[ix1, ix2] += 1`**
Tensor indexing: row = first character, column = second character. Each bigram adds 1 to its cell.

**`N[0]`**
Selects row 0: how often each letter follows the start symbol `.`.

**`.item()`**
Converts a one-value tensor into a normal Python number. Used for printing, for dictionary lookups such as `itos[ix]`, and for plain numbers in loops.

## 5. Visualizing (Matplotlib)

**`plt.imshow(N)`**
Shows the 2D tensor as a colored image. Darker cells mean larger counts.

**`plt.figure(figsize=(16,16))`**
Makes the figure bigger so all 27 x 27 labels fit.

**`cmap='Blues'`**
Color scheme for the heatmap.

**`plt.text(j, i, text, ha=..., va=...)`**
Writes text on the plot. Used to print the letter pair and its count inside every cell.

**`plt.axis('off')`**
Hides the axes, giving a cleaner picture.

## 6. Turning Counts into Probabilities

**`.float()`**
Converts integers to decimals. Division needs floats, otherwise you cannot get values like 0.07.

**`p / p.sum()`**
Divides each count by the total so the values add up to 1. That makes a valid probability distribution.

**`tensor.sum(dim, keepdims=True)`**
Sums along one dimension. `keepdims=True` keeps the shape (for example 27 x 1 instead of 27), so broadcasting divides each row correctly. For a bigram table, use `sum(1, keepdims=True)` so that each **row** (the distribution of the next letter) adds up to 1.

**`P = (N + 1).float()` (smoothing)**
Adds 1 to every count. This prevents zero probabilities, which would make `log(0)` equal to minus infinity. Then normalize with `P /= P.sum(1, keepdims=True)`.

**Broadcasting (`P / P.sum(...)`)**
PyTorch stretches a smaller tensor to match a bigger one when dividing. This allows row-wise normalization in a single line.

## 7. Sampling (Generating Names)

**`torch.Generator().manual_seed(2147483647)`**
Creates a random number generator with a fixed seed. Results are then reproducible: the same output on every run.

**`torch.rand(3, generator=g)`**
Creates 3 random numbers between 0 and 1. Used to make a test probability vector.

**`torch.multinomial(p, num_samples, replacement=True, generator=g)`**
Picks indices at random according to the probabilities in `p`. High-probability letters are picked more often. This is how the model chooses the next character.

**`while True: ... if ix == 0: break`**
Keeps generating letters until the end symbol `.` (index 0) is sampled. That means the name is finished.

## 8. Measuring Model Quality (Loss)

**`torch.log(prob)`**
Takes the log of a probability. Multiplying many probabilities gives tiny numbers, so we add logs instead.

**Log likelihood**
The sum of all log probabilities. A higher value means the model fits the data better.

**Negative log likelihood (NLL)**
It is `-log_likelihood`, so that *lower is better*. This is the loss function.

**Dividing by `n`**
The average NLL per bigram. It makes the loss comparable across datasets of different sizes.

## 9. Neural Network Version

**`torch.tensor(list)`**
Turns a Python list into a tensor. `xs` holds the input character indices and `ys` the target indices. Lowercase `tensor` infers the dtype from the data, while uppercase `Tensor` forces float32.

**`torch.randn((27, 27), generator=g)`**
Creates random numbers from a normal distribution (mean 0, std 1). These are the starting weights `W` of the network.

**`F.one_hot(xs, num_classes=27)`**
Turns an index into a vector of 27 values with a single 1. The network cannot use the integer 5 directly, because 5 is not "five times" a letter. A one-hot vector treats each letter as a separate category.

**`.float()` after one_hot**
`one_hot` returns integers, but matrix multiplication with float weights needs floats.

**`@` (matrix multiplication)**
`xenc @ W` has shape (5, 27) @ (27, 27) = (5, 27). With one-hot input it simply picks out one row of W for each example.

**`logits`**
The raw output of the network. It can be any number, positive or negative. Think of it as log-counts.

**`.exp()`**
Makes every value positive: `exp(logits)` acts like counts. It is the reverse of log.

**`counts / counts.sum(1, keepdims=True)`**
Normalizes each row to sum to 1. Together with `.exp()` this is called **softmax**, which turns logits into probabilities.

**`probs[torch.arange(5), ys]`**
`torch.arange(5)` creates `[0,1,2,3,4]`. Indexing with row numbers and target indices pulls out the probability the model gave to the *correct* next letter for each example. For any dataset size, use `torch.arange(len(ys))`.

**`.log().mean()` with a minus sign**
Takes the log of those probabilities, averages them, and negates the result. This is the average negative log likelihood, the loss to minimize.

**`torch.zeros(5)`**
Pre-allocates a tensor of 5 slots to store per-example loss values in the loop (`nlls[i] = nll`).

**`probs.shape`**
Shows the tensor dimensions. It is the quickest way to check that shapes match.

## 10. Training (Optimization)

**`requires_grad=True`**
Tells PyTorch to track every operation on `W` so it can compute gradients later. Without it, `backward()` raises an error. Always use the same variable name (`W`, not `w`) in the forward pass.

**`W.grad = None`**
Clears old gradients. PyTorch *adds* new gradients to old ones, so you reset before each backward pass.

**`loss.backward()`**
Backpropagation. It computes how much the loss changes with every weight and stores it in `W.grad`.

**`W.data += -0.1 * W.grad`**
Gradient descent step. Moves each weight a small step opposite to its gradient to reduce the loss. `0.1` is the learning rate. `.data` is used so the update itself is not tracked by autograd.

**`for k in range(200)`**
Repeats forward pass, backward pass and update 200 times. The loss should fall steadily as the network learns.

## Quick Training Recipe

1. **Forward pass:** one-hot, then `@ W`, then `exp`, then normalize, then loss.
2. **Zero gradients:** `W.grad = None`.
3. **Backward pass:** `loss.backward()`.
4. **Update:** `W.data += -lr * W.grad`.
