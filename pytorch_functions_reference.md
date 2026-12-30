# 🔥 PyTorch Functions and Their Uses

> A clean reference of the PyTorch functions, tensor methods, modules, and utilities covered in the notes.
>
> Only the commonly used parameters are shown.

## 📚 Contents

1. [🧱 Creating Tensors](#s1) (8)
2. [🎲 Random Numbers](#s2) (9)
3. [📐 Shape and Indexing](#s3) (25)
4. [➗ Maths and Statistics](#s4) (18)
5. [🔄 Types, Devices, and Conversion](#s5) (10)
6. [📉 Gradients and Autograd](#s6) (9)
7. [🧠 Layers and Modules (`torch.nn`)](#s7) (13)
8. [⚡ Functional Operations (`torch.nn.functional`)](#s8) (7)
9. [⚙️ Model Methods and Parameters](#s9) (12)
10. [🚀 Initialization and Optimization](#s10) (7)
11. [💾 Data Loading, Saving, and Logging](#s11) (8)
12. [🏎️ Performance and Multi-GPU Training](#s12) (12)

---

<a id="s1"></a>

## 🧱 1. Creating Tensors

| Function / method | Common parameters | What it does |
| :--- | :--- | :--- |
| **`torch.tensor()`** | `data, dtype=None, device=None, requires_grad=False` | Creates a tensor from Python data such as lists or nested lists. The data determines the default dtype; use `dtype=` to choose one explicitly. |
| **`torch.Tensor`** | — | The tensor class itself. It is commonly used in type hints and with `isinstance()` to check whether an object is a tensor. |
| **`torch.zeros()`** | `*size, dtype=None, device=None` | Creates a tensor filled with zeros. |
| **`torch.ones()`** | `*size, dtype=None, device=None` | Creates a tensor filled with ones. |
| **`torch.zeros_like()`** | `input, dtype=None, device=None` | Creates a zero-filled tensor with the same shape, dtype, and device as another tensor. |
| **`torch.ones_like()`** | `input, dtype=None, device=None` | Creates a one-filled tensor with the same shape, dtype, and device as another tensor. |
| **`torch.arange()`** | `start=0, end, step=1` | Creates a sequence of values from a start value up to, but not including, an end value. Often used to create indices. |
| **`torch.linspace()`** | `start, end, steps` | Creates a specified number of evenly spaced values between two endpoints, including both endpoints. |

---

<a id="s2"></a>

## 🎲 2. Random Numbers

| Function / method | Common parameters | What it does |
| :--- | :--- | :--- |
| **`torch.manual_seed()`** | `seed` | Sets the random seed for PyTorch's global random number generator so that random operations can be reproducible. |
| **`torch.Generator`** | `device='cpu'` | Creates a separate random-number generator that can be passed to random functions without changing the global generator's state. |
| **`torch.cuda.manual_seed()`** | `seed` | Sets the random seed for the current CUDA GPU. |
| **`torch.cuda.manual_seed_all()`** | `seed` | Sets the random seed for all CUDA GPUs. |
| **`torch.rand()`** | `*size, generator=None, device=None` | Creates a tensor of random values sampled uniformly from the interval `[0, 1)`. |
| **`torch.randn()`** | `*size, generator=None, device=None` | Creates a tensor of random values sampled from a standard normal distribution (mean 0, standard deviation 1). |
| **`torch.randint()`** | `low=0, high, size` | Creates a tensor of random integers within a specified range. The upper bound is excluded. |
| **`torch.randperm()`** | `n, generator=None` | Generates a random permutation of integers from `0` to `n - 1`. Useful for shuffling indices. |
| **`torch.multinomial()`** | `input, num_samples, replacement=False` | Samples indices from a probability distribution. The probability values determine how likely each index is to be selected. |

---

<a id="s3"></a>

## 📐 3. Shape and Indexing

| Function / method | Common parameters | What it does |
| :--- | :--- | :--- |
| **`.shape`** | — | Returns the size of each dimension in a tensor. |
| **`.size()`** | `dim=None` | Another way to get the size of each tensor dimension. |
| **`.ndim`** | — | Returns the number of dimensions in a tensor. |
| **`.dim()`** | — | Another way to get the number of dimensions in a tensor. |
| **`.view()`** | `*shape` | Returns a tensor with a different shape while sharing the same underlying data. The requested shape must be compatible with the tensor's memory layout. |
| **`.contiguous()`** | — | Returns a tensor whose elements are stored in a contiguous block of memory. Often used after transposing a tensor before calling `.view()`. |
| **`.transpose()`** | `dim0, dim1` | Swaps two dimensions of a tensor. |
| **`.T`** | — | Returns the transpose of a tensor; primarily used for 2D tensors. |
| **`.t()`** | — | Returns the transpose of a 2D tensor. |
| **`.split()`** | `split_size, dim=0` | Splits a tensor into chunks along a specified dimension. |
| **`.squeeze()`** | `dim=None` | Removes dimensions whose size is 1. |
| **`.unsqueeze()`** | `dim` | Adds a dimension of size 1 at a specified position. |
| **`.expand()`** | `*sizes` | Expands a tensor to a larger compatible shape without copying the underlying data where possible. |
| **`.repeat()`** | `*repeats` | Repeats tensor data to create a larger tensor. Unlike `.expand()`, it copies data. |
| **`torch.cat()`** | `tensors, dim=0` | Concatenates tensors along an existing dimension. The other dimensions must have matching sizes. |
| **`torch.stack()`** | `tensors, dim=0` | Combines tensors by adding a new dimension. All input tensors must have the same shape. |
| **`torch.roll()`** | `input, shifts, dims=None` | Shifts tensor elements along a dimension. Values that move past one end wrap around to the other end. |
| **`torch.gather()` / `.gather()`** | `input, dim, index` | Selects values from a tensor using an index tensor along a specified dimension. |
| **`.masked_fill()`** | `mask, value` | Replaces tensor values at positions where a Boolean mask is `True`. |
| **`.clone()`** | — | Creates a copy of a tensor with independent storage. |
| **`.data_ptr()`** | — | Returns the memory address of the first element of the tensor's data. Can be used to check whether tensors share storage. |
| **`.tolist()`** | — | Converts a tensor into nested Python lists. |
| **`.item()`** | — | Converts a tensor containing exactly one element into a standard Python number. |
| **`.numel()`** | — | Returns the total number of elements in a tensor. |
| **`.nelement()`** | — | Another method for returning the total number of elements in a tensor. |

---

<a id="s4"></a>

## ➗ 4. Maths and Statistics

| Function / method | Common parameters | What it does |
| :--- | :--- | :--- |
| **`.sum()` / `torch.sum()`** | `dim=None, keepdim=False` | Adds tensor values. An optional dimension can be specified to sum along that dimension. |
| **`.mean()` / `torch.mean()`** | `dim=None, keepdim=False` | Calculates the average of tensor values, optionally along a specified dimension. |
| **`.std()`** | `dim=None, correction=1, keepdim=False` | Calculates the standard deviation of tensor values. |
| **`.var()`** | `dim=None, correction=1, keepdim=False` | Calculates the variance of tensor values. |
| **`.max()`** | `dim=None, keepdim=False` | Returns the maximum value. When a dimension is specified, it can also return the index of the maximum value. |
| **`torch.topk()`** | `input, k, dim=-1, largest=True` | Returns the largest or smallest `k` values and their indices along a specified dimension. |
| **`.argmin()`** | `dim=None, keepdim=False` | Returns the index of the smallest value. |
| **`.abs()`** | — | Returns the absolute value of each tensor element. |
| **`torch.sqrt()`** | `input` | Calculates the square root of each element. |
| **`torch.pow()`** | `input, exponent` | Raises tensor elements to a specified power. |
| **`.exp()`** | — | Calculates the exponential of each element (`e` raised to the element's power). |
| **`.log()`** | — | Calculates the natural logarithm of each element. |
| **`.log10()`** | — | Calculates the base-10 logarithm of each element. |
| **`.tanh()` / `torch.tanh()`** | — | Applies the hyperbolic tangent function, mapping values into the range `(-1, 1)`. |
| **`.relu()`** | — | Applies the ReLU activation function, replacing negative values with zero. |
| **`torch.all()`** | `input, dim=None, keepdim=False` | Returns whether all elements of a tensor, or all elements along a specified dimension, evaluate to `True`. |
| **`torch.allclose()`** | `input, other, rtol=1e-05, atol=1e-08` | Checks whether two tensors have values that are close within a specified tolerance. Useful when comparing floating-point results. |
| **`torch.histogram()`** | `input, bins, range=None` | Calculates the frequency distribution of tensor values across a set of bins. |

---

<a id="s5"></a>

## 🔄 5. Types, Devices, and Conversion

| Function / method | Common parameters | What it does |
| :--- | :--- | :--- |
| **`.float()`** | — | Converts a tensor to the default 32-bit floating-point type (`float32`). |
| **`.double()`** | — | Converts a tensor to 64-bit floating-point type (`float64`). |
| **`.type()`** | `dtype=None` | Converts a tensor to a specified PyTorch data type. |
| **`torch.long`** | — | The 64-bit integer data type (`int64`), commonly used for class labels and embedding indices. |
| **`torch.int32`** | — | The 32-bit integer data type. |
| **`torch.bfloat16`** | — | A 16-bit floating-point data type often used for faster and more memory-efficient computation on supported hardware. |
| **`.to()`** | `device or dtype` | Moves a tensor or model to a specified device, or converts it to a specified data type. |
| **`.device`** | — | Reports the device on which a tensor is stored, such as CPU or CUDA GPU. |
| **`torch.cuda.is_available()`** | — | Checks whether CUDA is available for using an NVIDIA GPU. |
| **`torch.backends.mps.is_available()`** | — | Checks whether Apple's Metal Performance Shaders (MPS) backend is available. |

---

<a id="s6"></a>

## 📉 6. Gradients and Autograd

| Function / method | Common parameters | What it does |
| :--- | :--- | :--- |
| **`.requires_grad`** | — | Indicates whether PyTorch should track operations on a tensor so that gradients can be calculated. |
| **`.requires_grad_()`** | `requires_grad=True` | Changes a tensor's gradient-tracking setting in place. |
| **`.backward()`** | `gradient=None, retain_graph=None` | Computes gradients by propagating derivatives backward from a scalar output, usually the loss. |
| **`.grad`** | — | Holds the gradient calculated for a tensor when gradient tracking is enabled. |
| **`.retain_grad()`** | — | Tells PyTorch to retain the gradient of a non-leaf tensor so it can be inspected after backpropagation. |
| **`.data`** | — | Provides access to a tensor's underlying data without normal autograd tracking. Direct use can bypass autograd safety checks. |
| **`.detach()`** | — | Returns a tensor detached from the current computation graph. Operations on the detached tensor are not tracked by that graph. |
| **`torch.no_grad()`** | — | Context manager or decorator that disables gradient calculation in a block of code, commonly used during evaluation. |
| **`torch.inference_mode()`** | — | Disables autograd-related tracking more comprehensively than `no_grad()` for inference, reducing overhead when gradients are not needed. |

---

<a id="s7"></a>

## 🧠 7. Layers and Modules (`torch.nn`)

| Function / class | Common parameters | What it does |
| :--- | :--- | :--- |
| **`nn.Module`** | — | Base class for neural-network models and layers. Custom models inherit from it and define their computation in `forward()`. |
| **`nn.Parameter`** | `data, requires_grad=True` | A tensor that is automatically registered as a trainable parameter when assigned as an attribute of an `nn.Module`. |
| **`nn.Linear`** | `in_features, out_features, bias=True` | Applies a linear transformation to the input: `y = xWᵀ + b`, where the bias is optional. |
| **`nn.Embedding`** | `num_embeddings, embedding_dim` | Provides a trainable lookup table that converts integer indices, such as token IDs, into dense vectors. |
| **`nn.LayerNorm`** | `normalized_shape, eps=1e-05` | Normalizes features within each input example or token over the specified normalized dimensions. |
| **`nn.Dropout`** | `p=0.5` | Randomly sets a proportion of input elements to zero during training to help reduce overfitting. It is disabled in evaluation mode. |
| **`nn.ReLU`** | — | ReLU activation layer; replaces negative input values with zero. |
| **`nn.Tanh`** | — | Tanh activation layer; maps values into the range `(-1, 1)`. |
| **`nn.GELU`** | `approximate='none'` | GELU activation layer, a smooth activation function commonly used in Transformer models such as GPT-2. |
| **`nn.Sequential`** | `*modules` | Stores layers in sequence and passes the output of each layer to the next layer. |
| **`nn.ModuleList`** | `modules=None` | Stores a list of modules while registering them so PyTorch can track their parameters. |
| **`nn.ModuleDict`** | `modules=None` | Stores modules in a dictionary while registering them so PyTorch can track their parameters. |
| **`nn.MultiheadAttention`** | `embed_dim, num_heads, dropout=0.0, batch_first=False` | PyTorch's built-in multi-head attention module. |

---

<a id="s8"></a>

## ⚡ 8. Functional Operations (`torch.nn.functional`)

Usually imported as `import torch.nn.functional as F`.

| Function | Common parameters | What it does |
| :--- | :--- | :--- |
| **`F.softmax()` / `torch.softmax()`** | `input, dim` | Converts scores or logits into normalized probabilities along a specified dimension. |
| **`F.cross_entropy()`** | `input, target, ignore_index=-100` | Calculates cross-entropy loss from raw logits and target class indices. It combines the log-softmax and negative log-likelihood operations. |
| **`F.one_hot()`** | `tensor, num_classes=-1` | Converts integer class indices into one-hot encoded vectors. |
| **`F.tanh()` / `torch.tanh()`** | `input` | Applies the tanh activation function, mapping values into `(-1, 1)`. |
| **`F.sigmoid()` / `torch.sigmoid()`** | `input` | Applies the sigmoid function, mapping values into `(0, 1)`. |
| **`F.scaled_dot_product_attention()`** | `query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False` | Computes scaled dot-product attention from query, key, and value tensors. It can apply causal masking when `is_causal=True`. |
| **`F.mse_loss()`** | `input, target, reduction='mean'` | Calculates mean squared error between predictions and target values. Commonly used for regression. |

---

<a id="s9"></a>

## ⚙️ 9. Model Methods and Parameters

| Function / method | Common parameters | What it does |
| :--- | :--- | :--- |
| **`.parameters()`** | — | Returns the trainable parameters of a model. Commonly passed to an optimizer. |
| **`.named_parameters()`** | — | Returns model parameters together with their names. Useful for inspecting parameter names and shapes. |
| **`.apply()`** | `fn` | Applies a supplied function recursively to every submodule in a model. Often used for custom initialization. |
| **`.register_buffer()`** | `name, tensor, persistent=True` | Registers a tensor as part of a module without treating it as a trainable parameter. Buffers are included in the state dictionary and move with the module across devices. |
| **`.train()`** | `mode=True` | Sets a model to training mode. This affects modules such as Dropout and BatchNorm. |
| **`.eval()`** | — | Sets a model to evaluation mode. This changes the behavior of modules such as Dropout and BatchNorm; it does not itself disable gradient tracking. |
| **`.training`** | — | Boolean attribute indicating whether a module is in training mode. |
| **`.state_dict()`** | — | Returns a dictionary containing a module's parameters and persistent buffers. Commonly used to save model weights. |
| **`.load_state_dict()`** | `state_dict, strict=True` | Loads parameters and buffers from a state dictionary into a model. |
| **`.copy_()`** | `src` | Copies values from another tensor into the current tensor in place. |
| **`.weight`** | — | Common attribute containing a layer's weight tensor. |
| **`.bias`** | — | Common attribute containing a layer's bias tensor, when the layer uses a bias. |

---

<a id="s10"></a>

## 🚀 10. Initialization and Optimization

| Function / method | Common parameters | What it does |
| :--- | :--- | :--- |
| **`torch.nn.init.normal_()`** | `tensor, mean=0.0, std=1.0` | Initializes a tensor with values sampled from a normal distribution. The trailing underscore means the operation is in place. |
| **`torch.nn.init.zeros_()`** | `tensor` | Fills a tensor with zeros in place. |
| **`torch.optim.AdamW`** | `params, lr=0.001, betas=(0.9, 0.999), weight_decay=0.01` | Creates an AdamW optimizer, which uses decoupled weight decay to update model parameters during training. |
| **`.zero_grad()`** | `set_to_none=True` | Clears or resets the gradients stored by an optimizer's parameters before another backward pass. |
| **`.step()`** | — | Performs an optimizer update using the gradients calculated during backpropagation. |
| **`.param_groups`** | — | Provides access to the optimizer's parameter groups and their settings, such as learning rate and weight decay. |
| **`torch.nn.utils.clip_grad_norm_()`** | `parameters, max_norm` | Clips the total norm of a model's gradients to a specified maximum value, helping prevent excessively large gradient updates. |

---

<a id="s11"></a>

## 💾 11. Data Loading, Saving, and Logging

| Function / class | Common parameters | What it does |
| :--- | :--- | :--- |
| **`torch.utils.data.Dataset`** | — | Base interface for representing a dataset. Custom datasets typically implement `__len__()` and `__getitem__()`. |
| **`torch.utils.data.DataLoader`** | `dataset, batch_size=1, shuffle=None, sampler=None, num_workers=0` | Loads data from a dataset in batches and can handle shuffling, sampling, and parallel data loading. |
| **`torch.utils.data.RandomSampler`** | `data_source, replacement=False, num_samples=None` | Samples dataset indices in a random order, with options such as sampling with replacement. |
| **`torch.save()`** | `obj, f` | Saves tensors, model state dictionaries, or other supported Python objects to a file. |
| **`torch.load()`** | `f, map_location=None, weights_only=True` | Loads an object previously saved with `torch.save()`. Only load files from trusted sources. |
| **`torch.utils.tensorboard.SummaryWriter`** | `log_dir=None` | Writes training information and metrics that can be viewed in TensorBoard. |
| **`.add_scalar()`** | `tag, scalar_value, global_step=None` | Logs a scalar value, such as training loss, against a step or iteration in TensorBoard. |
| **`.flush()`** | — | Forces pending TensorBoard log data to be written. |

---

<a id="s12"></a>

## 🏎️ 12. Performance and Multi-GPU Training

| Function / method | Common parameters | What it does |
| :--- | :--- | :--- |
| **`torch.autocast()`** | `device_type, dtype=None, enabled=True` | Automatically runs selected operations using an appropriate lower-precision data type to improve performance and reduce memory use on supported hardware. |
| **`torch.compile()`** | `model, mode=None` | Compiles and optimizes a PyTorch model or function to improve execution speed. The initial compilation can take extra time. |
| **`torch.set_float32_matmul_precision()`** | `precision` | Controls the internal precision used for float32 matrix multiplication, allowing a trade-off between speed and numerical accuracy. |
| **`torch.cuda.synchronize()`** | — | Waits for queued CUDA operations to finish. Useful for accurate GPU timing because CUDA operations are asynchronous. |
| **`torch.cuda.set_device()`** | `device` | Sets the current CUDA device for subsequent CUDA operations. |
| **`torch.distributed`** | — | Provides functionality for communication and coordination between processes, including processes running on multiple GPUs or machines. |
| **`torch.distributed.all_reduce()`** | `tensor, op=ReduceOp.SUM` | Combines tensor values across distributed processes using an operation such as sum or average, then makes the result available to the processes. |
| **`torch.distributed.init_process_group()`** | `backend, init_method=None, rank=-1, world_size=-1` | Initializes the distributed process group used for communication between processes. |
| **`torch.distributed.destroy_process_group()`** | — | Cleans up and destroys the distributed process group. |
| **`DistributedDataParallel` (`DDP`)** | `module, device_ids=None` | Wraps a model so it can train across multiple processes or GPUs while synchronizing gradients between them. |
| **`.no_sync()`** | — | In DistributedDataParallel, temporarily disables gradient synchronization during a forward/backward pass. Useful when accumulating gradients across multiple micro-batches. |
| **`.module`** | — | Provides access to the original model wrapped by `DistributedDataParallel`. |
