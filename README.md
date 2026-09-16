# karpathyPytorch

My from-scratch implementations and notes while working through Andrej Karpathy's
"Neural Networks: Zero to Hero" series. Goal: rebuild every concept from memory,
not just follow along.

## Structure

- `micrograd/` — tiny autograd engine + neural net built on top of it
- `makemore/` — character-level language model, built up in stages:
  - bigram model
  - MLP
  - batchnorm / activations & gradients deep dive
  - WaveNet-style architecture
- `gpt/` — GPT from scratch (attention, transformer blocks, training loop)
- `notes.md` — my own explanation of each concept, written *without* looking at
  the video or my own code, as a comprehension check

## Setup

```bash
python -m venv venv
source venv/bin/activate  # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

On Linux you may also need: `sudo apt install graphviz`
On Mac: `brew install graphviz`
(Needed only for micrograd's computational graph visualizations.)

## Rules I'm following

1. Watch once, no coding.
2. Close the video, rebuild from scratch, only peek when stuck.
3. Type every line — no copy-paste.
4. After finishing a lesson: break something on purpose, predict the outcome
   before running it.
5. Build a small extension/variation after each lesson before moving on
   (not just the exact thing from the video).
6. Weekly: rebuild the week's work from memory, no notes.
