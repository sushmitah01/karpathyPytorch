# karpathyPytorch

My from-scratch implementations and notes while working through Andrej Karpathy's
[Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) series.

`notes.md` holds my own explanation with Andrej Karpathys explanation from video curated with calude ai for more apporachable, easy, tech friendly words, better structure of each concept to understand + with the summary of all pytorch functions used in each notebook

## Setup

```bash
python -m venv venv
source venv/bin/activate  # venv\Scripts\activate on Windows
pip install -r requirements.txt
jupyter lab
```

Download `names.txt` from Karpathy's makemore repo into `makemore/`.

For micrograd's graph visualizations you also need the Graphviz binary:
`sudo apt install graphviz` (Linux) or `brew install graphviz` (Mac).

## Resources

- [PyTorch internals (ezyang)](https://blog.ezyang.com/2019/05/pytorch-internals/): how tensors, storage and strides work
- Bengio et al. 2003, "A Neural Probabilistic Language Model" (the MLP in makemore)
- https://karpathy.github.io/2019/04/25/recipe/
