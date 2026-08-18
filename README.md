# Sierpinski Triangle — Parallel Chaos Game in PyTorch

A GPU implementation of the Sierpinski triangle, computed as the attractor of an
Iterated Function System (IFS) using the chaos game.

COMP3710 Pattern Analysis (The University of Queensland), Lab Demonstration 1, Part 3.

![Sierpinski triangle](sierpinski.png)

## The fractal

The Sierpinski triangle is the unique set made of three half-size copies of itself,
one at each corner of a triangle. As three maps of the plane:

```
f_k(v) = v/2 + corner_k/2,    k = 1, 2, 3
```

The chaos game draws it: take a point, repeatedly pick one of the three maps at
random and apply it. After roughly 20 iterations the point has settled onto the
attractor, and every point visited afterwards is part of the fractal.

## Parallelism

Rather than following a single point in a Python loop, this implementation advances
**one million independent orbits simultaneously** in a tensor of shape
`(1000000, 2)`:

- `torch.randint` picks a map for every point in one call,
- `c[k]` gathers the matching corner per point,
- `0.5*xs + 0.5*c[k]` applies a different map to all million points in a single
  vectorised expression on the GPU,
- `ns[py, px] = 1.0` writes the whole point cloud into the image at once.

The Python loop therefore runs 60 times — once per generation of the entire cloud —
rather than once per sample point. A serial chaos game would need 40,000,000
iterations to produce the same number of samples.

## Requirements

- Python 3.12
- PyTorch (CUDA build recommended; falls back to CPU automatically)
- NumPy, Matplotlib

## Running

Open `Lab_1_Part3.ipynb` in Jupyter and run all cells.
