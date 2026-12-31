---
title: Why I’m building Tabgrad
description: A browser should be all you need to work with AI.
author: Isaac Pérez
date: "2026-11-11"
illustration: browser
---

I started Tabgrad because I wanted to work with AI without setting up Python and its dependencies on every computer I used.

That also meant being able to open the same page on another computer, or share a link so someone else could run it on their own device.

## Why a browser?

A page can load the tools it needs and do the calculations locally. The playground downloads Tabgrad and, for Python examples, Pyodide. You don’t have to install Python or manage packages on your computer.

The work runs on the visitor’s CPU, or their GPU when the browser and device support it. You still need to host the page and its files, but there’s no separate computation server to maintain or pay for. The [compatibility section](/changelog/0.3.0/#compatibility) explains the browser and GPU requirements.

## Starting with PyTorch

PyTorch is already part of how many people work with AI. I wanted to bring that way of writing code to the browser.

Here’s a short example you can run in the playground:

```python wrap
import torch

x = torch.tensor(
    [-1.0, 2.0],
    dtype=torch.float32,
    requires_grad=True,
)

loss = (x * x).sum()
loss.backward()

print(x.grad.tolist())
# [-2.0, 4.0]
```

<figure class="gradient-example">
  <figcaption>Input <var>x</var> → gradient <strong>2<var>x</var></strong></figcaption>
  <span>−1 → <strong>−2</strong></span>
  <span>2 → <strong>4</strong></span>
</figure>

<details class="disclosure post-experiment">
  <summary>What changes if you replace −1 with 1?</summary>
  <p>The loss stays at <strong>5</strong>. Squaring removes the sign, but the first gradient flips from <strong>−2</strong> to <strong>2</strong>. The second stays at <strong>4</strong>.</p>
</details>

[Try the sign change in Playground&nbsp;→](/playground/?example=first-gradient&language=python&device=cpu)

Run the original example first. Open **Gradient descent** and compare the two learning rates. Can you find a step where the inputs differ but the loss is the same?

In the playground, `import torch` uses Tabgrad’s implementation of the supported PyTorch operations. It doesn’t load the official PyTorch package. Pyodide runs Python, and Tabgrad handles the tensors and calculations. You can also use Tabgrad directly from JavaScript.

## What works today

With **Tabgrad 0.3.0**, you can run tensor calculations and compute gradients from Python or JavaScript. The [compatibility section](/changelog/0.3.0/#compatibility) lists the supported operations and limits.

To put an example on your own site, the [Get started guide](/start/) includes complete HTML examples for JavaScript and Python, with the setup code as well as the calculation.

## What’s next

The goal is to make the browser a place where people can work with AI, using the hardware they already have. I’d like that to include opening existing models and adapting smaller ones.

Loading pretrained models and fine-tuning are not supported yet.

If you try Tabgrad, I’d like to hear what you wanted to build and what got in your way. You can [get in touch](/contact/) or [open an issue on GitHub](https://github.com/isaacperez/tabgrad/issues).
