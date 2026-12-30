# PMPP in Mojo

My Mojo versions of the code figures in *Programming Massively Parallel Processors* (5th edition) by David Kirk, Wen-mei W. Hwu and Izzat El Hajj. The book teaches GPU programming with CUDA. Here the same kernels are written by hand in Mojo **1.3.0** with `max.gpu`, and run on an Apple GPU locally or an NVIDIA GPU on Google Colab.

- Reference: [Modular's PMPP examples](https://github.com/modular/modular/tree/main/max/kernels/examples/pmpp)

## Setup

```bash
pixi install            # creates the env from pixi.lock
pixi run version        # Mojo 1.3.0
```

The environment includes Mojo, MAX 26.8 and the `colab` command, for `osx-arm64` and `linux-64`.

## Run a figure

On this machine's GPU:

```bash
pixi run local ch02/vec_add.mojo
```

On an NVIDIA GPU through Colab (needs a Google account):

```bash
pixi run colab-up                      # start a T4 and install Mojo + MAX
pixi run colab-run ch02 vec_add.mojo   # upload the chapter folder, run one file
pixi run colab-status                  # active sessions and remaining compute units
pixi run colab-down                    # stop the machine when finished
```

`colab-up` takes another GPU as an argument, for example `pixi run colab-up L4` (paid).

Some figures need NVIDIA hardware. For example, `threadfence()` is not available on Apple GPUs, and Apple limits threadgroup (shared) memory to 32 KiB. Use Colab for those.

## Layout

```
pmpp/
├── pixi.toml / pixi.lock   # one env for every chapter
└── chNN/                   # one folder per book chapter
    ├── figN_M.mojo         # Figure N.M in the book (fig5_10.mojo is Figure 5.10)
    └── *_utils.mojo        # helpers shared by the figures in that chapter
```

## Chapters

Chapter 6 (performance considerations) is not listed because it has almost no code figures.

| Chapter | Topic | Done |
|---|---|:---:|
| 2 | Data parallel computing, vector addition | [ ] |
| 3 | Multidimensional grids, image processing | [ ] |
| 4 | Compute architecture and scheduling | [ ] |
| 5 | Memory architecture, shared memory, tiled matrix multiplication | [ ] |
| 7 | Convolution | [ ] |
| 8 | Stencil | [ ] |
| 9 | Parallel histogram | [ ] |
| 10 | Reduction and minimizing thread divergence | [ ] |
| 11 | Prefix sum (scan) | [ ] |
| 12 | Stream compaction and parallel partition | [ ] |
| 13 | Merge sort | [ ] |
| 14 | Sorting: odd-even and radix | [ ] |
| 15 | Performance optimizations: register blocking, software pipelining | [ ] |
| 16 | Dynamic programming | [ ] |
| 17 | Sparse matrix-vector multiplication | [ ] |
| 18 | Graph traversal (BFS) | [ ] |
| 19 | Convolutional layers | [ ] |
| 20 | Softmax and attention | [ ] |
| 21 | Electrostatic potential map | [ ] |
