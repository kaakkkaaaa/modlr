# modlr

<p align="center">
  <img src="https://miro.medium.com/0*wS9xIg1uRHIbP4OP.jpeg" alt="Modular, the next-generation AI developer platform" width="690">
</p>

Speed is the hard part of modern AI software. Python is comfortable to write, and C++ or CUDA is what people reach for when a loop or a kernel has to keep up with the hardware. [Mojo](https://mojolang.org/), from [Modular](https://www.modular.com/), is built to cover both. Its syntax stays close to Python, and the compiler adds static types, SIMD, control over memory, and GPU kernels in the same source file.

Mojo is worth learning because a program can grow from a short example into a kernel that [MAX](https://docs.modular.com/max/) serves, written in one language throughout. This repository is a hands-on introduction, divided into five independent tracks.

| Track | Source | Mojo | Status |
|---|---|---|---|
| [problems/](#gpu-puzzles) | [Mojo GPU Puzzles](https://puzzles.modular.com/) | 1.3.0 | p01–p09 run on 1.3.0. `problems/bonus/` holds p10–p15 drafts in pre-1.0 syntax that does not compile yet |
| [advent-of-code/](#advent-of-mojo) | [Advent of Mojo](https://advent.mojolang.org/) | 1.3.0 | Chapters 1–12 |
| [manual/](#mojo-manual-guides) | [Mojo manual](https://mojolang.org/docs/manual/) | 1.3.0 | Part 1 complete, Part 2 through step 2.11 |
| [pmpp/](#pmpp) | [Programming Massively Parallel Processors](https://github.com/modular/modular/tree/main/max/kernels/examples/pmpp), 5th edition | 1.3.0 | Environment and chapter checklist set up. No figures written yet |
| [blog/](#blog) | Posts written for Mojo 1.2.0 | 1.2.0 | Five posts: SIMD, axis sums, `TileTensor`, GPU debugging, cloud GPUs |

```
.
├── problems/         # one Pixi env per puzzle, plus bonus/
├── advent-of-code/   # one shared Pixi env
├── manual/           # one shared Pixi env
├── pmpp/             # one shared Pixi env
└── blog/             # one folder per post
```

## Before you start

Mojo is installed per folder, through [Pixi](https://pixi.sh/). There is no environment at the repository root. `problems/`, `advent-of-code/`, `manual/`, and `pmpp/` each download **Mojo 1.3.0** from the [stable MAX channel](https://conda.modular.com/max) the first time you run `pixi install` in that folder. The blog posts are the exception: they were written for 1.2.0.

### Install

1. Install Pixi, then open a new terminal so `pixi` is on your `PATH`.

   ```bash
   curl -fsSL https://pixi.sh/install.sh | sh
   ```

2. Install one track and check the compiler. `manual/` is the smallest folder to start with.

   ```bash
   cd manual
   pixi install
   pixi run mojo --version
   ```

   The last command should print `Mojo 1.3.0`. `pixi install` is once per folder. After that, `pixi run mojo` uses the binary from that folder's lock file. Repeat it inside `advent-of-code/`, inside `pmpp/`, or inside a single `problems/pXX/` directory, when you move to that track. The tracks do not share an environment, so always `cd` into the folder you are about to run.

Each GPU puzzle also installs MAX (`max = "26.8.*"`), and so does `pmpp/`. A plain `mojo` binary does not include `max.gpu`, so run those kernels with that puzzle's own `pixi run mojo`.

`blog/` has no Pixi project. See [Blog](#blog) for how to run those programs.

### Requirements

- **Apple Silicon.** Every `pixi.toml` lists `osx-arm64`. Mojo on macOS wants macOS Sequoia (15) or later and the Xcode Command Line Tools. On Linux, add your platform to `platforms` and run `pixi install` again so Pixi rewrites the lock file.
- **Editor support.** The [Mojo extension for VS Code](https://marketplace.visualstudio.com/items?itemName=modular-mojotools.vscode-mojo) adds syntax highlighting and completion. The publisher is Modular.

## GPU Puzzles

Solutions to [Mojo GPU Puzzles](https://puzzles.modular.com/). The sequence starts with one thread writing one output element, then adds bounds checks, 2D indexing, blocks, shared memory, and full kernels: pooling, dot product, convolution, prefix sum, and matrix multiplication.

Each `problems/pXX/` directory is its own Pixi project (`pixi.toml` and `pixi.lock`). A kernel file is a GPU function plus a `main` that allocates device buffers with `DeviceContext`, launches the kernel, and checks the result with `assert_equal`.

### Version

Puzzles p01–p09 run on **Mojo 1.3.0**, the same compiler as `manual/` and `advent-of-code/`. Each `pixi.toml` points at the [stable MAX channel](https://conda.modular.com/max) and pins both packages:

| Channel | `pixi.toml` | What that means |
|---|---|---|
| [stable MAX](https://conda.modular.com/max) | `mojo = "1.3.*"`, `max = "26.8.*"` | The lock resolves to Mojo 1.3.0 and MAX 26.8.0 |

`mojo` by itself does not ship `max.gpu`, so a 1.3.0 environment without `max` cannot compile these kernels. Install and run each puzzle from its own folder.

The kernels import from `max.gpu` and `max.gpu.host`, and `row_major` from `layout` (MAX 26.8 removed `layout.tile_layout`). They use `def`, `comptime`, and `Pointer[..., MutAnyOrigin]` indexed with `unsafe_offset`. Launches use `enqueue_function`, and scalar sizes passed into a kernel are `Int32`. p04 keeps a pointer kernel (`p04.mojo`) next to `p04-tile-tensor.mojo`, and `p07.mojo` holds both versions in one file. p05 is the broadcast kernel, and it indexes the operands as `a[0, col] + b[row, 0]`.

### Run

`pixi install` is once per puzzle. After that, `pixi run mojo` uses the Mojo binary from that folder's lock file.

```bash
cd problems/p01
pixi install
pixi run mojo p01.mojo
```

For a puzzle with several programs, pass the file you want, for example `pixi run mojo p04-tile-tensor.mojo` in `problems/p04/`.

Everything in `problems/bonus/` is a draft: p10–p15 and the extra p09 programs. They still use pre-1.0 syntax (`alias`, `LayoutTensor`, `from gpu import ...`) and do not compile on 1.3.0 yet.

### Run with Pixi tasks

Each puzzle's `pixi.toml` also has tasks that run the same file on your own GPU or on a cloud NVIDIA GPU, with the same Mojo and MAX versions. Run them from a puzzle folder. Colab and Kaggle both need a one-time sign-in, covered in [blog/cloud-gpu-pixi](blog/cloud-gpu-pixi/).

#### Local

| Command | What it does |
|---|---|
| `pixi run local` | Run on this machine's GPU |

#### Colab

| Command | What it does |
|---|---|
| `pixi run colab-up` | Start a Colab T4 and install Mojo and MAX on it |
| `pixi run colab-run` | Upload the puzzle and run it on that machine |
| `pixi run colab-status` | List Colab sessions and the compute units left |
| `pixi run colab-down` | Stop the Colab machine, so it does not keep using quota |

#### Kaggle

| Command | What it does |
|---|---|
| `pixi run kaggle-run` | Run the puzzle as a batch job on a Kaggle T4 |
| `pixi run kaggle-status` | List queued and running Kaggle jobs, and the GPU hours left |
| `pixi run kaggle-compute-sanitizer` | Run the puzzle under NVIDIA `compute-sanitizer` (p01–p09 only) |

The Kaggle tasks go through the shared helper [problems/kaggle_run.py](problems/kaggle_run.py).

### Puzzles

| Puzzle | Topic | Files |
|---|---|---|
| [p01](problems/p01/) | Map: add 10 on one thread per element | `p01.mojo` |
| [p02](problems/p02/) | Zip: add two vectors | `p02.mojo` |
| [p03](problems/p03/) | Guard: skip threads past the array length | `p03.mojo` |
| [p04](problems/p04/) | 2D map. Pointer kernel, then the same add with `TileTensor` | `p04.mojo`, `p04-tile-tensor.mojo` |
| [p05](problems/p05/) | Broadcast add. One `TileTensor` kernel, row vector plus column vector | `p05.mojo` |
| [p06](problems/p06/) | One block grid | `p06.mojo` |
| [p07](problems/p07/) | 2D block grid. `TileTensor` and pointer kernels, both checked | `p07.mojo` |
| [p08](problems/p08/) | Shared memory | `p08.mojo` |
| [p09](problems/p09/) | GPU debugging: three small programs, each selected with a flag | `p09.mojo` |
| [p09 extras](problems/bonus/) | Drafts: pooling, with pointers and with `LayoutTensor` | `p09-pooling-2d-pt1.mojo`, `p09-pooling-2d-pt2.mojo`, `p09-layout-tensor.mojo` |
| [p10](problems/bonus/) | Dot product | `p10.mojo`, `p10-layout-tensor.mojo` |
| [p11](problems/bonus/) | 1D and 2D convolution, including block boundaries | `p11.mojo`, `p11-conv*.mojo`, `p11-block-boundary.mojo` |
| [p12](problems/bonus/) | Prefix sum: local phase and across block boundaries | `p12.mojo`, `p12-block-boundary.mojo` |
| [p13](problems/bonus/) | Axis sums: basic, shared memory, and warp-level | `p13-axis-*.mojo` |
| [p14](problems/bonus/) | Matmul: naive, tiled, coalesced, register-tiled, SIMD | `p14.mojo`, `p14-*-matmul*.mojo` |
| [p15](problems/bonus/) | Not started (`p15.mojo` is empty) | `p15.mojo` |

The kernels in p02–p08 still have the original `# FILL ME IN` comment sitting above a filled-in body. The comment marks the line the puzzle asked for. The code under it is the current attempt, and `main` checks that attempt with `assert_equal`.

## Advent of Mojo

Guided notes for [Advent of Mojo](https://advent.mojolang.org/), a short course that goes from installing Mojo to reading a sensor log and answering questions about it. One shared environment covers every chapter: `advent-of-code/pixi.toml` with `mojo = ">=1.3.0,<2"` on the stable MAX channel. Each chapter README is the walkthrough: the idea, the code, and the expected output. Sample inputs live in that chapter's `src/downloads/`.

| Chapter | Program | What it covers |
|---|---|---|
| [p01 - Cover](<advent-of-code/p01 - Cover/>) | Cover art only | Light and dark cover images |
| [p02 - Welcome to Advent Mojo](<advent-of-code/p02 - Welcome to Advent Mojo/>) | Install notes | System requirements, Pixi, and the Modular channels |
| [p03 - Mojo basics](<advent-of-code/p03 - Mojo basics/>) | `analyzer.mojo` | Functions, lists, averages, and raising on an empty list |
| [p04 - Work with files](<advent-of-code/p04 - Work with files/>) | `temp_log.mojo` | Read a log, write a report, append a line, then delete the report |
| [p05 - Work with strings](<advent-of-code/p05 - Work with strings/>) | `string_tour.mojo` | Length, slices, search, trim, reverse, and `split` |
| [p06 - Parse text into typed data](<advent-of-code/p06 - Parse text into typed data/>) | `parse_text.mojo` | Split lines into fields and parse temperatures as `Float64` |
| [p07 - Pull numbers from text](<advent-of-code/p07 - Pull numbers from text/>) | `pull_numbers_from_text.mojo` | Scan digit runs, keep the day numbers, parse one signed decimal |
| [p08 - Count and look up values](<advent-of-code/p08 - Count and look up values/>) | `count_and_look_up_values.mojo` | Count with `Dict`, test membership with `Set`, key by `(station, day)` |
| [p09 - Sort and summarize values](<advent-of-code/p09 - Sort and summarize values/>) | `sort_and_summarize_values.mojo` | Sort a copy, average, filter, zip labels back on, one-pass min and max |
| [p10 - Work with grids](<advent-of-code/p10 - Work with grids/>) | `work_with_grids.mojo` | Flat row-major grid, neighborhood search, mark the cool spots |
| [p11 - Reuse your code](<advent-of-code/p11 - Reuse your code/>) | `toolkit/__init__.mojo`, `test.mojo` | Package a toolkit, default arguments, compose the calls |
| [p12 - Call Python and C libraries](<advent-of-code/p12 - Call Python and C libraries/>) | `warming.mojo` | Fit a trend line with NumPy, then average with BLAS through the C interface |

Install the shared environment once from `advent-of-code`. Chapters p04–p10 and p12 open `src/downloads/` relative to the current directory, so run each of those programs from its own chapter folder:

```bash
cd advent-of-code
pixi install

cd "p08 - Count and look up values"
pixi run --manifest-path ../pixi.toml mojo count_and_look_up_values.mojo
```

p08, p09, and p12 download `station_reports.txt`, and p10 downloads `grid_temps.txt`, into `src/downloads/`, so those programs need network access. p11 precompiles `toolkit` and runs `test.mojo` from its own folder. p12 loads BLAS from the macOS Accelerate framework. Its trend lines need NumPy, which the shared environment does not include, so run `pixi add numpy` in `advent-of-code` first. Without it, the program prints a hint and skips those lines.

## Mojo Manual Guides

Study notes for the Mojo manual, one file per step, numbered to match the 1.3.0 edition of the [study guide](https://claude.ai/artifact/76skpa3yrc1XGsrGXB4qf5). The environment (`manual/pixi.toml`) pins `mojo = "1.3.*"` and adds Python 3.12 and NumPy for Part 8, where Mojo calls Python. [manual/README.md](manual/README.md) lists all ten parts. Each part folder has its own README with the step checklist, goals, and checkpoint questions.

Part 1 is complete: `s01_hello.mojo` through `s15_project_wrap_up.mojo` cover `main`, variables, numbers, SIMD, strings, collections, operators, control flow, `match`, `guard`, functions, and raising. Part 2 has programs for steps 2.1–2.11: structs, methods, operators, traits, enums, unions, and raising errors. Step 2.12 (typed errors) is in progress and does not run yet. Steps 2.13–2.17 (typed `except` clauses, `Never`, context managers, packages, and tests) are still to do. Parts 3–10 are checklists. Part 10 also needs the `max` package (`pixi add "max=26.8.*"`).

```bash
cd manual
pixi install
pixi run version                                              # prints the Mojo version
pixi run mojo run p01_basics/s01_hello.mojo                   # run a file
pixi run mojo build p01_basics/s01_hello.mojo -o build/hello  # build a binary
```

| Part | Topic | Status |
|---|---|---|
| [p01_basics](manual/p01_basics/) | Language basics | Complete, `s01`–`s15` |
| [p02_structs_traits](manual/p02_structs_traits/) | Structs, traits, errors, packages | `s01`–`s11` written, `s12` in progress. Steps 2.13–2.17 to do |
| [p03_ownership](manual/p03_ownership/) | Value ownership | Checklist only |
| [p04_lifecycle](manual/p04_lifecycle/) | Value lifecycle | Checklist only |
| [p05_metaprogramming](manual/p05_metaprogramming/) | Metaprogramming | Checklist only |
| [p06_pointers](manual/p06_pointers/) | Pointers | Checklist only |
| [p07_functions](manual/p07_functions/) | Advanced functions | Checklist only |
| [p08_interop](manual/p08_interop/) | Python and C interop | Checklist only |
| [p09_stdlib](manual/p09_stdlib/) | The standard library | Checklist only |
| [p10_gpu](manual/p10_gpu/) | GPU programming | Checklist only |

<details>
<summary>Part 1 files</summary>

| File | Step |
|---|---|
| `s01_hello.mojo` | Hello world and program structure |
| `s02_variables.mojo` | Variables, static types, and scope |
| `s03_numbers.mojo` | Numeric types and conversions |
| `s04_simd.mojo` | SIMD and `DType` |
| `s05_strings.mojo` | Strings, indexing, and t-strings |
| `s06_bools_tuples.mojo` | Booleans, truthiness, and tuples |
| `s07_array_list.mojo` | `Array` and `List` |
| `s08_dict_set_optional.mojo` | `Dict`, `Set`, and `Optional` |
| `s09_operators.mojo` | Operators |
| `s10_control_flow.mojo` | `if`, `while`, and `for` |
| `s11_match.mojo` | `match`, `if case`, and `while case` |
| `s12_guard.mojo` | Early exits with `guard` |
| `s13_functions.mojo` | Functions and arguments |
| `s14_raises.mojo` | Raising and non-raising functions |
| `s15_project_wrap_up.mojo` | Putting it together, and Python habits to unlearn |

</details>

<details>
<summary>Part 2 files</summary>

| File | Step |
|---|---|
| `s01_first_struct.mojo` | Your first struct |
| `s02_fieldwise_init.mojo` | `@fieldwise_init`, traits in parentheses, and copying |
| `s03_methods.mojo` | Methods, `mut self`, static methods, and `comptime` members |
| `s04_vs_python.mojo`, `s04_vs_python.py` | Structs compared to Python classes |
| `s05_print_arithmetic.mojo` | Printing and arithmetic operators |
| `s06_compare_bool_getitem.mojo` | Comparisons, truthiness, and subscripts |
| `s07_traits.mojo` | Traits and generic functions |
| `s08_trait_defaults.mojo` | Default implementations and composition with `&` |
| `s09_enums.mojo` | Enums |
| `s10_unions.mojo` | Unions: cases that carry data |
| `s11_errors.mojo` | Raising and handling errors |
| `s12_typed_errors.mojo` | Typed errors and multiple error conditions (in progress) |

</details>

## PMPP

Mojo versions of the code figures in *Programming Massively Parallel Processors* (5th edition) by David Kirk, Wen-mei W. Hwu, and Izzat El Hajj, a book that teaches GPU programming with CUDA. The files are named after the figures, so `ch05/fig5_10.mojo` is Figure 5.10. The chapters go from vector addition through convolution, histograms, prefix sum, and sorting to sparse matrices, graph traversal, and attention.

The environment is ready, but no figures are written yet. [pmpp/README.md](pmpp/README.md) has the chapter checklist.

One shared environment covers every chapter, with Mojo 1.3.0, MAX 26.8, and the `colab` command. It lists `linux-64` as well as `osx-arm64`. Install it once, then run its tasks from `pmpp/`:

```bash
cd pmpp
pixi install
```

| Command | What it does |
|---|---|
| `pixi run local ch02/vec_add.mojo` | Run one file on this machine's GPU |
| `pixi run colab-up` | Start a Colab T4 and install Mojo and MAX on it |
| `pixi run colab-run ch02 vec_add.mojo` | Upload a chapter folder and run one file from it |
| `pixi run colab-status` | List Colab sessions and the compute units left |
| `pixi run colab-down` | Stop the Colab machine |

`ch02/vec_add.mojo` is the default for `local` and `colab-run`. It does not exist yet, so both tasks fail until it is added.

## Blog

Longer write-ups, most with runnable programs beside them. All five were written or updated in November and December 2026 for Mojo 1.2.0 and MAX 26.7, and have not been rechecked on 1.3.0.

| Post | Programs | What it covers |
|---|---|---|
| [simd-matrix](blog/simd-matrix/) | `simd_matrix.mojo` | SIMD on the CPU: row and column means of a matrix, vectorized and parallelized, with benchmark numbers from an Apple M3 Pro |
| [parallel-axis-sum](blog/parallel-axis-sum/) | `axis0_sum.mojo`, `axis1_sum.mojo` | GPU shared-memory reductions: sum down each column, then across each row |
| [tiletensor](blog/tiletensor/) | In the post | `TileTensor` from layouts and views to a tiled transpose and three matrix multiplications |
| [gpu-debugging](blog/gpu-debugging/) | `out_of_bounds.mojo`, `index_math.mojo`, `uneven_barrier.mojo`, `histogram.mojo` | Four common GPU bugs, found with `compute-sanitizer` and `cuda-gdb`. [gpu-debugging.md](blog/gpu-debugging/gpu-debugging.md) is a longer, step-by-step version |
| [cloud-gpu-pixi](blog/cloud-gpu-pixi/) | In the post | Run Mojo on Colab and Kaggle GPUs through Pixi tasks, the setup `problems/` uses |

The programs import from `max`, so the `manual/` and `advent-of-code/` environments cannot run them. The posts target 1.2.0, so use a separate environment with the matching versions:

```bash
pip install mojo==1.2.0 max==26.7.0

cd blog/simd-matrix
mojo simd_matrix.mojo
```

The tools in the debugging post need an NVIDIA GPU. The `TileTensor` post imports `layout.tile_layout`, which MAX 26.8 removed. On 26.8, import `row_major` from `layout` instead.

## Resources

- [Mojo GPU Puzzles](https://puzzles.modular.com/)
- [Advent of Mojo](https://advent.mojolang.org/)
- [Mojo manual](https://mojolang.org/docs/manual/)
- [Modular's PMPP examples](https://github.com/modular/modular/tree/main/max/kernels/examples/pmpp)
- [GPU programming fundamentals](https://docs.modular.com/mojo/manual/gpu/fundamentals)
