# Mojo Manual

My notes, exercises and progress while working through the Mojo Manual (Mojo **1.3.0**).

- Official manual: <https://mojolang.org/docs/manual/>

## Setup

```bash
pixi install            # creates the env from pixi.lock
pixi run version        # Mojo 1.3.0
pixi run mojo run p01_basics/s01_hello.mojo
pixi run mojo build p01_basics/s01_hello.mojo -o build/hello
```

## Layout

```
manual/
├── pixi.toml / pixi.lock   # one env for everything, pinned to mojo 1.3.*
├── pNN_<topic>/
│   ├── README.md           # notes, step checklist, checkpoint answers
│   ├── sNN_<topic>.mojo    # one file per guide step, numbered like the guide (1.12 → s12_)
│   ├── sNN_project_*.mojo  # worked examples and each part's wrap-up
│   ├── sNN_*.py / sNN_*.c  # companion files for a step (part 8 interop)
│   ├── tests/              # test_sNN_*.mojo, run with `mojo test` (parts 2 and 9)
│   ├── exercises/          # "Try it" tasks and checkpoint exercises
│   └── errors/             # code that should NOT compile, with the error noted
├── projects/               # capstones that mix several parts
└── scratch/                # playground (gitignored)
```

## Progress

| Part | Topic | Steps | Done | Checkpoint |
|---|---|:---:|:---:|:---:|
| 1 | [Language basics](p01_basics/README.md) | 15 | 15 | [ ] |
| 2 | [Language basics II: structs, traits, errors and packages](p02_structs_traits/README.md) | 17 | 10 | [ ] |
| 3 | [Value ownership](p03_ownership/README.md) | 15 | 0 | [ ] |
| 4 | [Value lifecycle](p04_lifecycle/README.md) | 15 | 0 | [ ] |
| 5 | [Metaprogramming](p05_metaprogramming/README.md) | 15 | 0 | [ ] |
| 6 | [Pointers](p06_pointers/README.md) | 14 | 0 | [ ] |
| 7 | [Advanced functions](p07_functions/README.md) | 15 | 0 | [ ] |
| 8 | [Python and C interop](p08_interop/README.md) | 15 | 0 | [ ] |
| 9 | [The standard library](p09_stdlib/README.md) | 15 | 0 | [ ] |
| 10 | [GPU programming](p10_gpu/README.md) | 14 | 0 | [ ] |
| | **Total** | **150** | **25** | |

Tick steps in each part's README, then update the Done column here.

## Log

| Date | Part / steps | Notes |
|---|---|---|
| | | |
