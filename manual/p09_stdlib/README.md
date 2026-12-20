# Part 9: The standard library

Parts 1–8 taught the language. This part teaches the library that ships with it. The Mojo 1.2.0 standard library (`std`) has 37 packages. A few, such as `List`, `String` and `print`, are in every program already. The rest you import. Each step covers one area you will use often and ends with a program that was compiled and run with Mojo 1.2.0.

_Estimated time: 6–8 hours · Prerequisites: Parts 1–8_

Guide: [Part 9](https://claude.ai/artifact/76skpa3yrc1XGsrGXB4qf5#part-9)

## Goals

- Find any standard library API, tell prelude names from ones you must import, and read a 1.2.0 signature, including its `where` clause.
- Pick the right container (`List`, `Span`, `Deque`, `BinaryHeap`, `Counter`, `Dict`, `Set`, `BitSet`), use their everyday methods, and sort with `sort`.
- Process text with the `String` toolkit, and know when a result is a borrowed `StringSpan` and when it is an owned `String`.
- Write loops with `std.iter` and `std.itertools`, and use `std.math`, `std.bit`, `std.random` and `std.time` on scalars and SIMD vectors.
- Speed up a CPU loop with `vectorize`, and explain when the compiler already vectorizes it for you.
- Read and write files, walk directories, use temporary directories, and read arguments, environment variables and subprocess output.
- Use `Variant`, `hash`, base64 and `Logger`. Write property-based tests and benchmarks that report stable numbers.

## Steps

| Done | Step | Topic | My file |
|:---:|---|---|---|
| [ ] | 9.1 | Finding your way around the standard library | `s01_std_map.mojo` |
| [ ] | 9.2 | List methods, Span and sort | `s02_list_span_sort.mojo` |
| [ ] | 9.3 | Deque, BinaryHeap and Counter | `s03_deque_heap_counter.mojo` |
| [ ] | 9.4 | Dict, Set and BitSet in practice | `s04_dict_set_bitset.mojo` |
| [ ] | 9.5 | The string toolkit | `s05_strings.mojo` |
| [ ] | 9.6 | Iterators: std.iter and std.itertools | `s06_iterators.mojo` |
| [ ] | 9.7 | Math, bits and special values | `s07_math_bits.mojo` |
| [ ] | 9.8 | Random numbers and clocks | `s08_random_time.mojo` |
| [ ] | 9.9 | SIMD loops with vectorize | `s09_vectorize.mojo` |
| [ ] | 9.10 | Files, paths and temporary directories | `s10_files_paths.mojo` |
| [ ] | 9.11 | Errors from the OS: `IOError` and `IOErrorKind` | `s11_io_errors.mojo` |
| [ ] | 9.12 | Arguments, environment and subprocesses | `s12_process_env.mojo` |
| [ ] | 9.13 | Variant, hashing, base64 and logging | `s13_variant_hash_log.mojo` |
| [ ] | 9.14 | Property-based tests and checking errors | `tests/test_s14_properties.mojo` |
| [ ] | 9.15 | Benchmarking with std.benchmark | `s15_benchmark.mojo` |

File names are suggestions. Keep them as valid identifiers (letters, digits, `_`, no leading digit) so they stay importable.

## Notes

<!-- What clicked, what confused me, links. One subsection per step works well. -->

## Checkpoint

Answer in your own words before opening the answers in the guide.

1. Which of these need an import: `List`, `Deque`, `sort`, `Set` (the name), `{1, 2}` (a set literal), `sqrt`?

   > _My answer:_

2. When do you use `List.index(x)`, and when `List.try_index(x)`?

   > _My answer:_

3. You fill a `Dict[String, String]` from `line.split("=")`. Why write `d[String(kv[0])] = String(kv[1])` instead of storing the pieces directly?

   > _My answer:_

4. How do you get the three smallest numbers from a large list with `BinaryHeap`?

   > _My answer:_

5. Why does a hand-written SIMD sum of floats beat the plain loop, while a hand-written SIMD scale does not?

   > _My answer:_

6. `getenv("API_URL")` returns `""`. Is the variable unset?

   > _My answer:_

7. Your program creates a `Logger()` and calls `log.info(...)`, but nothing prints, even with `LOGGING_LEVEL=INFO` in the environment. Why, and what are the two fixes?

   > _My answer:_

8. A property test fails and reports only `Seed: 1` and an assertion message. How do you find the failing input?

   > _My answer:_

9. Exercise: write `top_words.mojo`, which prints the `k` most common words of a file using `Counter`. Add a `TestSuite` test that uses a `TemporaryDirectory`, and a benchmark.

   > _My answer:_

## Reference pages

- [Mojo standard library](https://mojolang.org/docs/std/) (add `.md` to any page URL for Markdown; full index at [llms-stdlib.txt](https://mojolang.org/llms-stdlib.txt))
- [std.collections](https://mojolang.org/docs/std/collections/), [std.iter](https://mojolang.org/docs/std/iter/), [std.itertools](https://mojolang.org/docs/std/itertools/)
- [std.math](https://mojolang.org/docs/std/math/), [std.bit](https://mojolang.org/docs/std/bit/), [std.random](https://mojolang.org/docs/std/random/), [std.time](https://mojolang.org/docs/std/time/)
- [vectorize](https://mojolang.org/docs/std/algorithm/backend/vectorize/vectorize/)
- [Path](https://mojolang.org/docs/std/pathlib/path/Path/), [FileHandle](https://mojolang.org/docs/std/io/file/FileHandle/), [std.os](https://mojolang.org/docs/std/os/), [std.tempfile](https://mojolang.org/docs/std/tempfile/), [std.subprocess](https://mojolang.org/docs/std/subprocess/)
- [Variant](https://mojolang.org/docs/std/utils/variant/Variant/), [std.logger](https://mojolang.org/docs/std/logger/)
- [std.testing.prop](https://mojolang.org/docs/std/testing/prop/), [std.benchmark](https://mojolang.org/docs/std/benchmark/)
