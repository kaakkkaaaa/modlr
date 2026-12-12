# p11 - Reuse your code

Step-by-step notes for [Reuse your code](https://advent.mojolang.org/reuse_your_code.html). The library is `toolkit/__init__.mojo`. The program that calls it is `test.mojo`.

`extract_ints`, `corrected`, and `mean_of` move out of a single puzzle and into a package. `test.mojo` pulls integers out of a sentence, corrects a midday reading, and averages a short series after that correction.

## Run

Run both commands from this folder. `precompile` writes `toolkit.mojoc` next to `test.mojo`. That file is the compiled package. The source that produces it is `toolkit/__init__.mojo`.

```bash
cd "p11 - Reuse your code"
mojo precompile toolkit -o toolkit.mojoc
mojo run test.mojo
```

Expected output:

```text
[1, 2, 3]
noon, default: 23.0
noon, bigger: 22.5
corrected: [22.1, 23.0, 19.8]
mean after correction: 21.63
```

## 1. Put the extractor in a package

`toolkit/__init__.mojo` has no `main`. `extract_ints` walks the text one byte at a time. Digits extend the current run. Any other byte ends the run, and `Int(cur)` turns that run into a number. Adjacent digits stay together, so `20` would be one value. A run at the very end is appended after the loop. `return nums^` hands the list to the caller.

```mojo
def extract_ints(text: String) raises -> List[Int]:
    var nums = List[Int]();
    var cur = String("");
    for i in range(text.byte_length()):
        var c = String(text[byte=i]);
        if c >= "0" and c <= "9":
            cur += c;
        elif cur:
            nums.append(Int(cur));
            cur = String("");

    if cur:
        nums.append(Int(cur));
    return nums^;
```

`test.mojo` imports the name and calls it. `Int(cur)` can fail, and `extract_ints` is marked `raises`, so the call sits in `try`. `main` itself stays unmarked.

```mojo
from toolkit import extract_ints, corrected, mean_of

def main():
    var s = "a 1 b 2 c 3";
    try:
        var list = extract_ints(s);
        print(list);
    except e:
        print(e);
```

`"a 1 b 2 c 3"` yields `[1, 2, 3]`.

## 2. Give the correction a default

Station readings run high between 10:00 and 14:00. `offset` defaults to `1.5`, so the common call omits it. Naming `offset` at the call site overrides the default.

```mojo
def corrected(reading: Float64, hour: Int, offset: Float64 = 1.5) -> Float64:
    # station 3 bakes in solar loading between 10:00 and 14:00
    if 10 <= hour < 14:
        return reading - offset;
    return reading;
```

```mojo
    print(t"noon, default: {corrected(24.5, 12)}");
    print(t"noon, bigger: {corrected(24.5, 12, offset=2.0)}");
```

Hour `12` is inside the window. `24.5 - 1.5` is `23.0`. The named override subtracts `2.0` and prints `22.5`. An hour outside `10 <= hour < 14` comes back unchanged.

## 3. Correct, then average

`mean_of` sums a list and divides by its length. The test builds the corrected list first, then hands that list over. `zip` walks each raw reading with the hour it was taken.

```mojo
def mean_of(values: List[Float64]) -> Float64:
    var total = 0.0;
    for v in values:
        total += v;
    return total / Float64(len(values));
```

```mojo
    var raw: List[Float64] = [22.1, 24.5, 19.8];
    var hours = [9, 12, 16];
    var fixed = List[Float64]();
    for r, h in zip(raw, hours):
        fixed.append(corrected(r, h));
    print(t"corrected: {fixed}");
    print(t"mean after correction: {round(mean_of(fixed), 2)}");
```

Hour `9` and hour `16` fall outside the window, so `22.1` and `19.8` stay put. Hour `12` becomes `23.0`. The corrected list is `[22.1, 23.0, 19.8]`. The mean is `64.9 / 3`, and `round(..., 2)` prints `21.63`.

## Topics covered

A package with `__init__.mojo`, `mojo precompile`, importing the package from `test.mojo`, `raises` on the library function, returning a `List` with `^`, a default argument, a keyword argument at the call site, and composing `corrected` with `mean_of`.
