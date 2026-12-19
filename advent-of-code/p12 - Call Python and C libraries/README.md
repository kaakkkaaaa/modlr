# p12 - Call Python and C libraries

Step-by-step notes for [Call Python and C libraries](https://advent.mojolang.org/call_python_and_c.html). The program in this folder is `warming.mojo`.

It downloads the station reports, keeps Station 3, corrects the midday solar bias, fits a line with numpy, and averages the corrected readings with `cblas_dasum`.

## Run

`src/downloads/station_reports.txt` is a path relative to this folder. The program downloads that file before it reads it. The trend lines need numpy in the Advent of Mojo environment (`pixi add numpy` from `advent-of-code`). Without it, those two lines are replaced by `numpy not found. Add it with \`pixi add numpy\`.`

```bash
cd "p12 - Call Python and C libraries"
mojo warming.mojo
```

Expected output:

```text
Downloaded file to  src/downloads/station_reports.txt
Warming report
Readings:    4 (Station 3 only)
Trend:       1.91 C/day
Warming?:    Yes
Season mean: -20.55
```

## 1. Download and keep Station 3

`download` uses Python's `urllib.request` to save the lesson file. `read_text()`, `atol`, and `atof` can fail, so `main()` is marked `raises`. A bad field is caught per line and the rest of the file still counts.

Each line looks like `Station 3, Day 0, 06:00, -22.3C, Clear`. Split on `", "`. Anything that is not Station 3 is skipped. The day is the second word of `Day 0`. The hour is the text before `:` in `06:00`. `removesuffix("C")` leaves the signed number.

```mojo
from std.pathlib import Path
from std.python import Python

def download(url: String, dest: String) raises:
    var request = Python.import_module("urllib.request");
    request.urlretrieve(url, dest);

def main() raises:
    var url = "https://advent.mojolang.org/downloads/station_reports.txt";
    var dest = "src/downloads/station_reports.txt";
    download(url, dest);

    var log = Path("src/downloads/station_reports.txt");
    var lines = log.read_text().splitlines();

    var days: List[Int64] = [];
    var readings: List[Float64] = [];

    for line in lines:
        var fields = line.split(", ");
        if String(fields[0]) != "Station 3":
            continue;

        try:
            var dayString = String(fields[1].split(" ")[1]);
            var day = Int64(atol(dayString));
            days.append(day);

            var hourString = String(fields[2].split(":")[0]);
            var temperatureString = String(fields[3].removesuffix("C"));
            var temperature = Float64(atof(temperatureString));
            # correction happens here, then both lists grow together
            readings.append(temperature);
        except e:
            print(t"Unable to convert text to data: {e}");
```

`days` and `readings` stay the same length. Four Station 3 rows survive: days `0, 0, 1, 2`.

## 2. Correct the noon reading

Station 3 runs warm between 10:00 and 14:00. Subtract `1.5` inside that window, the same correction as the toolkit page. The chained comparison is `10 <= hour and hour < 14`.

```mojo
            if Float64(10) <= Float64(hourString) < Float64(14):
                temperature -= 1.5;
```

Three of the four hours fall outside the window, so they stay as written:

| Day | Hour | Raw | Corrected |
| --- | ---- | --- | --------- |
| 0 | 06:00 | -22.3 | -22.3 |
| 0 | 18:00 | -21.7 | -21.7 |
| 1 | 12:00 | -18.5 | -20.0 |
| 2 | 06:00 | -18.2 | -18.2 |

Day 1 is the only noon reading. `-18.5 - 1.5` is `-20.0`. The lists that go to numpy and BLAS are `days = [0, 0, 1, 2]` and `readings = [-22.3, -21.7, -20.0, -18.2]`.

## 3. Fit the trend with numpy

`numpy.polyfit` fits a line and returns `[slope, intercept]`. The sign of the slope answers whether the corrected readings are rising. `copy_to_numpy_array` turns each Mojo `List` into an array in one crossing. `Float64(py=fit[0])` pulls the slope back out of the `PythonObject`.

```mojo
from std.python.numpy import copy_to_numpy_array, from_numpy_array

    var truth_string = lambda (b: Bool) -> String: ("Yes" if b else "No");

    try:
        var np = Python.import_module("numpy");
        var xs = copy_to_numpy_array(days);
        var ys = copy_to_numpy_array(readings);

        var fit = np.polyfit(xs, ys, 1);
        var slope = Float64(py=fit[0]);

        print(t"Trend:       {round(slope, 2)} C/day");
        print(t"Warming?:    {truth_string(slope > 0)}");
    except:
        print("numpy not found. Add it with `pixi add numpy`.");
```

The fitted slope is about `1.91` degrees per day. It is positive, so `truth_string` prints `Yes`. `Python.import_module("numpy")` raises when numpy is missing, and the `except` prints the install hint. The BLAS block below still runs.

## 4. Average the readings with BLAS

`cblas_dasum(count, x, stride)` sums absolute values. Every corrected Station 3 reading is below zero, so the magnitude sum is the negation of the real sum. Divide by the length, then negate, and the result is the mean.

On macOS the symbol lives in the Accelerate framework. `OwnedDLHandle` opens that library. `get_function` binds `cblas_dasum` to a C signature: `thin abi(.c)`, with `c_int` for the count and the stride and `c_double` for the buffer. `c_double` is `Float64`, so the list needs no conversion. Stride `1` walks every element.

```mojo
from std.ffi import OwnedDLHandle, c_int, c_double

    try:
        var blas = OwnedDLHandle(
            "/System/Library/Frameworks/Accelerate.framework/Accelerate"
        );

        # unsafe_ptr() carries the list's element origin, not the list value.
        comptime origin = origin_of(readings)._get_owned_interior["element"];

        var dasum = blas.borrow().get_function[
            def(
                c_int, Pointer[c_double, origin], c_int,
            ) thin abi(.c) -> c_double
        ]("cblas_dasum");

        var total = dasum(c_int(len(readings)), readings.unsafe_ptr(), c_int(1));
        var mean = total / Float64(len(readings));

        print(t"Season mean: {round(-mean, 2)}");
    except:
        print("BLAS not found.");
```

`readings.unsafe_ptr()` has origin `origin_of(readings["element"])`, the list's element storage. The signature has to name that origin. `origin_of(readings)._get_owned_interior["element"]` is it. An indirect call through the loaded function requires that origin exactly, including mutability, so `origin_of(readings)` does not type-check here. Take the pointer at the call. A later `append` can move the storage and leave an older pointer dangling.

`|-22.3| + |-21.7| + |-20.0| + |-18.2|` is `82.2`. `82.2 / 4` is `20.55`, and negating it prints `-20.55`.

## Topics covered

Downloading with `urllib.request`, filtering Station 3, a chained comparison for the solar-bias window, `Python.import_module` inside `try`/`except`, `copy_to_numpy_array` and `numpy.polyfit`, loading Accelerate with `OwnedDLHandle`, a `thin abi(.c)` signature for `get_function`, and passing the list to `cblas_dasum` through the element origin of `unsafe_ptr()`.
