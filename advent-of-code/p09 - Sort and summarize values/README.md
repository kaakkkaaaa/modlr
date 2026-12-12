# p09 - Sort and summarize values

Step-by-step notes for [Sort and summarize values](https://advent.mojolang.org/sort_and_summarize_values.html). The program in this folder is `sort_and_summarize_values.mojo`.

It downloads the station reports, keeps a label beside each temperature, sorts a copy to rank them, averages the readings, filters the ones colder than `-30`, and then finds the coldest and warmest again in one pass so the labels stay attached.

## Run

`src/downloads/station_reports.txt` is a path relative to this folder. The program downloads that file before it reads it.

```bash
cd "p09 - Sort and summarize values"
mojo sort_and_summarize_values.mojo
```

Expected output:

```text
Downloaded file to  src/downloads/station_reports.txt
15 readings
sorted: [-41.7, -32.0, -31.5, -30.1, -29.0, -28.4, -24.0, -23.1, -22.3, -22.3, -21.7, -21.0, -20.5, -18.5, -18.2]
coldest: -41.7, warmest: -18.2
top 3 warmest: [-20.5, -18.5, -18.2]
average: -25.6
extreme readings: [-30.1, -31.5, -32.0, -41.7]
Station 3, Day 0, 06:00: -22.3
Station 1, Day 0, 00:00: -20.5
Station 3, Day 0, 18:00: -21.7
Station 5, Day 0, 12:00: -30.1
Station 1, Day 0, 12:00: -21.0
Station 3, Day 1, 12:00: -18.5
Station 1, Day 2, 00:00: -22.3
Station 5, Day 1, 00:00: -28.4
Station 1, Day 2, 12:00: -23.1
Station 5, Day 1, 18:00: -29.0
Station 5, Day 2, 00:00: -31.5
Station 3, Day 2, 06:00: -18.2
Station 5, Day 2, 06:00: -32.0
Station 5, Day 2, 18:00: -41.7
Station 1, Day 2, 18:00: -24.0
Coldest reading: Station 5, Day 2, 18:00 at -41.7°C
Warmest reading: Station 3, Day 2, 06:00 at -18.2°C
```

## 1. Download and keep a label with each reading

`download` uses Python's `urllib.request` to save the lesson file. `read_text()` and `Float64(...)` can fail, so `main()` is marked `raises`.

Each line looks like `Station 3, Day 0, 06:00, -22.3C, Clear`. Split on `", "`. The label is the station, the day, and the time. `removesuffix("C")` leaves the signed number for `Float64`.

```mojo
from std.python import Python
from std.pathlib import Path
from std.builtin.sort import sort

def download(url: String, dest: String) raises:
    var request = Python.import_module("urllib.request");
    request.urlretrieve(url, dest);

def main() raises:
    var url = "https://advent.mojolang.org/downloads/station_reports.txt";
    var dest = "src/downloads/station_reports.txt";
    download(url, dest);
    print("Downloaded file to ", dest);

    var log = Path("src/downloads/station_reports.txt");
    var lines = log.read_text().splitlines();

    var labels = List[String]();
    var readings : List[Float64] = [];

    for line in lines:
        var fields = line.split(", ");
        labels.append(String(t"{fields[0]}, {fields[1]}, {fields[2]}"));
        readings.append(Float64(fields[3].removesuffix("C")));

    var count = len(readings);
    print(t"{count} readings");
```

`labels[i]` describes `readings[i]`. Fifteen lines produce fifteen readings. The conditions field stays unused.

## 2. Sort a copy

`sort` is a free function. It rewrites the list you pass, in place, ascending, and returns nothing. Sorting `readings` itself would break the pairing with `labels`, so the program sorts a copy.

```mojo
    var ordered = readings.copy();
    sort(ordered);
    print(t"sorted: {ordered}");
    print(t"coldest: {ordered[0]}, warmest: {ordered[count - 1]}");
```

Ascending order puts the coldest value at index `0` and the warmest at the last index. Those are `-41.7` and `-18.2`.

## 3. Take the warmest three

After the sort, the largest values sit at the end. The slice starts at `count - 3` and runs to the end, so the three warmest stay in ascending order.

```mojo
    print(t"top 3 warmest: {ordered[(count - 3):]}");
```

That slice is `[-20.5, -18.5, -18.2]`.

## 4. Average the readings

`List` is walked by hand. The loop adds every reading into `total`, then divides by `count`. `round(..., 1)` keeps one digit after the decimal.

```mojo
    var total: Float64 = 0.0;
    for r in readings:
        total += r;

    print(t"average: {round(total / Float64(count), 1)}");
```

The fifteen readings sum to `-384.3`. Divided by `15`, that is `-25.62`, which rounds to `-25.6`.

## 5. Keep the extreme readings

A comprehension builds a new list and keeps a value only when the condition is true. Readings colder than `-30` are more negative, so the test is `r < -30.0`.

```mojo
    var extreme = [r for r in readings if r < -30.0];
    print(t"extreme readings: {extreme}");
```

The kept values stay in file order: `-30.1`, `-31.5`, `-32.0`, `-41.7`.

## 6. Walk labels and readings together

`zip` yields one pair per step. Unpacking names the two halves `label` and `r`. This loop uses `readings`, the unsorted list, so each line matches the file.

```mojo
    for label, r in zip(labels, readings):
        print(t"{label}: {r}");
```

## 7. Find both extremes in one pass

Sorting ranks every value. The coldest and warmest only need one walk. `Float64.MIN` starts below every reading, so the first greater value replaces it. `Float64.MAX` starts above every reading, so the first smaller value replaces it.

```mojo
    var max_value = Float64.MIN  # -inf, so any reading beats it
    var min_value = Float64.MAX  # +inf, so any reading undercuts it

    for r in readings:
        if r > max_value:
            max_value = r;
        if r < min_value:
            min_value = r;
```

`max_value` ends at `-18.2`, the warmest. `min_value` ends at `-41.7`, the coldest. `index` finds the first matching slot in the original list, and that slot selects the label. `index` can fail, so the calls sit in `try`.

```mojo
    try:
        var min_index = readings.index(min_value);
        print(t"Coldest reading: {labels[min_index]} at {min_value}°C");
        var max_index = readings.index(max_value);
        print(t"Warmest reading: {labels[max_index]} at {max_value}°C");
    except e:
        print(e);
```

The coldest labeled reading is station 5 on day 2 at 18:00. The warmest is station 3 on day 2 at 06:00.

## Topics covered

Downloading with `urllib.request`, `removesuffix`, sorting a copy with `sort`, slicing the end of a sorted list, a hand-written average, `round`, a filtered comprehension, `zip`, a one-pass minimum and maximum, and `index` inside `try`.
