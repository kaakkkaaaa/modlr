# p10 - Work with grids

Step-by-step notes for [Work with grids](https://advent.mojolang.org/work_with_grids.html). The program in this folder is `work_with_grids.mojo`.

It downloads a greenhouse sensor grid, stores the temperatures in one flat list, prints them as rows, and marks a cell as a cool spot when most of its neighbors are warmer.

## Run

`src/downloads/grid_temps.txt` is a path relative to this folder. The program downloads that file before it reads it.

```bash
cd "p10 - Work with grids"
mojo work_with_grids.mojo
```

Expected output:

```text
Downloaded file to  src/downloads/grid_temps.txt
 -30  -25  -28  -32  -20  -15   -3
 -22  -18   -5  -20  -15  -10  -11
 -27  -20  -30  -22  -17  -18  -19
 -19   -3  -32  -31  -16  -10  -11
 -24  -30  -22  -30  -19   -9   -8

Cool spot: (2, 2)
Cool spot: (2, 3)
Cool spot: (2, 5)
Cool spot: (3, 2)
Cool spot: (3, 3)

 -30  -25  -28  -32  -20  -15   -3
 -22  -18   -5  -20  -15  -10  -11
 -27  -20  -30* -22* -17  -18* -19
 -19   -3  -32* -31* -16  -10  -11
 -24  -30  -22  -30  -19   -9   -8
```

Each number is four characters wide, then a space. A cool spot uses `*` in place of that space. The five cool spots are `(2, 2)`, `(2, 3)`, `(2, 5)`, `(3, 2)`, and `(3, 3)`.

## 1. Download and unpack the pairs

`download` uses Python's `urllib.request` to save the lesson file. `read_text()` and `Int(...)` can fail, so `main()` is marked `raises`.

Each line packs seven readings. Every two digits are one temperature, always below zero, with a magnitude from `00` to `40`. The first row, `30252832201503`, is `-30, -25, -28, -32, -20, -15, -3`.

```mojo
from std.python import Python
from std.pathlib import Path

def download(url: String, dest: String) raises:
    var request = Python.import_module("urllib.request");
    request.urlretrieve(url, dest);

def main() raises:
    var url = "https://advent.mojolang.org/downloads/grid_temps.txt";
    var dest = "src/downloads/grid_temps.txt";
    download(url, dest);
    print("Downloaded file to ", dest);

    var log = Path("src/downloads/grid_temps.txt");
    var lines = log.read_text().splitlines();

    var rows = len(lines);
    var cols = lines[0].byte_length() / 2;
    var data = List[Int]();

    for line in lines:
        for i in range(0, line.byte_length(), 2):
            var pair = line[byte = i : i + 2];
            data.append(-Int(String(pair)));
```

Five lines of fourteen characters make a list of `5 * 7` temperatures. The minus sign is applied in code. The file stores magnitudes only. The list is row-major: row `r` starts at index `r * cols`.

## 2. Move between an index and a coordinate

The search thinks in rows and columns. The storage is one list. Two nested functions cross between them. `{imm}` captures `cols` and `data` as immutable references from `main`.

```mojo
    def index_to_coord(index: Int) {imm} -> Tuple[Int, Int]:
        return (index / cols, index % cols);

    def get_coord_data(row: Int, col: Int) {imm} -> Int:
        return data[row * cols + col];
```

Integer division finds the row. The remainder finds the column. `get_coord_data` does the reverse: `row * cols + col` is the list index.

## 3. Print the grid

`cool_indices` starts empty. `write_data` walks each row, right-aligns the value in four columns with `ascii_rjust`, and prints `*` when that coordinate is already in the list. Otherwise it prints a space, so the columns stay lined up.

```mojo
    var cool_indices: List[Tuple[Int, Int]] = [];

    def write_data() {imm data, imm cool_indices, imm}:
        var print_width = 4;
        for row in range(rows):
            for idx in range(row * cols, (row + 1) * cols):
                var item = data[idx];
                var col = idx % cols;
                print(t"{String(item).ascii_rjust(print_width)}", end="");
                if (row, col) in cool_indices:
                    print("*", end="");
                else:
                    print(t" ", end="");
            if row < rows - 1:
                print("");
        print();

    write_data();
    print();
```

The first call prints the raw grid. Nothing is marked yet. The same function prints the answer later, once `cool_indices` is filled.

## 4. Count warmer neighbors

A cell is a cool spot when most of its neighbors are warmer. Readings are negative, so warmer means closer to zero, and `>` still means warmer.

`radius = 1` is a 3 by 3 neighborhood. Dropping the center leaves eight neighbors. `half_count` is `4`, so `cooler > 4` means at least five of those eight are warmer.

```mojo
    var radius = 1;
    var count = (radius * 2 + 1) ** 2 - 1;
    var half_count = count / 2;

    for index in range(len(data)):
        var row, col  = index_to_coord(index);
        var cooler = 0;
        var spot = get_coord_data(row=row, col=col);

        if not (
            radius <= row < rows - radius and radius <= col < cols - radius
        ):
            continue;

        for dRow in range(row - radius, row + radius + 1):
            for dCol in range(col - radius, col + radius + 1):
                if dRow == row and dCol == col:
                    continue;
                var neighbor = get_coord_data(row=dRow, col=dCol);
                if neighbor > spot:
                    cooler += 1;

        if cooler > half_count:
            print(t"Cool spot: ({row}, {col})");
            cool_indices.append((row, col));
```

The outer loop visits every cell. The chained comparison skips the border, where a neighbor would fall off the grid. `x <= y < z` means `x <= y and y < z`. The inner loops visit the neighborhood and skip the cell itself. `cooler` counts warmer neighbors for that one cell.

The five cells that pass are `(2, 2)`, `(2, 3)`, `(2, 5)`, `(3, 2)`, and `(3, 3)`.

## 5. Print the marked grid

The coordinates live in `cool_indices`. The temperatures stay unchanged. Calling `write_data` again is the whole display step.

```mojo
    print();
    write_data();
```

The `*` marks sit on `-30` and `-22` in row 2, and on `-32` and `-31` in row 3, plus `-18` at column 5 of row 2.

## Topics covered

Downloading with `urllib.request`, a flat row-major grid, index and coordinate conversion, `{imm}` nested functions, `ascii_rjust`, chained comparisons, an 8-neighbor search, and reprinting the same grid after recording coordinates.
