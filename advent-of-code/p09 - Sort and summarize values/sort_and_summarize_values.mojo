# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

from std.python import Python
from std.pathlib import Path
from std.collections import Set
from std.builtin.sort import sort

def download(url: String, dest: String) raises:
    var request = Python.import_module("urllib.request");
    request.urlretrieve(url, dest);

def main() raises:
    var url = "https://advent.mojolang.org/downloads/station_reports.txt";
    var dest = "src/downloads/station_reports.txt";
    download(url, dest);
    print("Downloaded file to ", dest);

    # The situation report
    var log = Path("src/downloads/station_reports.txt");
    var lines = log.read_text().splitlines();

    var labels = List[String]();
    var readings : List[Float64] = [];

    for line in lines:
        # ['Station 3', 'Day 0', '06:00', '-18.2C', 'Clear']
        var fields = line.split(", ");
        labels.append(String(t"{fields[0]}, {fields[1]}, {fields[2]}"));
        readings.append(Float64(fields[3].removesuffix("C")));
    
    var count = len(readings);
    print(t"{count} readings");

    var ordered = readings.copy();
    sort(ordered);
    print(t"sorted: {ordered}");
    # [-41.7, -32.0, -31.5, -30.1, -29.0, -28.4, -24.0, -23.1, -22.3, -22.3,
    #  -21.7, -21.0, -20.5, -18.5, -18.2]
    print(t"coldest: {ordered[0]}, warmest: {ordered[count - 1]}");

    print(t"top 3 warmest: {ordered[(count - 3):]}");

    var total: Float64 = 0.0;
    for r in readings:
        total += r;
    
    print(t"average: {round(total / Float64(count), 1)}");

    var extreme = [r for r in readings if r < -30.0];
    print(t"extreme readings: {extreme}");

    for label, r in zip(labels, readings):
        print(t"{label}: {r}");

    var max_value = Float64.MIN  # -inf, so any reading beats it
    var min_value = Float64.MAX  # +inf, so any reading undercuts it

    for r in readings:
        if r > max_value:
            max_value = r;
        if r < min_value:
            min_value = r;

    try:
        var min_index = readings.index(min_value);
        print(t"Coldest reading: {labels[min_index]} at {min_value}°C");
        var max_index = readings.index(max_value);
        print(t"Warmest reading: {labels[max_index]} at {max_value}°C");
    except e:
        print(e);
    