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

from std.pathlib import Path
from std.python import Python
from std.python.numpy import copy_to_numpy_array, from_numpy_array
from std.ffi import OwnedDLHandle, c_int, c_double


def download(url: String, dest: String) raises:
    var request = Python.import_module("urllib.request");
    request.urlretrieve(url, dest);


def main() raises:
    # Download the data
    var url = "https://advent.mojolang.org/downloads/station_reports.txt";
    var dest = "src/downloads/station_reports.txt";
    download(url, dest);
    print("Downloaded file to ", dest);

    var log = Path("src/downloads/station_reports.txt");
    var lines = log.read_text().splitlines();

    var days: List[Int64] = [];
    var readings: List[Float64] = [];

    for line in lines:
        # ['Station 3', 'Day 0', '06:00', '-22.3C', 'Clear']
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

            # Station 3 bakes in solar loading between 10:00 and 14:00
            if Float64(10) <= Float64(hourString) < Float64(14):
                temperature -= 1.5;
            
            readings.append(temperature);

        except e:
            print(t"Unable to convert text to data: {e}");
    
    print("Warming report");
    print(t"Readings:    {len(readings)} (Station 3 only)");  # Four readings

    var truth_string = lambda (b: Bool) -> String: ("Yes" if b else "No");

    try:
        var np = Python.import_module("numpy");
        var xs = copy_to_numpy_array(days);
        var ys = copy_to_numpy_array(readings);

        var fit = np.polyfit(xs, ys, 1);
        var slope = Float64(py=fit[0]);

        print(t"Trend:       {round(slope, 2)} C/day");  # ~1.91, rising
        print(t"Warming?:    {truth_string(slope > 0)}");  # Yes
    except:
        print("numpy not found. Add it with `pixi add numpy`.");


    try:
        var blas = OwnedDLHandle(
            "/System/Library/Frameworks/Accelerate.framework/Accelerate"
        );

        # unsafe_ptr() carries the list's element origin, not the list value.
        comptime origin = origin_of(readings)._get_owned_interior["element"];

        # cblas_dasum(count, x, stride) sums |x| in one C call
        var dasum = blas.borrow().get_function[
            def(
                c_int, Pointer[c_double, origin], c_int,
            ) thin abi(.c) -> c_double
        ]("cblas_dasum");

        var total = dasum(c_int(len(readings)), readings.unsafe_ptr(), c_int(1));
        var mean = total / Float64(len(readings));

        # Every Station 3 reading is below zero, so the magnitude sum
        # negates back to the real mean
        print(t"Season mean: {round(-mean, 2)}");
    except:
        print("BLAS not found.");