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

from std.pathlib import Path;

# Scan for the numbers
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

def main() raises:
    var log = Path("src/downloads/temp_log.txt");
    var text = log.read_text();
    var lines = text.splitlines();
    print(text);

    var found = extract_ints(text);
    print(t"found: {found}");

    # Which numbers do you want?
    var day_numbers = List[Int]();
    for i in range(0, len(found), 3):
        day_numbers.append(found[i]);
    print(t"day numbers: {day_numbers}");

    # Check your work
    var expected = [i for i in range(1, len(lines) + 1)];
    print(t"complete, in order: {day_numbers == expected}");  # True if they match

    # Push it: a reading with a decimal
    print(t"scanned: {extract_ints(String(lines[0]))}");

    var entry = lines[0].strip();
    var temp_field = entry.split(": ")[1].split(", ")[0];
    var reading = Float64(temp_field.removesuffix("F"));
    print(t"reading: {reading}");