# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, kaakkkaaaa. All rights reserved.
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

@fieldwise_init
struct Version(Comparable, ImplicitlyCopyable, Writable):
    var major: Int;
    var minor: Int;
    var patch: Int;

    def __lt__(self, other: Self) -> Bool:
        if self.major != other.major:
            return self.major < other.major
        if self.minor != other.minor:
            return self.minor < other.minor;
        return self.patch < other.patch;
    
    # __eq__ comes from Equatable's reflection default (all fields Equatable).
    # Comparable then gives us <=, >, >= and != for free.

    def write_to(self, mut writer: Some[Writer]):
        writer.write("v", self.major, ".", self.minor, ".", self.patch);


@fieldwise_init
struct Row(Writable):
    var values: List[Int];

    def __len__(self) -> Int:
        return len(self.values);
    
    def __getitem__(self, idx: Int) -> Int:
        return self.values[idx];
    
    def __getitem__(self, span: Slice) -> Self:
        var start: Int;
        var end: Int;
        var step: Int;
        start, end, step = span.indices(len(self.values));
        var out: List[Int] = [];
        for i in range(start, end, step):
            out.append(self.values[i]);
        return Self(out^);

    def __setitem__(mut self, idx: Int, value: Int):
        var i = idx + len(self.values) if idx < 0 else idx;
        self.values[i] = value;
        

def main():
    var a = Version(1, 4, 0);
    var b = Version(1, 10, 0);
    print(a < b, a <= b, a > b, a >= b, a == b, a != b);
    print(a, b);

    var r = Row([10, 20, 30, 40, 50]);
    print(r[1], r[1:4], r[::2], r[-2:]);