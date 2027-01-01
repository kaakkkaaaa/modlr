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
struct Counter(Writable):
    var name: String;
    var count: Int;

    comptime MAX_COUNT = 3;

    def __init__(out self, name: String):
        self.name = name;
        self.count = 0;
    
    def is_full(self) -> Bool:
        return self.count >= Self.MAX_COUNT;
    
    def increment(mut self):
        if not self.is_full():
            self.count += 1;
    
    @staticmethod
    def describe():
        print("A Counter stops at", Counter.MAX_COUNT);


def bump_twice(mut c: Counter):
    c.increment();
    c.increment();


def main():
    Counter.describe();
    var c = Counter("clicks");
    c.increment();
    print(c);
    bump_twice(c);
    print(c, "full:", c.is_full());
    var d = Counter("other", 7);        # the @fieldwise_init initializer
    var e: Counter = {"braces"};        # initializer list: type from context
    print(e);