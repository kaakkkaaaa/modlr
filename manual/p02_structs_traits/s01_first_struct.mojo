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

struct MyPair:
    var first: Int;
    var second: Int;

    def __init__(out self, first: Int, second: Int):
        self.first = first;
        self.second = second;


def main():
    var mine = MyPair(2, 4);
    print(mine.first, mine.second);
    mine.first = 10;
    print(mine.first + mine.second);