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
struct Point(Copyable, Writable):
    var x: Int;
    var y: Int;


@fieldwise_init
struct Token(ImplicitlyCopyable, Writable):
    var kind: Int;
    var start: Int;


def main():
    var p = Point(1, 2);
    var q = Point(y=20, x=10);      # keyword arguments work too
    print(p, q);

    var p2 = p.copy();
    p2.x = 99;                      # explicit copy (Copyable)
    print(p, p2);

    var p3 = p^;                    # transfer: p is no longer usable
    print(p3);

    var t = Token(1, 0);
    var t2 = t;                     # implicit copy (ImplicitlyCopyable)
    t2.start = 5;
    print(t, t2);