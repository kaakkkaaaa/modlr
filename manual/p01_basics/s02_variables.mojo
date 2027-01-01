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

comptime MAX_USERS = 100;

def lexical_scopes():
    var num = 1;
    var dig = 1;
    if num == 1:
        print("num: ", num);
        var num = 2;
        print("num: ", num);
        dig = 2;
    print("num:", num);
    print("dig:", dig);

def main():
    var a = 5;
    var b: Float64 = 3.14;
    var c: String;
    c = "Late Init";
    print(a, b, c);

    a = 6;
    print(a);

    var parity: String;
    if a % 2 == 0:
        parity = "even";
    else:
        parity = "odd";
    print(parity);

    print("max users: ", MAX_USERS);
    lexical_scopes();