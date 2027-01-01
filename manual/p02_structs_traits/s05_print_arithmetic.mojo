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

from std.math import sqrt


@fieldwise_init
struct Complex(
    Boolable,
    Equatable,
    TrivialRegisterPassable,
    Writable
):
    var re: Float64;
    var im: Float64;

    def __init__(out self, re: Float64):
        self.re = re;
        self.im = 0.0;

    # --- printing ---
    def write_to(self, mut writer: Some[Writer]):
        writer.write("(", self.re);
        if self.im < 0:
            writer.write(" - ", -self.im);
        else:
            writer.write(" + ", self.im);
        writer.write("i)");

    def write_repr_to(self, mut writer: Some[Writer]):
        t"Complex(re = {self.re}, im = {self.im})".write_to(writer);

    # --- unary ---
    def __pos__(self) -> Self:
        return self;
    
    def __neg__(self) -> Self:
        return Self(-self.re, -self.im);
    
    # --- binary, same type ---
    def __add__(self, rhs: Self) -> Self:
        return Self(self.re + rhs.re, self.im + rhs.im);
    
    def __sub__(self, rhs: Self) -> Self:
        return Self(self.re - rhs.re, self.im - rhs.im);
    
    def __mul__(self, rhs: Self) -> Self:
        return Self(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re
        );
    
    def squared_norm(self) -> Float64:
        return self.re * self.re + self.im * self.im;
    
    def norm(self) -> Float64:
        return sqrt(self.squared_norm());
    
    # --- binary, mixed type: forward and reverse ---
    def __add__(self, rhs: Float64) -> Self:
        return Self(self.re + rhs, self.im);
    
    def __radd__(self, lhs: Float64) -> Self:
        return Self(lhs + self.re, self.im);
    
    def __mul__(self, rhs: Float64) -> Self:
        return Self(self.re * rhs, self.im * rhs);
    
    def __rmul__(self, lhs: Float64) -> Self:
        return Self(lhs * self.re, lhs * self.im);
    
    # --- in-place ---
    def __iadd__(mut self, rhs: Self):
        self.re += rhs.re;
        self.im += rhs.im;
    
    def __iadd__(mut self, rhs: Float64):
        self. re += rhs;
    
    def __imul__(mut self, rhs: Float64):
        self.re *= rhs;
        self.im *= rhs;
    
    # --- Boolean context ---
    def __bool__(self) -> Bool:
        return self.re != 0.0 or self.im != 0.0;

    # --- subscripts ---
    def __getitem__(self, idx: Int) raises -> Float64:
        if idx == 0:
            return self.re;
        if idx == 1:
            return self.im;
        raise "index out of bounds";
    
    def __setitem__(mut self, idx: Int, value: Float64) raises:
        if idx == 0:
            self.re = value;
        if idx == 1:
            self.im = value;
        else:
            raise "index out of bounds";
    

def main() raises:
    var c1 = Complex(-1.2, 6.5);
    var c2 = Complex(3.14, -2.72);
    print(c1, repr(c2));
    print(-c1 + c2);
    print(c1 + c2, c1 * c2);
    print(c1 + 2.5, 2.5 + c1, 2.0 * c1);

    var c = Complex(1.0, -1.0);
    c += Complex(0.5, -0.5);
    c += 2.75;
    c *= 2.0;
    print(c);

    print(c1 == Complex(-1.2, 6.5), c1 != c2);
    print(Bool(Complex(0.0, 0.0)), Bool(c1));
    if c1:
        print("c1 is nonzero");
    
    var d = Complex(3.14);
    print(d[0], d[1]);
    d[1] = 42.0;
    print(d, d.norm());