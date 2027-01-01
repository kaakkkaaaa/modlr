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

# Step 2.4 "Try it": s04_ex1_bank_account.py ported to a Mojo struct.
# Each "CHANGE n" comment marks a place where the Python design had to change.
# Run from manual/: pixi run mojo run p02_structs_traits/exercises/s04_ex1_bank_account.mojo


# CHANGE 1: one typed error struct replaces the ValueError / InsufficientFunds
# class hierarchy. Callers tell the cases apart by `kind`, not by except clause.
@fieldwise_init
struct BankError(Copyable, Writable):
    var kind: String;
    var message: String;

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.kind, ": ", self.message);


# CHANGE 2: a history entry is a small struct, not an ad-hoc ("deposit", 500) tuple.
@fieldwise_init
struct Transaction(Copyable, Writable):
    var kind: String;
    var amount: Int;


# CHANGE 3: inheritance is gone. What SavingsAccount shared with BankAccount
# becomes a trait, and month_end() takes "any Account" instead of duck typing.
trait Account:
    def deposit(mut self, amount: Int) raises BankError: ...
    def withdraw(mut self, amount: Int) raises BankError: ...
    def apply_interest(mut self) raises BankError: ...


# CHANGE 4: every field is declared up front with a type. No `nickname` added later.
struct BankAccount(Account, Copyable, Equatable, Sized, Writable):
    # CHANGE 5: the class attribute becomes a compile-time constant. It cannot be
    # reassigned at runtime the way `BankAccount.interest_rate = 0.03` can, and
    # it is basis points (200 = 2%) so the maths stays in integer cents.
    comptime INTEREST_BPS = 200;

    var id: Int;
    var owner: String;
    var _balance: Int;                  # CHANGE 6: `_` is only a convention; Mojo has no private fields
    var history: List[Transaction];

    # CHANGE 7: no class-level _next_id counter (structs have no mutable shared
    # state), so the caller passes the id in. Bank below hands ids out.
    def __init__(out self, id: Int, owner: String, balance: Int = 0):
        self.id = id;
        self.owner = owner;
        self._balance = balance;
        self.history = [];
    
    # CHANGE 8: no @property. Reading the balance is a method call: acct.balance().
    def balance(self) -> Int:
        return self._balance;

    # CHANGE 9: methods that change the account take `mut self` and return
    # nothing. `return self` for chaining would hand back a copy, not the account.
    def deposit(mut self, amount: Int) raises BankError:
        if amount <= 0:
            raise BankError("ValueError", "deposit must be positive");
        self._balance += amount;
        self.history.append(Transaction("deposit", amount));
    
    def withdraw(mut self, amount: Int) raises BankError:
        if amount > self._balance:
            raise BankError(
                "InsufficientFunds",
                String(t"balance {self._balance}, asked {amount}"),
            );
        self._balance -= amount;
        self.history.append(Transaction("withdraw", amount));
    
    # CHANGE 10: `other` must be `mut` too, and argument exclusivity forbids
    # ann.transfer(ann, 100): one value cannot be passed as two `mut` arguments.
    def transfer(mut self, mut other: BankAccount, amount: Int) raises BankError:
        self.withdraw(amount);
        other.deposit(amount);
    
    def apply_interest(mut self) raises BankError:
        self.deposit(self._balance * Self.INTEREST_BPS // 10_000);
    
    # CHANGE 11: dunder methods are tied to traits: Sized for len(),
    # Equatable for ==, Writable (write_to) instead of __str__.
    def __len__(self) -> Int:
        return len(self.history);
    
    def __eq__(self, other: Self) -> Bool:
        return self.id == other.id;
    
    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "#", self.id, " ", self.owner, ": ",
            self._balance // 100, ".", String(self._balance % 100).ascii_rjust(2, "0"),
        );


# CHANGE 3 (continued): composition instead of `class SavingsAccount(BankAccount)`.
# Every method the trait needs is written out and forwards to the inner account.
struct SavingsAccount(Account, Writable):
    var inner: BankAccount;
    var limit: Int;

    def __init__(out self, var inner: BankAccount, limit: Int = 50_000):
        self.inner = inner^;
        self.limit = limit;
    
    def deposit(mut self, amount: Int) raises BankError:
        self.inner.deposit(amount);
    
    def withdraw(mut self, amount: Int) raises BankError:
        if amount > self.limit:
            raise BankError("ValueError", String(t"over the {self.limit} withdrawal limit"));
        self.inner.withdraw(amount);
    
    def apply_interest(mut self) raises BankError:
        self.inner.apply_interest();
    
    def write_to(self, mut writer: Some[Writer]):
        self.inner.write_to(writer);


# CHANGE 7 (continued): the id counter lives in a Bank value, and
# the @classmethod from_string becomes Bank.open_from().
struct Bank:
    var next_id: Int;

    def __init__(out self):
        self.next_id = 1;
    
    def open(mut self, owner: String, balance: Int = 0) -> BankAccount:
        var acct = BankAccount(self.next_id, owner, balance);
        self.next_id += 1;
        return acct^;
    
    # CHANGE 12: parsing can fail, so the signature says `raises`.
    # split() returns views, so String(...) makes owned copies.
    def open_from(mut self, text: String) raises -> BankAccount:
        var parts = text.split(":");
        if len(parts) != 2:
            raise Error(t"expected 'owner:cents', got '{text}'");
        return self.open(String(parts[0]), Int(String(parts[1])));


# CHANGE 3 (continued): generic over the trait. The compiler checks every
# call site, and each account type gets its own compiled version.
def month_end[A: Account](mut account: A) raises BankError:
    account.apply_interest();


def main() raises:
    var bank = Bank();
    var ann = bank.open("Ann", 10_000);
    var bob = bank.open_from("Bob:2500");

    ann.deposit(500);                # CHANGE 9: two calls instead of a chain
    ann.deposit(250);
    ann.transfer(bob, 3_000);
    try:
        bob.withdraw(1_000_000);
    except e:                        # `e` is a BankError, not a generic Exception
        print("Error:", e);

    # CHANGE 13: `var alias = ann;` does not compile ("cannot be implicitly
    # copied"). A copy must be asked for with .copy() and is independent;
    # Python-style aliasing (two names, one account) needs `ref`.
    var snapshot = ann.copy();
    ref alias = ann;
    alias.deposit(1);
    print(ann, "| history:", len(ann), "| snapshot still:", snapshot);

    var sav = SavingsAccount(bank.open("Cy", 100_000));
    try:
        sav.withdraw(60_000);
    except e:
        print("Error:", e);

    # CHANGE 14: a mixed tuple (ann, bob, sav) cannot be looped over, because
    # the element types differ. Each account goes through month_end separately.
    month_end(ann);
    month_end(bob);
    month_end(sav);
    print(ann);
    print(bob);
    print(sav);
    print("ann == bob:", ann == bob);