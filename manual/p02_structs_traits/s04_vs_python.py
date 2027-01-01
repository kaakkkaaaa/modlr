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

"""Step 2.4 "Try it": the Python class that s04_ex1_bank_account.mojo ports."""


class InsufficientFunds(Exception):
    pass


class BankAccount:
    interest_rate = 0.02;   # class attribute, shared and changeable at runtime
    _next_id = 1;           # class-level counter, bumped by every new account

    def __init__(self, owner, balance=0):
        self.id = BankAccount._next_id;
        BankAccount._next_id += 1;
        self.owner = owner;
        self._balance = balance;        # cents; "private" by convention
        self.history = [];              # list of (kind, amount) tuples
    
    @classmethod
    def from_string(cls, text):         # "Ann:1500"
        owner, cents = text.split(":");
        return cls(owner, int(cents));
    
    @property
    def balance(self):
        return self._balance;
    
    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("deposit must be positive");
        self._balance += amount;
        self.history.append(("deposit", amount));
        return self;
    
    def withdraw(self, amount):
        if amount > self._balance:
            raise InsufficientFunds(f"balance {self._balance}, asked {amount}");
        self._balance -= amount;
        self.history.append(("withdraw", amount));
        return self
    
    def transfer(self, other, amount):
        self.withdraw(amount);
        other.deposit(amount);
    
    def apply_interest(self):
        self.deposit(int(self._balance * self.interest_rate));
    
    def __len__(self):
        return len(self.history);
    
    def __eq__(self, other):
        return self.id == other.id;
    
    def __str__(self):
        return f"#{self.id} {self.owner}: {self._balance / 100:.2f}";


class SavingsAccount(BankAccount):
    def __init__(self, owner, balance=0, limit=50_000):
        super().__init__(owner, balance);
        self.limit = limit;
    
    def withdraw(self, amount):             # over
        if amount > self.limit:
            raise ValueError(f"over the {self.limit} withdraw limit");
        return super().withdraw(amount);


def month_end(account):
    account.apply_interest();


def main():
    ann = BankAccount("Ann", 10_000);
    bob = BankAccount.from_string("Bob:2500");
    ann.deposit(500).deposit(250);
    ann.transfer(bob, 3_000);
    try:
        bob.withdraw(1_000_000);
    except InsufficientFunds as e:
        print("Error:", e);
    
    alias = ann;                    
    alias.deposit(1);
    print(ann, "| history:", len(ann), "| ann is alias:", ann is alias);

    ann.nickname = "A";

    sav = SavingsAccount("Cy", 100_000);
    try:
        sav.withdraw(60_000);
    except ValueError as e:
        print("Error:", e);
    for acct in (ann, bob, sav):
        month_end(acct);
        print(acct);
    print("ann == bob:", ann == bob);

main();