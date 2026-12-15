/-
  LLMVerifyProofs.OrderedField
  ----------------------------
  Zero-dependency algebraic foundation for formal verification of `llm-verification`:
  1. `OrderedField R`: standard axioms of a linearly ordered field (satisfied by ℝ and ℚ).
  2. Derived order/field lemmas, `absR`, `maxR`, `minR`, natural embedding `ofNatR`, and finite sums `listSum` / `finSum`.
  3. Constructive consistency witness `Q` (exact rationals over `Int × {d : Nat // 0 < d}` modulo cross-multiplication),
     proving `instance : OrderedField Q` with ZERO `sorry` and ZERO custom axioms.
-/

namespace LLMVerifyProofs

class OrderedField (R : Type) where
  zero : R
  one : R
  add : R → R → R
  neg : R → R
  mul : R → R → R
  inv : R → R
  le : R → R → Prop
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm : ∀ a b, add a b = add b a
  zero_add : ∀ a, add zero a = a
  add_left_neg : ∀ a, add (neg a) a = zero
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b, mul a b = mul b a
  one_mul : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  zero_ne_one : zero ≠ one
  mul_inv_cancel : ∀ a, a ≠ zero → mul a (inv a) = one
  le_refl : ∀ a, le a a
  le_trans : ∀ {a b c}, le a b → le b c → le a c
  le_antisymm : ∀ {a b}, le a b → le b a → a = b
  le_total : ∀ a b, le a b ∨ le b a
  add_le_add_left : ∀ {a b} c, le a b → le (add c a) (add c b)
  mul_nonneg : ∀ {a b}, le zero a → le zero b → le zero (mul a b)
  leDec : ∀ a b, Decidable (le a b)

section FieldOps

variable {R : Type} [OrderedField R]

instance : Zero R := ⟨OrderedField.zero⟩
instance : One R := ⟨OrderedField.one⟩
instance : Add R := ⟨OrderedField.add⟩
instance : Neg R := ⟨OrderedField.neg⟩
instance : Sub R := ⟨fun a b => OrderedField.add a (OrderedField.neg b)⟩
instance : Mul R := ⟨OrderedField.mul⟩
instance : Div R := ⟨fun a b => OrderedField.mul a (OrderedField.inv b)⟩
instance : LE R := ⟨OrderedField.le⟩
instance : LT R := ⟨fun a b => OrderedField.le a b ∧ a ≠ b⟩
instance : DecidableRel (OrderedField.le (R := R)) := OrderedField.leDec
instance (a b : R) : Decidable (a ≤ b) := OrderedField.leDec a b

@[simp] theorem add_assoc_f (a b c : R) : (a + b) + c = a + (b + c) := OrderedField.add_assoc a b c
@[simp] theorem add_comm_f (a b : R) : a + b = b + a := OrderedField.add_comm a b
@[simp] theorem zero_add_f (a : R) : 0 + a = a := OrderedField.zero_add a
@[simp] theorem add_zero_f (a : R) : a + 0 = a := by rw [add_comm_f, zero_add_f]
@[simp] theorem add_left_neg_f (a : R) : -a + a = 0 := OrderedField.add_left_neg a
@[simp] theorem add_right_neg_f (a : R) : a + -a = 0 := by rw [add_comm_f, add_left_neg_f]
theorem sub_eq_add_neg (a b : R) : a - b = a + -b := rfl
@[simp] theorem sub_self_f (a : R) : a - a = 0 := add_right_neg_f a
@[simp] theorem sub_zero_f (a : R) : a - 0 = a := by
  have h : -(0 : R) = 0 := by
    have := add_right_neg_f (0 : R)
    rw [zero_add_f] at this; exact this
  rw [sub_eq_add_neg, h, add_zero_f]

@[simp] theorem mul_assoc_f (a b c : R) : (a * b) * c = a * (b * c) := OrderedField.mul_assoc a b c
@[simp] theorem mul_comm_f (a b : R) : a * b = b * a := OrderedField.mul_comm a b
@[simp] theorem one_mul_f (a : R) : 1 * a = a := OrderedField.one_mul a
@[simp] theorem mul_one_f (a : R) : a * 1 = a := by rw [mul_comm_f, one_mul_f]
theorem left_distrib_f (a b c : R) : a * (b + c) = a * b + a * c := OrderedField.left_distrib a b c
theorem right_distrib_f (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [mul_comm_f, left_distrib_f, mul_comm_f c a, mul_comm_f c b]

theorem add_left_cancel_f {a b c : R} (h : c + a = c + b) : a = b := by
  have h2 := congrArg (fun x => -c + x) h
  rw [← add_assoc_f, ← add_assoc_f, add_left_neg_f, zero_add_f, zero_add_f] at h2
  exact h2

theorem add_right_cancel_f {a b c : R} (h : a + c = b + c) : a = b := by
  rw [add_comm_f a c, add_comm_f b c] at h
  exact add_left_cancel_f h

@[simp] theorem neg_neg_f (a : R) : -(-a) = a := by
  apply add_right_cancel_f (c := -a)
  rw [add_left_neg_f, add_right_neg_f]

theorem neg_add_f (a b : R) : -(a + b) = -a + -b := by
  apply add_left_cancel_f (c := a + b)
  rw [add_right_neg_f]
  symm
  calc (a + b) + (-a + -b) = (a + -a) + (b + -b) := by
        rw [add_assoc_f, ← add_assoc_f b (-a) (-b), add_comm_f b (-a), add_assoc_f (-a) b (-b), ← add_assoc_f]
    _ = 0 + 0 := by rw [add_right_neg_f, add_right_neg_f]
    _ = 0 := zero_add_f 0

@[simp] theorem mul_zero_f (a : R) : a * 0 = 0 := by
  apply add_left_cancel_f (c := a * 0)
  rw [← left_distrib_f, add_zero_f, add_zero_f]

@[simp] theorem zero_mul_f (a : R) : 0 * a = 0 := by rw [mul_comm_f, mul_zero_f]

theorem mul_neg_f (a b : R) : a * (-b) = -(a * b) := by
  apply add_left_cancel_f (c := a * b)
  rw [← left_distrib_f, add_right_neg_f, mul_zero_f, add_right_neg_f]

theorem neg_mul_f (a b : R) : (-a) * b = -(a * b) := by
  rw [mul_comm_f, mul_neg_f, mul_comm_f]

theorem left_distrib_sub (a b c : R) : a * (b - c) = a * b - a * c := by
  rw [sub_eq_add_neg, left_distrib_f, mul_neg_f, ← sub_eq_add_neg]

theorem right_distrib_sub (a b c : R) : (a - b) * c = a * c - b * c := by
  rw [sub_eq_add_neg, right_distrib_f, neg_mul_f, ← sub_eq_add_neg]

theorem sub_add_cancel_f (a b : R) : (a - b) + b = a := by
  rw [sub_eq_add_neg, add_assoc_f, add_left_neg_f, add_zero_f]

theorem add_sub_cancel_f (a b : R) : (a + b) - b = a := by
  rw [sub_eq_add_neg, add_assoc_f, add_right_neg_f, add_zero_f]

theorem mul_inv_cancel_f {a : R} (ha : a ≠ 0) : a * OrderedField.inv a = 1 :=
  OrderedField.mul_inv_cancel a ha

theorem inv_mul_cancel_f {a : R} (ha : a ≠ 0) : OrderedField.inv a * a = 1 := by
  rw [mul_comm_f]; exact mul_inv_cancel_f ha

theorem div_self_f {a : R} (ha : a ≠ 0) : a / a = 1 := mul_inv_cancel_f ha

theorem div_mul_cancel_f (a : R) {b : R} (hb : b ≠ 0) : (a / b) * b = a := by
  show (a * OrderedField.inv b) * b = a
  rw [mul_assoc_f, inv_mul_cancel_f hb, mul_one_f]

theorem mul_div_cancel_left_f {a : R} (ha : a ≠ 0) (b : R) : (a * b) / a = b := by
  show (a * b) * OrderedField.inv a = b
  rw [mul_comm_f a b, mul_assoc_f, mul_inv_cancel_f ha, mul_one_f]

theorem div_add_div_same (a b c : R) : a / c + b / c = (a + b) / c := by
  show a * OrderedField.inv c + b * OrderedField.inv c = (a + b) * OrderedField.inv c
  rw [right_distrib_f]

theorem div_sub_div_same (a b c : R) : a / c - b / c = (a - b) / c := by
  show a * OrderedField.inv c - b * OrderedField.inv c = (a - b) * OrderedField.inv c
  rw [right_distrib_sub]

theorem mul_div_assoc_f (a b c : R) : a * (b / c) = (a * b) / c := by
  show a * (b * OrderedField.inv c) = (a * b) * OrderedField.inv c
  rw [mul_assoc_f]

theorem zero_div_f (a : R) : (0 : R) / a = 0 := by
  show (0 : R) * OrderedField.inv a = 0
  exact zero_mul_f _

theorem div_one_f (a : R) : a / 1 = a := by
  have h1 : (1 : R) ≠ 0 := fun h => OrderedField.zero_ne_one h.symm
  have hinv : OrderedField.inv (1 : R) = 1 := by
    have := mul_inv_cancel_f h1
    rw [one_mul_f] at this; exact this
  show a * OrderedField.inv 1 = a
  rw [hinv, mul_one_f]

theorem mul_ne_zero_f {a b : R} (ha : a ≠ 0) (hb : b ≠ 0) : a * b ≠ 0 := by
  intro hab
  have h1 := congrArg (fun x => OrderedField.inv a * x) hab
  rw [← mul_assoc_f, inv_mul_cancel_f ha, one_mul_f, mul_zero_f] at h1
  exact hb h1

theorem mul_div_mul_left_f {c : R} (hc : c ≠ 0) (a b : R) (hb : b ≠ 0) :
    (c * a) / (c * b) = a / b := by
  have hcb : c * b ≠ 0 := mul_ne_zero_f hc hb
  have hinv : OrderedField.inv (c * b) = OrderedField.inv b * OrderedField.inv c := by
    have hmul : (c * b) * (OrderedField.inv b * OrderedField.inv c) = 1 := by
      calc (c * b) * (OrderedField.inv b * OrderedField.inv c)
          = c * ((b * OrderedField.inv b) * OrderedField.inv c) := by
              rw [mul_assoc_f, mul_assoc_f]
        _ = c * (1 * OrderedField.inv c) := by rw [mul_inv_cancel_f hb]
        _ = c * OrderedField.inv c := by rw [one_mul_f]
        _ = 1 := mul_inv_cancel_f hc
    have hmul2 : (c * b) * OrderedField.inv (c * b) = 1 := mul_inv_cancel_f hcb
    have eq1 : (c * b) * OrderedField.inv (c * b) = (c * b) * (OrderedField.inv b * OrderedField.inv c) :=
      hmul2.trans hmul.symm
    have eq2 := congrArg (fun x => OrderedField.inv (c * b) * x) eq1
    have hL : OrderedField.inv (c * b) * ((c * b) * OrderedField.inv (c * b)) = OrderedField.inv (c * b) := by
      rw [← mul_assoc_f, inv_mul_cancel_f hcb, one_mul_f]
    have hR : OrderedField.inv (c * b) * ((c * b) * (OrderedField.inv b * OrderedField.inv c)) =
              OrderedField.inv b * OrderedField.inv c := by
      rw [← mul_assoc_f, inv_mul_cancel_f hcb, one_mul_f]
    exact hL.symm.trans (eq2.trans hR)
  show (c * a) * OrderedField.inv (c * b) = a * OrderedField.inv b
  rw [hinv]
  calc (c * a) * (OrderedField.inv b * OrderedField.inv c)
      = (a * OrderedField.inv b) * (c * OrderedField.inv c) := by
          rw [mul_comm_f c a, mul_assoc_f a c, ← mul_assoc_f c (OrderedField.inv b),
              mul_comm_f c (OrderedField.inv b), mul_assoc_f (OrderedField.inv b) c, ← mul_assoc_f]
    _ = (a * OrderedField.inv b) * 1 := by rw [mul_inv_cancel_f hc]
    _ = a * OrderedField.inv b := mul_one_f _

-- Order lemmas
theorem le_refl_f (a : R) : a ≤ a := OrderedField.le_refl a
theorem le_trans_f {a b c : R} (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c := OrderedField.le_trans h1 h2
theorem le_antisymm_f {a b : R} (h1 : a ≤ b) (h2 : b ≤ a) : a = b := OrderedField.le_antisymm h1 h2
theorem le_total_f (a b : R) : a ≤ b ∨ b ≤ a := OrderedField.le_total a b

theorem add_le_add_left_f {a b : R} (c : R) (h : a ≤ b) : c + a ≤ c + b :=
  OrderedField.add_le_add_left c h

theorem add_le_add_right_f {a b : R} (c : R) (h : a ≤ b) : a + c ≤ b + c := by
  rw [add_comm_f a c, add_comm_f b c]; exact add_le_add_left_f c h

theorem add_le_add_f {a b c d : R} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  le_trans_f (add_le_add_right_f c h1) (add_le_add_left_f b h2)

theorem sub_nonneg_of_le {a b : R} (h : b ≤ a) : (0 : R) ≤ a - b := by
  have h1 := add_le_add_right_f (-b) h
  rw [add_right_neg_f] at h1
  exact h1

theorem le_of_sub_nonneg {a b : R} (h : (0 : R) ≤ a - b) : b ≤ a := by
  have h1 := add_le_add_right_f b h
  rw [zero_add_f, sub_add_cancel_f] at h1
  exact h1

theorem neg_le_neg_f {a b : R} (h : a ≤ b) : -b ≤ -a := by
  have h4 := add_le_add_left_f (-b) (sub_nonneg_of_le h)
  rw [add_zero_f, sub_eq_add_neg, ← add_assoc_f, add_left_neg_f, zero_add_f] at h4
  exact h4

theorem neg_nonneg_of_nonpos {a : R} (h : a ≤ 0) : (0 : R) ≤ -a := by
  have h1 := neg_le_neg_f h
  have hz : -(0 : R) = 0 := by
    have := add_right_neg_f (0 : R); rw [zero_add_f] at this; exact this
  rw [hz] at h1; exact h1

theorem mul_nonneg_f {a b : R} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b :=
  OrderedField.mul_nonneg ha hb

theorem mul_le_mul_of_nonneg_left_f {a b c : R} (h : a ≤ b) (hc : 0 ≤ c) : c * a ≤ c * b := by
  apply le_of_sub_nonneg
  rw [← left_distrib_sub]
  exact mul_nonneg_f hc (sub_nonneg_of_le h)

theorem mul_le_mul_of_nonneg_right_f {a b c : R} (h : a ≤ b) (hc : 0 ≤ c) : a * c ≤ b * c := by
  rw [mul_comm_f a c, mul_comm_f b c]
  exact mul_le_mul_of_nonneg_left_f h hc

theorem zero_le_one_f : (0 : R) ≤ 1 := by
  rcases le_total_f (0 : R) 1 with h | h
  · exact h
  · have hneg : (0 : R) ≤ -1 := neg_nonneg_of_nonpos h
    have hsq := mul_nonneg_f hneg hneg
    rw [neg_mul_f, mul_neg_f, neg_neg_f, one_mul_f] at hsq
    exact hsq

theorem zero_lt_one_f : (0 : R) < 1 := ⟨zero_le_one_f, OrderedField.zero_ne_one⟩

theorem inv_nonneg_of_pos {a : R} (ha : (0 : R) < a) : 0 ≤ OrderedField.inv a := by
  rcases le_total_f (0 : R) (OrderedField.inv a) with h | h
  · exact h
  · have hneg : 0 ≤ -OrderedField.inv a := neg_nonneg_of_nonpos h
    have hm := mul_nonneg_f ha.1 hneg
    rw [mul_neg_f, mul_inv_cancel_f ha.2.symm] at hm
    have hle : (1 : R) ≤ 0 := by
      have := add_le_add_left_f (1 : R) hm
      rw [add_zero_f, add_right_neg_f] at this; exact this
    exact False.elim (OrderedField.zero_ne_one (le_antisymm_f zero_le_one_f hle))

theorem inv_pos_of_pos {a : R} (ha : (0 : R) < a) : (0 : R) < OrderedField.inv a := by
  refine ⟨inv_nonneg_of_pos ha, ?_⟩
  intro h0
  have h1 := mul_inv_cancel_f ha.2.symm
  rw [← h0, mul_zero_f] at h1
  exact OrderedField.zero_ne_one h1

theorem div_nonneg_f {a b : R} (ha : 0 ≤ a) (hb : (0 : R) < b) : 0 ≤ a / b :=
  mul_nonneg_f ha (inv_nonneg_of_pos hb)

theorem div_le_div_of_pos_right {a b c : R} (h : a ≤ b) (hc : (0 : R) < c) : a / c ≤ b / c :=
  mul_le_mul_of_nonneg_right_f h (inv_nonneg_of_pos hc)

theorem lt_of_le_of_lt_f {a b c : R} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  refine ⟨le_trans_f h1 h2.1, ?_⟩
  intro heq; rw [heq] at h1; exact h2.2 (le_antisymm_f h2.1 h1)

theorem lt_of_lt_of_le_f {a b c : R} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  refine ⟨le_trans_f h1.1 h2, ?_⟩
  intro heq; rw [← heq] at h2; exact h1.2 (le_antisymm_f h1.1 h2)

theorem add_pos_of_pos_of_nonneg {a b : R} (ha : (0 : R) < a) (hb : 0 ≤ b) : (0 : R) < a + b := by
  have h1 : a ≤ a + b := by
    have := add_le_add_left_f a hb; rw [add_zero_f] at this; exact this
  exact lt_of_lt_of_le_f ha h1

theorem mul_pos_f {a b : R} (ha : (0 : R) < a) (hb : (0 : R) < b) : (0 : R) < a * b :=
  ⟨mul_nonneg_f ha.1 hb.1, (mul_ne_zero_f ha.2.symm hb.2.symm).symm⟩

-- Natural number embedding into R
def ofNatR : Nat → R
  | 0 => 0
  | n + 1 => ofNatR n + 1

@[simp] theorem ofNatR_zero : ofNatR (R := R) 0 = 0 := rfl
@[simp] theorem ofNatR_one : ofNatR (R := R) 1 = 1 := zero_add_f 1
@[simp] theorem ofNatR_succ (n : Nat) : ofNatR (R := R) (n + 1) = ofNatR n + 1 := rfl

theorem ofNatR_add (m n : Nat) : ofNatR (R := R) (m + n) = ofNatR m + ofNatR n := by
  induction n with
  | zero => simp [ofNatR]
  | succ n ih =>
    rw [Nat.add_succ, ofNatR_succ, ih, ofNatR_succ, add_assoc_f]

theorem ofNatR_mul (m n : Nat) : ofNatR (R := R) (m * n) = ofNatR m * ofNatR n := by
  induction n with
  | zero => simp [ofNatR]
  | succ n ih =>
    rw [Nat.mul_succ, ofNatR_add, ih, ofNatR_succ, left_distrib_f, mul_one_f]

theorem ofNatR_nonneg (n : Nat) : (0 : R) ≤ ofNatR n := by
  induction n with
  | zero => exact le_refl_f 0
  | succ n ih =>
    rw [ofNatR_succ]
    have h := add_le_add_f ih zero_le_one_f
    rw [add_zero_f] at h; exact h

theorem ofNatR_pos {n : Nat} (hn : 0 < n) : (0 : R) < ofNatR n := by
  cases n with
  | zero => exact False.elim (Nat.lt_irrefl 0 hn)
  | succ k =>
    rw [ofNatR_succ, add_comm_f]
    exact add_pos_of_pos_of_nonneg zero_lt_one_f (ofNatR_nonneg k)

theorem ofNatR_le_of_le {m n : Nat} (h : m ≤ n) : ofNatR (R := R) m ≤ ofNatR n := by
  have hd : ∃ d, n = m + d := ⟨n - m, (Nat.add_sub_of_le h).symm⟩
  rcases hd with ⟨d, rfl⟩
  rw [ofNatR_add]
  have h0 := add_le_add_left_f (ofNatR (R := R) m) (ofNatR_nonneg d)
  rw [add_zero_f] at h0; exact h0

theorem ofNatR_lt_of_lt {m n : Nat} (h : m < n) : ofNatR (R := R) m < ofNatR n := by
  have hd : ∃ d, n = m + (d + 1) := ⟨n - m - 1, by omega⟩
  rcases hd with ⟨d, rfl⟩
  rw [ofNatR_add]
  have hp : (0 : R) < ofNatR (d + 1) := ofNatR_pos (Nat.succ_pos d)
  refine ⟨?_, ?_⟩
  · have := add_le_add_left_f (ofNatR (R := R) m) hp.1; rw [add_zero_f] at this; exact this
  · intro heq
    have h0 : ofNatR (R := R) m + 0 = ofNatR (R := R) m + ofNatR (d + 1) := by
      rw [add_zero_f]; exact heq
    exact hp.2 (add_left_cancel_f h0)

-- Computable max/min/abs in any linearly ordered field with decidable order
def maxR (a b : R) : R :=
  if a ≤ b then b else a

def minR (a b : R) : R :=
  if a ≤ b then a else b

def absR (a : R) : R := maxR a (-a)

theorem le_maxR_left (a b : R) : a ≤ maxR a b := by
  unfold maxR
  by_cases h : a ≤ b
  · simp [h]
  · simp [h, le_refl_f]

theorem le_maxR_right (a b : R) : b ≤ maxR a b := by
  unfold maxR
  by_cases h : a ≤ b
  · simp [h, le_refl_f]
  · simp [h]
    rcases le_total_f a b with hab | hba
    · exact False.elim (h hab)
    · exact hba

theorem maxR_le {a b c : R} (ha : a ≤ c) (hb : b ≤ c) : maxR a b ≤ c := by
  unfold maxR
  by_cases h : a ≤ b
  · simp [h, hb]
  · simp [h, ha]

theorem minR_le_left (a b : R) : minR a b ≤ a := by
  unfold minR
  by_cases h : a ≤ b
  · simp [h, le_refl_f]
  · simp [h]
    rcases le_total_f a b with hab | hba
    · exact False.elim (h hab)
    · exact hba

theorem minR_le_right (a b : R) : minR a b ≤ b := by
  unfold minR
  by_cases h : a ≤ b
  · simp [h]
  · simp [h, le_refl_f]

theorem le_minR {a b c : R} (ha : c ≤ a) (hb : c ≤ b) : c ≤ minR a b := by
  unfold minR
  by_cases h : a ≤ b
  · simp [h, ha]
  · simp [h, hb]

theorem absR_nonneg (a : R) : (0 : R) ≤ absR a := by
  unfold absR
  rcases le_total_f (0 : R) a with h | h
  · exact le_trans_f h (le_maxR_left a (-a))
  · exact le_trans_f (neg_nonneg_of_nonpos h) (le_maxR_right a (-a))

@[simp] theorem absR_zero : absR (0 : R) = 0 := by
  have hz : -(0 : R) = 0 := by
    have := add_right_neg_f (0 : R); rw [zero_add_f] at this; exact this
  unfold absR maxR
  simp [hz, le_refl_f]

-- Finite sums over lists and `0..n-1`
def listSum : List R → R
  | [] => 0
  | x :: xs => x + listSum xs

@[simp] theorem listSum_nil : listSum ([] : List R) = 0 := rfl
@[simp] theorem listSum_cons (x : R) (xs : List R) : listSum (x :: xs) = x + listSum xs := rfl

theorem listSum_append (xs ys : List R) : listSum (xs ++ ys) = listSum xs + listSum ys := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.cons_append, listSum_cons, ih, add_assoc_f]

theorem listSum_nonneg {xs : List R} (h : ∀ x ∈ xs, (0 : R) ≤ x) : 0 ≤ listSum xs := by
  induction xs with
  | nil => exact le_refl_f 0
  | cons x xs ih =>
    have hx := h x (by simp)
    have hxs := ih (fun y hy => h y (by simp [hy]))
    have hs := add_le_add_f hx hxs
    rw [add_zero_f] at hs; exact hs

theorem listSum_map_add {α : Type} (l : List α) (f g : α → R) :
    listSum (l.map (fun x => f x + g x)) = listSum (l.map f) + listSum (l.map g) := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, listSum_cons, ih]
    calc (f a + g a) + (listSum (l.map f) + listSum (l.map g))
        = (f a + listSum (l.map f)) + (g a + listSum (l.map g)) := by
            rw [add_assoc_f, ← add_assoc_f (g a), add_comm_f (g a) (listSum (l.map f)),
                add_assoc_f (listSum (l.map f)), ← add_assoc_f]

theorem listSum_map_mul_left {α : Type} (l : List α) (c : R) (f : α → R) :
    listSum (l.map (fun x => c * f x)) = c * listSum (l.map f) := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, listSum_cons, ih, left_distrib_f]

theorem listSum_map_mul_right {α : Type} (l : List α) (f : α → R) (c : R) :
    listSum (l.map (fun x => f x * c)) = listSum (l.map f) * c := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.map_cons, listSum_cons, ih, right_distrib_f]

theorem listSum_map_le {α : Type} (l : List α) (f g : α → R) (h : ∀ x ∈ l, f x ≤ g x) :
    listSum (l.map f) ≤ listSum (l.map g) := by
  induction l with
  | nil => exact le_refl_f 0
  | cons a l ih =>
    simp only [List.map_cons, listSum_cons]
    exact add_le_add_f (h a (by simp)) (ih (fun x hx => h x (by simp [hx])))

theorem listSum_map_const {α : Type} (l : List α) (c : R) :
    listSum (l.map (fun _ => c)) = ofNatR l.length * c := by
  induction l with
  | nil => simp
  | cons _ l ih =>
    simp only [List.map_cons, listSum_cons, List.length_cons, ih, ofNatR_succ, right_distrib_f, one_mul_f, add_comm_f]

def finSum (f : Nat → R) : Nat → R
  | 0 => 0
  | n + 1 => finSum f n + f n

@[simp] theorem finSum_zero (f : Nat → R) : finSum f 0 = 0 := rfl
@[simp] theorem finSum_succ (f : Nat → R) (n : Nat) : finSum f (n + 1) = finSum f n + f n := rfl

theorem finSum_nonneg (f : Nat → R) (n : Nat) (h : ∀ k, k < n → (0 : R) ≤ f k) : 0 ≤ finSum f n := by
  induction n with
  | zero => exact le_refl_f 0
  | succ n ih =>
    have h1 := ih (fun k hk => h k (Nat.lt_succ_of_lt hk))
    have h2 := h n (Nat.lt_succ_self n)
    have hs := add_le_add_f h1 h2
    rw [add_zero_f] at hs; exact hs

end FieldOps

/-!
## Constructive Consistency Witness: Exact Rationals `Q`
Proves `OrderedField` is constructively inhabited (zero custom axioms, zero `sorry`).
-/

structure QRep where
  num : Int
  den : Nat
  den_pos : 0 < den

private def qEquiv (a b : QRep) : Prop :=
  a.num * (b.den : Int) = b.num * (a.den : Int)

private theorem qEquiv_refl (a : QRep) : qEquiv a a := rfl

private theorem qEquiv_symm {a b : QRep} (h : qEquiv a b) : qEquiv b a := h.symm

private theorem qEquiv_trans {a b c : QRep} (h1 : qEquiv a b) (h2 : qEquiv b c) : qEquiv a c := by
  unfold qEquiv at *
  have hb : (b.den : Int) ≠ 0 := by have := b.den_pos; omega
  have hmul : (a.num * (c.den : Int)) * (b.den : Int) = (c.num * (a.den : Int)) * (b.den : Int) := by
    calc (a.num * (c.den : Int)) * (b.den : Int)
        = (a.num * (b.den : Int)) * (c.den : Int) := by grind
      _ = (b.num * (a.den : Int)) * (c.den : Int) := by rw [h1]
      _ = (b.num * (c.den : Int)) * (a.den : Int) := by grind
      _ = (c.num * (b.den : Int)) * (a.den : Int) := by rw [h2]
      _ = (c.num * (a.den : Int)) * (b.den : Int) := by grind
  exact Int.eq_of_mul_eq_mul_right hb hmul

private instance qSetoid : Setoid QRep where
  r := qEquiv
  iseqv := ⟨qEquiv_refl, qEquiv_symm, qEquiv_trans⟩

def Q : Type := Quotient qSetoid

private def qMk (n : Int) (d : Nat) (hd : 0 < d) : Q := Quotient.mk qSetoid ⟨n, d, hd⟩
private def qZero : Q := qMk 0 1 (by omega)
private def qOne : Q := qMk 1 1 (by omega)

private def qAddRep (a b : QRep) : QRep :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

private def qNegRep (a : QRep) : QRep := ⟨-a.num, a.den, a.den_pos⟩

private def qMulRep (a b : QRep) : QRep :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.den_pos b.den_pos⟩

private def qInvRep (a : QRep) : QRep :=
  if h : a.num > 0 then ⟨(a.den : Int), a.num.natAbs, by omega⟩
  else if h2 : a.num < 0 then ⟨-(a.den : Int), a.num.natAbs, by omega⟩
  else ⟨0, 1, by omega⟩

private def qLeRep (a b : QRep) : Prop :=
  a.num * (b.den : Int) ≤ b.num * (a.den : Int)

private def qAdd : Q → Q → Q :=
  Quotient.lift₂ (fun a b => Quotient.mk qSetoid (qAddRep a b)) fun a1 b1 a2 b2 ha hb => by
    apply Quotient.sound
    show (a1.num * b1.den + b1.num * a1.den) * ((a2.den * b2.den : Nat) : Int) =
         (a2.num * b2.den + b2.num * a2.den) * ((a1.den * b1.den : Nat) : Int)
    have ha' : a1.num * a2.den = a2.num * a1.den := ha
    have hb' : b1.num * b2.den = b2.num * b1.den := hb
    push_cast
    grind

private def qNeg : Q → Q :=
  Quotient.lift (fun a => Quotient.mk qSetoid (qNegRep a)) fun a b h => by
    apply Quotient.sound
    show (-a.num) * b.den = (-b.num) * a.den
    have h' : a.num * b.den = b.num * a.den := h
    grind

private def qMul : Q → Q → Q :=
  Quotient.lift₂ (fun a b => Quotient.mk qSetoid (qMulRep a b)) fun a1 b1 a2 b2 ha hb => by
    apply Quotient.sound
    show (a1.num * b1.num) * ((a2.den * b2.den : Nat) : Int) =
         (a2.num * b2.num) * ((a1.den * b1.den : Nat) : Int)
    have ha' : a1.num * a2.den = a2.num * a1.den := ha
    have hb' : b1.num * b2.den = b2.num * b1.den := hb
    push_cast
    grind

private theorem qInvRep_compat {a b : QRep} (h : qEquiv a b) : qEquiv (qInvRep a) (qInvRep b) := by
  unfold qEquiv at h
  have had : (a.den : Int) > 0 := by have := a.den_pos; omega
  have hbd : (b.den : Int) > 0 := by have := b.den_pos; omega
  unfold qInvRep qEquiv
  by_cases ha : a.num > 0
  · have hb : b.num > 0 := by
      have hp : a.num * (b.den : Int) > 0 := Int.mul_pos ha hbd
      rw [h] at hp
      by_cases hbn : b.num > 0
      · exact hbn
      · have : b.num * (a.den : Int) ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (by omega)
        omega
    simp only [ha, hb, ↓reduceDIte]
    have haa : (a.num.natAbs : Int) = a.num := by omega
    have hba : (b.num.natAbs : Int) = b.num := by omega
    rw [haa, hba]; grind
  · by_cases ha2 : a.num < 0
    · have hb1 : ¬(b.num > 0) := by
        intro hbp
        have hp : b.num * (a.den : Int) > 0 := Int.mul_pos hbp had
        have hn : a.num * (b.den : Int) < 0 := Int.mul_neg_of_neg_of_pos ha2 hbd
        omega
      have hb2 : b.num < 0 := by
        have hn : a.num * (b.den : Int) < 0 := Int.mul_neg_of_neg_of_pos ha2 hbd
        rw [h] at hn
        by_cases hbn : b.num < 0
        · exact hbn
        · have : b.num * (a.den : Int) ≥ 0 := Int.mul_nonneg (by omega) (by omega)
          omega
      simp only [ha, ha2, hb1, hb2, ↓reduceDIte]
      have haa : (a.num.natAbs : Int) = -a.num := by omega
      have hba : (b.num.natAbs : Int) = -b.num := by omega
      rw [haa, hba]; grind
    · have haz : a.num = 0 := by omega
      have hbz : b.num = 0 := by
        rw [haz, Int.zero_mul] at h
        have : b.num * (a.den : Int) = 0 := h.symm
        rcases Int.mul_eq_zero.mp this with h1 | h2
        · exact h1
        · omega
      simp [haz, hbz]

private def qInv : Q → Q :=
  Quotient.lift (fun a => Quotient.mk qSetoid (qInvRep a)) fun _ _ h =>
    Quotient.sound (qInvRep_compat h)

private theorem qLeRep_compat {a1 b1 a2 b2 : QRep} (ha : qEquiv a1 a2) (hb : qEquiv b1 b2) :
    qLeRep a1 b1 ↔ qLeRep a2 b2 := by
  have ha' : a1.num * (a2.den : Int) = a2.num * (a1.den : Int) := ha
  have hb' : b1.num * (b2.den : Int) = b2.num * (b1.den : Int) := hb
  have hd1 : (0 : Int) < (a1.den : Int) * (b1.den : Int) := Int.mul_pos (by have := a1.den_pos; omega) (by have := b1.den_pos; omega)
  have hd2 : (0 : Int) < (a2.den : Int) * (b2.den : Int) := Int.mul_pos (by have := a2.den_pos; omega) (by have := b2.den_pos; omega)
  have hL : (a1.num * (b1.den : Int)) * ((a2.den : Int) * (b2.den : Int)) =
            (a2.num * (b2.den : Int)) * ((a1.den : Int) * (b1.den : Int)) := by
    calc (a1.num * (b1.den : Int)) * ((a2.den : Int) * (b2.den : Int))
        = (a1.num * (a2.den : Int)) * ((b1.den : Int) * (b2.den : Int)) := by grind
      _ = (a2.num * (a1.den : Int)) * ((b1.den : Int) * (b2.den : Int)) := by rw [ha']
      _ = (a2.num * (b2.den : Int)) * ((a1.den : Int) * (b1.den : Int)) := by grind
  have hR : (b1.num * (a1.den : Int)) * ((a2.den : Int) * (b2.den : Int)) =
            (b2.num * (a2.den : Int)) * ((a1.den : Int) * (b1.den : Int)) := by
    calc (b1.num * (a1.den : Int)) * ((a2.den : Int) * (b2.den : Int))
        = (b1.num * (b2.den : Int)) * ((a1.den : Int) * (a2.den : Int)) := by grind
      _ = (b2.num * (b1.den : Int)) * ((a1.den : Int) * (a2.den : Int)) := by rw [hb']
      _ = (b2.num * (a2.den : Int)) * ((a1.den : Int) * (b1.den : Int)) := by grind
  unfold qLeRep
  constructor
  · intro h1
    have hmul := Int.mul_le_mul_of_nonneg_right h1 (show (0 : Int) ≤ (a2.den : Int) * (b2.den : Int) by omega)
    rw [hL, hR] at hmul
    exact Int.le_of_mul_le_mul_right hmul hd1
  · intro h2
    have hmul := Int.mul_le_mul_of_nonneg_right h2 (show (0 : Int) ≤ (a1.den : Int) * (b1.den : Int) by omega)
    rw [← hL, ← hR] at hmul
    exact Int.le_of_mul_le_mul_right hmul hd2

private def qLe : Q → Q → Prop :=
  Quotient.lift₂ qLeRep fun _ _ _ _ ha hb => propext (qLeRep_compat ha hb)

private def qLeBool : Q → Q → Bool :=
  Quotient.lift₂ (fun a b => decide (a.num * (b.den : Int) ≤ b.num * (a.den : Int))) fun a1 b1 a2 b2 ha hb => by
    have hiff : a1.num * (b1.den : Int) ≤ b1.num * (a1.den : Int) ↔
                a2.num * (b2.den : Int) ≤ b2.num * (a2.den : Int) := qLeRep_compat ha hb
    by_cases h1 : a1.num * (b1.den : Int) ≤ b1.num * (a1.den : Int)
    · have h2 : a2.num * (b2.den : Int) ≤ b2.num * (a2.den : Int) := hiff.mp h1
      simp [h1, h2]
    · have h2 : ¬(a2.num * (b2.den : Int) ≤ b2.num * (a2.den : Int)) := fun hc => h1 (hiff.mpr hc)
      simp [h1, h2]

private theorem qLeBool_iff (a b : Q) : qLeBool a b = true ↔ qLe a b := by
  refine Quotient.inductionOn₂ a b fun a b => ?_
  show decide (a.num * (b.den : Int) ≤ b.num * (a.den : Int)) = true ↔
       a.num * (b.den : Int) ≤ b.num * (a.den : Int)
  exact decide_eq_true_iff

private def qLeDec (a b : Q) : Decidable (qLe a b) :=
  if h : qLeBool a b = true then
    isTrue ((qLeBool_iff a b).mp h)
  else
    isFalse (fun hle => h ((qLeBool_iff a b).mpr hle))

/-- Construct an exact rational `n / d` (`d > 0`) in `Q`. -/
def qOfIntDen (n : Int) (d : Nat) (hd : 0 < d) : Q :=
  let g := n.natAbs.gcd d
  have hg : 0 < g := Nat.gcd_pos_of_pos_right _ hd
  have hd' : 0 < d / g := Nat.div_pos (Nat.le_of_dvd hd (Nat.gcd_dvd_right _ _)) hg
  Quotient.mk qSetoid ⟨n / (g : Int), d / g, hd'⟩

private def qNormPair (a : QRep) : Int × Nat :=
  if a.num = 0 then (0, 1)
  else
    let g := a.num.natAbs.gcd a.den
    (a.num / (g : Int), a.den / g)

private theorem nat_eq_of_coprime_mul_eq {a1 d1 a2 d2 : Nat}
    (hc1 : Nat.gcd a1 d1 = 1) (hc2 : Nat.gcd a2 d2 = 1)
    (hd1 : 0 < d1) (hd2 : 0 < d2) (hmul : a1 * d2 = a2 * d1) :
    a1 = a2 ∧ d1 = d2 := by
  have h1 : d1 ∣ a1 * d2 := ⟨a2, by rw [hmul, Nat.mul_comm]⟩
  have h1' : d1 ∣ d2 := (Nat.Coprime.symm hc1).dvd_of_dvd_mul_left h1
  have h2 : d2 ∣ a2 * d1 := ⟨a1, by rw [← hmul, Nat.mul_comm]⟩
  have h2' : d2 ∣ d1 := (Nat.Coprime.symm hc2).dvd_of_dvd_mul_left h2
  have hd_eq : d1 = d2 := Nat.dvd_antisymm h1' h2'
  subst hd_eq
  have ha_eq : a1 = a2 := Nat.eq_of_mul_eq_mul_right hd1 hmul
  exact ⟨ha_eq, rfl⟩

private theorem qNormPair_compat {a b : QRep} (h : qEquiv a b) :
    qNormPair a = qNormPair b := by
  have h' : a.num * (b.den : Int) = b.num * (a.den : Int) := h
  have had : (0 : Int) < a.den := by have := a.den_pos; omega
  have hbd : (0 : Int) < b.den := by have := b.den_pos; omega
  unfold qNormPair
  by_cases haz : a.num = 0
  · have hbz : b.num = 0 := by
      rw [haz, Int.zero_mul] at h'
      rcases Int.mul_eq_zero.mp h'.symm with h1 | h2
      · exact h1
      · omega
    simp [haz, hbz]
  · have hbz : b.num ≠ 0 := by
      intro hb0
      rw [hb0, Int.zero_mul] at h'
      rcases Int.mul_eq_zero.mp h' with h1 | h2
      · exact haz h1
      · omega
    simp only [haz, hbz, ↓reduceIte]
    let ga := a.num.natAbs.gcd a.den
    let gb := b.num.natAbs.gcd b.den
    have hga : 0 < ga := Nat.gcd_pos_of_pos_right _ a.den_pos
    have hgb : 0 < gb := Nat.gcd_pos_of_pos_right _ b.den_pos
    have hda_dvd : ga ∣ a.den := Nat.gcd_dvd_right _ _
    have hdb_dvd : gb ∣ b.den := Nat.gcd_dvd_right _ _
    have hna_dvd : ga ∣ a.num.natAbs := Nat.gcd_dvd_left _ _
    have hnb_dvd : gb ∣ b.num.natAbs := Nat.gcd_dvd_left _ _
    have hd1 : 0 < a.den / ga := Nat.div_pos (Nat.le_of_dvd a.den_pos hda_dvd) hga
    have hd2 : 0 < b.den / gb := Nat.div_pos (Nat.le_of_dvd b.den_pos hdb_dvd) hgb
    have hc1 : Nat.gcd (a.num.natAbs / ga) (a.den / ga) = 1 :=
      Nat.coprime_div_gcd_div_gcd hga
    have hc2 : Nat.gcd (b.num.natAbs / gb) (b.den / gb) = 1 :=
      Nat.coprime_div_gcd_div_gcd hgb
    have habs_mul : a.num.natAbs * b.den = b.num.natAbs * a.den := by
      have hm := congrArg Int.natAbs h'
      simpa [Int.natAbs_mul] using hm
    have hred_mul : (a.num.natAbs / ga) * (b.den / gb) = (b.num.natAbs / gb) * (a.den / ga) := by
      have hscale : ((a.num.natAbs / ga) * (b.den / gb)) * (ga * gb) =
                    ((b.num.natAbs / gb) * (a.den / ga)) * (ga * gb) := by
        have e1 : (a.num.natAbs / ga) * ga = a.num.natAbs := Nat.div_mul_cancel hna_dvd
        have e2 : (b.den / gb) * gb = b.den := Nat.div_mul_cancel hdb_dvd
        have e3 : (b.num.natAbs / gb) * gb = b.num.natAbs := Nat.div_mul_cancel hnb_dvd
        have e4 : (a.den / ga) * ga = a.den := Nat.div_mul_cancel hda_dvd
        calc ((a.num.natAbs / ga) * (b.den / gb)) * (ga * gb)
            = ((a.num.natAbs / ga) * ga) * ((b.den / gb) * gb) := by grind
          _ = a.num.natAbs * b.den := by rw [e1, e2]
          _ = b.num.natAbs * a.den := habs_mul
          _ = ((b.num.natAbs / gb) * gb) * ((a.den / ga) * ga) := by rw [e3, e4]
          _ = ((b.num.natAbs / gb) * (a.den / ga)) * (ga * gb) := by grind
      exact Nat.eq_of_mul_eq_mul_right (Nat.mul_pos hga hgb) hscale
    rcases nat_eq_of_coprime_mul_eq hc1 hc2 hd1 hd2 hred_mul with ⟨habs_eq, hden_eq⟩
    have hsign_pos : a.num > 0 ↔ b.num > 0 := by
      constructor
      · intro hap
        have hp : a.num * (b.den : Int) > 0 := Int.mul_pos hap hbd
        rw [h'] at hp
        by_cases hbp : b.num > 0
        · exact hbp
        · have : b.num * (a.den : Int) ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (by omega)
          omega
      · intro hbp
        have hp : b.num * (a.den : Int) > 0 := Int.mul_pos hbp had
        rw [← h'] at hp
        by_cases hap : a.num > 0
        · exact hap
        · have : a.num * (b.den : Int) ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (by omega)
          omega
    have hnum_eq : a.num / (ga : Int) = b.num / (gb : Int) := by
      have ha_dvd_i : (ga : Int) ∣ a.num := Int.ofNat_dvd_left.mpr hna_dvd
      have hb_dvd_i : (gb : Int) ∣ b.num := Int.ofNat_dvd_left.mpr hnb_dvd
      have ha_abs : (a.num / (ga : Int)).natAbs = a.num.natAbs / ga := by
        rw [Int.natAbs_ediv_of_dvd ha_dvd_i]; rfl
      have hb_abs : (b.num / (gb : Int)).natAbs = b.num.natAbs / gb := by
        rw [Int.natAbs_ediv_of_dvd hb_dvd_i]; rfl
      have habs_div : (a.num / (ga : Int)).natAbs = (b.num / (gb : Int)).natAbs := by
        rw [ha_abs, hb_abs, habs_eq]
      by_cases hap : a.num > 0
      · have hbp : b.num > 0 := hsign_pos.mp hap
        have hpa : a.num / (ga : Int) ≥ 0 := Int.ediv_nonneg (by omega) (by omega)
        have hpb : b.num / (gb : Int) ≥ 0 := Int.ediv_nonneg (by omega) (by omega)
        omega
      · have hbn : b.num < 0 := by
          have := mt hsign_pos.mpr hap; omega
        have han : a.num < 0 := by omega
        have hna : a.num / (ga : Int) ≤ 0 := by
          have h1 : (a.num / (ga : Int)) * (ga : Int) = a.num := Int.ediv_mul_cancel ha_dvd_i
          by_cases hc : a.num / (ga : Int) ≤ 0
          · exact hc
          · have : (a.num / (ga : Int)) * (ga : Int) > 0 := Int.mul_pos (by omega) (by omega)
            omega
        have hnb : b.num / (gb : Int) ≤ 0 := by
          have h1 : (b.num / (gb : Int)) * (gb : Int) = b.num := Int.ediv_mul_cancel hb_dvd_i
          by_cases hc : b.num / (gb : Int) ≤ 0
          · exact hc
          · have : (b.num / (gb : Int)) * (gb : Int) > 0 := Int.mul_pos (by omega) (by omega)
            omega
        omega
    exact Prod.ext hnum_eq hden_eq

/-- Extract the unique reduced `(numerator, denominator)` pair from any exact rational `q : Q`. -/
def qToPair : Q → Int × Nat :=
  Quotient.lift qNormPair fun _ _ h => qNormPair_compat h

instance : OrderedField Q where
  zero := qZero
  one := qOne
  add := qAdd
  neg := qNeg
  mul := qMul
  inv := qInv
  le := qLe
  leDec := qLeDec
  add_assoc a b c := by
    refine Quotient.inductionOn₃ a b c fun a b c => Quotient.sound ?_
    show ((a.num * b.den + b.num * a.den) * c.den + c.num * ((a.den * b.den : Nat) : Int)) *
          ((a.den * (b.den * c.den) : Nat) : Int) =
         (a.num * ((b.den * c.den : Nat) : Int) + (b.num * c.den + c.num * b.den) * a.den) *
          (((a.den * b.den) * c.den : Nat) : Int)
    push_cast; grind
  add_comm a b := by
    refine Quotient.inductionOn₂ a b fun a b => Quotient.sound ?_
    show (a.num * b.den + b.num * a.den) * ((b.den * a.den : Nat) : Int) =
         (b.num * a.den + a.num * b.den) * ((a.den * b.den : Nat) : Int)
    push_cast; grind
  zero_add a := by
    refine Quotient.inductionOn a fun a => Quotient.sound ?_
    show (0 * a.den + a.num * 1) * a.den = a.num * ((1 * a.den : Nat) : Int)
    push_cast; grind
  add_left_neg a := by
    refine Quotient.inductionOn a fun a => Quotient.sound ?_
    show ((-a.num) * a.den + a.num * a.den) * 1 = 0 * ((a.den * a.den : Nat) : Int)
    push_cast; grind
  mul_assoc a b c := by
    refine Quotient.inductionOn₃ a b c fun a b c => Quotient.sound ?_
    show ((a.num * b.num) * c.num) * ((a.den * (b.den * c.den) : Nat) : Int) =
         (a.num * (b.num * c.num)) * (((a.den * b.den) * c.den : Nat) : Int)
    push_cast; grind
  mul_comm a b := by
    refine Quotient.inductionOn₂ a b fun a b => Quotient.sound ?_
    show (a.num * b.num) * ((b.den * a.den : Nat) : Int) =
         (b.num * a.num) * ((a.den * b.den : Nat) : Int)
    push_cast; grind
  one_mul a := by
    refine Quotient.inductionOn a fun a => Quotient.sound ?_
    show (1 * a.num) * a.den = a.num * ((1 * a.den : Nat) : Int)
    push_cast; grind
  left_distrib a b c := by
    refine Quotient.inductionOn₃ a b c fun a b c => Quotient.sound ?_
    show (a.num * (b.num * c.den + c.num * b.den)) * (((a.den * b.den) * (a.den * c.den) : Nat) : Int) =
         ((a.num * b.num) * ((a.den * c.den : Nat) : Int) + (a.num * c.num) * ((a.den * b.den : Nat) : Int)) *
          ((a.den * (b.den * c.den) : Nat) : Int)
    push_cast; grind
  zero_ne_one := by
    intro h
    have hq : qEquiv ⟨0, 1, by omega⟩ ⟨1, 1, by omega⟩ := Quotient.exact h
    change (0 : Int) * (1 : Nat) = (1 : Int) * (1 : Nat) at hq
    omega
  mul_inv_cancel a ha := by
    refine Quotient.inductionOn a (fun a ha => Quotient.sound ?_) ha
    have hnz : a.num ≠ 0 := by
      intro hz
      apply ha
      apply Quotient.sound
      show a.num * (1 : Nat) = 0 * (a.den : Int)
      omega
    show (qMulRep a (qInvRep a)).num * ((1 : Nat) : Int) = (1 : Int) * ((qMulRep a (qInvRep a)).den : Int)
    unfold qMulRep qInvRep
    by_cases hp : a.num > 0
    · simp only [hp, ↓reduceDIte]
      have haa : (a.num.natAbs : Int) = a.num := by omega
      push_cast; rw [haa]; grind
    · have hn : a.num < 0 := by omega
      simp only [hp, hn, ↓reduceDIte]
      have haa : (a.num.natAbs : Int) = -a.num := by omega
      push_cast; rw [haa]; grind
  le_refl a := Quotient.inductionOn a fun a => Int.le_refl _
  le_trans {a b c} h1 h2 := by
    refine Quotient.inductionOn₃ a b c (fun a b c h1 h2 => ?_) h1 h2
    show a.num * c.den ≤ c.num * a.den
    have h1' : a.num * b.den ≤ b.num * a.den := h1
    have h2' : b.num * c.den ≤ c.num * b.den := h2
    have hbd : (0 : Int) < b.den := by have := b.den_pos; omega
    have m1 := Int.mul_le_mul_of_nonneg_right h1' (show (0 : Int) ≤ c.den by have := c.den_pos; omega)
    have m2 := Int.mul_le_mul_of_nonneg_right h2' (show (0 : Int) ≤ a.den by have := a.den_pos; omega)
    have m3 : (a.num * c.den) * b.den ≤ (c.num * a.den) * b.den := by grind
    exact Int.le_of_mul_le_mul_right m3 hbd
  le_antisymm {a b} h1 h2 := by
    refine Quotient.inductionOn₂ a b (fun a b h1 h2 => Quotient.sound ?_) h1 h2
    have h1' : a.num * b.den ≤ b.num * a.den := h1
    have h2' : b.num * a.den ≤ a.num * b.den := h2
    show a.num * b.den = b.num * a.den
    omega
  le_total a b := by
    refine Quotient.inductionOn₂ a b fun a b => ?_
    show a.num * b.den ≤ b.num * a.den ∨ b.num * a.den ≤ a.num * b.den
    omega
  add_le_add_left {a b} c h := by
    refine Quotient.inductionOn₃ a b c (fun a b c h => ?_) h
    have h' : a.num * b.den ≤ b.num * a.den := h
    show (c.num * a.den + a.num * c.den) * ((c.den * b.den : Nat) : Int) ≤
         (c.num * b.den + b.num * c.den) * ((c.den * a.den : Nat) : Int)
    have hc2 : (0 : Int) ≤ (c.den : Int) * (c.den : Int) :=
      Int.mul_nonneg (by have := c.den_pos; omega) (by have := c.den_pos; omega)
    have m := Int.mul_le_mul_of_nonneg_right h' hc2
    push_cast; grind
  mul_nonneg {a b} ha hb := by
    refine Quotient.inductionOn₂ a b (fun a b ha hb => ?_) ha hb
    have ha' : (0 : Int) * a.den ≤ a.num * 1 := ha
    have hb' : (0 : Int) * b.den ≤ b.num * 1 := hb
    show (0 : Int) * ((a.den * b.den : Nat) : Int) ≤ (a.num * b.num) * 1
    have h1 : (0 : Int) ≤ a.num := by omega
    have h2 : (0 : Int) ≤ b.num := by omega
    have hm := Int.mul_nonneg h1 h2
    push_cast; grind

end LLMVerifyProofs
