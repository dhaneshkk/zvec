/-
  VisionGuard360 search guarantees (core Lean 4, no Mathlib).

  The re-ID query "everyone who matched this person in the last W seconds,
  on these cameras, in this zone" is the list filter `query` below. Scores
  are similarities scaled to integers (×10^6) so everything is decidable.
  The notebook runs the same predicate in Python against zvec's results
  (differential test), so the proofs bind to what the database returns.
-/
namespace VG360

structure Det where
  ts     : Int   -- unix seconds
  camera : Nat
  zone   : Nat
  score  : Int   -- similarity × 10^6
  deriving Repr, DecidableEq

/-- Detection timestamp lies in the closed window [now - w, now]. -/
def inWindow (now w ts : Int) : Bool :=
  decide (now - w ≤ ts) && decide (ts ≤ now)

/-- The full predicate pushed down to zvec as a filter + score threshold. -/
def hit (now w : Int) (cams : List Nat) (zone : Nat) (thr : Int)
    (d : Det) : Bool :=
  inWindow now w d.ts && cams.contains d.camera && d.zone == zone &&
    decide (thr ≤ d.score)

def query (now w : Int) (cams : List Nat) (zone : Nat) (thr : Int)
    (ds : List Det) : List Det :=
  ds.filter (hit now w cams zone thr)

/-- The predicate, stated as a plain proposition. -/
def Spec (now w : Int) (cams : List Nat) (zone : Nat) (thr : Int)
    (d : Det) : Prop :=
  now - w ≤ d.ts ∧ d.ts ≤ now ∧ d.camera ∈ cams ∧ d.zone = zone ∧ thr ≤ d.score

theorem hit_iff (now w : Int) (cams : List Nat) (zone : Nat) (thr : Int)
    (d : Det) : hit now w cams zone thr d = true ↔ Spec now w cams zone thr d := by
  simp [hit, inWindow, Spec, List.elem_iff, and_assoc]

/-- Soundness: every returned detection satisfies the spec. -/
theorem query_sound {now w : Int} {cams : List Nat} {zone : Nat} {thr : Int}
    {ds : List Det} {d : Det} (h : d ∈ query now w cams zone thr ds) :
    Spec now w cams zone thr d := by
  unfold query at h
  rw [List.mem_filter] at h
  exact (hit_iff now w cams zone thr d).mp h.2

/-- Completeness: no stored detection that satisfies the spec is dropped. -/
theorem query_complete {now w : Int} {cams : List Nat} {zone : Nat} {thr : Int}
    {ds : List Det} {d : Det} (hd : d ∈ ds) (hs : Spec now w cams zone thr d) :
    d ∈ query now w cams zone thr ds := by
  unfold query
  rw [List.mem_filter]
  exact ⟨hd, (hit_iff now w cams zone thr d).mpr hs⟩

/-- Raising the similarity threshold can only remove hit. -/
theorem threshold_monotone {now w : Int} {cams : List Nat} {zone : Nat}
    {t₁ t₂ : Int} {ds : List Det} {d : Det} (ht : t₁ ≤ t₂)
    (h : d ∈ query now w cams zone t₂ ds) : d ∈ query now w cams zone t₁ ds := by
  have hs := query_sound h
  obtain ⟨h1, h2, h3, h4, h5⟩ := hs
  exact query_complete (List.mem_filter.mp h).1 ⟨h1, h2, h3, h4, Int.le_trans ht h5⟩

/-- Shrinking the time window can only remove hit. -/
theorem window_monotone {now w₁ w₂ : Int} {cams : List Nat} {zone : Nat}
    {thr : Int} {ds : List Det} {d : Det} (hw : w₁ ≤ w₂)
    (h : d ∈ query now w₁ cams zone thr ds) : d ∈ query now w₂ cams zone thr ds := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := query_sound h
  exact query_complete (List.mem_filter.mp h).1 ⟨by omega, h2, h3, h4, h5⟩

theorem query_length_le (now w : Int) (cams : List Nat) (zone : Nat) (thr : Int)
    (ds : List Det) : (query now w cams zone thr ds).length ≤ ds.length :=
  List.length_filter_le _ _

/-! ### Confusion matrix used for the MCC metric -/

structure Conf where
  tp : Nat
  fp : Nat
  tn : Nat
  fn : Nat
  deriving Repr, DecidableEq

def Conf.add (c : Conf) : Bool × Bool → Conf
  | (true,  true)  => { c with tp := c.tp + 1 }
  | (true,  false) => { c with fp := c.fp + 1 }
  | (false, false) => { c with tn := c.tn + 1 }
  | (false, true)  => { c with fn := c.fn + 1 }

/-- Tally (predicted, actual) pairs. -/
def tally : List (Bool × Bool) → Conf
  | []      => ⟨0, 0, 0, 0⟩
  | p :: ps => (tally ps).add p

def Conf.total (c : Conf) : Nat := c.tp + c.fp + c.tn + c.fn

/-- Every evaluated pair lands in exactly one cell. -/
theorem tally_total (xs : List (Bool × Bool)) : (tally xs).total = xs.length := by
  induction xs with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨a, b⟩ := p
    cases a <;> cases b <;>
      simp only [tally, Conf.add, Conf.total, List.length_cons] at * <;> omega

/-- A classifier that is always right has no false positives or negatives,
    so the MCC numerator tp·tn − fp·fn equals tp·tn ≥ 0. -/
theorem tally_perfect (xs : List (Bool × Bool)) (h : ∀ p ∈ xs, p.1 = p.2) :
    (tally xs).fp = 0 ∧ (tally xs).fn = 0 := by
  induction xs with
  | nil => exact ⟨rfl, rfl⟩
  | cons p ps ih =>
    have hp := h p (List.mem_cons_self _ _)
    have ih' := ih (fun q hq => h q (List.mem_cons_of_mem _ hq))
    obtain ⟨a, b⟩ := p
    simp only at hp
    subst hp
    cases a <;> simp only [tally, Conf.add] <;> exact ih'

def mccNumerator (c : Conf) : Int := (c.tp : Int) * c.tn - (c.fp : Int) * c.fn

theorem mccNumerator_perfect_nonneg (xs : List (Bool × Bool))
    (h : ∀ p ∈ xs, p.1 = p.2) : 0 ≤ mccNumerator (tally xs) := by
  obtain ⟨hfp, hfn⟩ := tally_perfect xs h
  simp only [mccNumerator, hfp, hfn, Int.ofNat_zero, Int.mul_zero, Int.sub_zero]
  exact Int.mul_nonneg (Int.ofNat_nonneg _) (Int.ofNat_nonneg _)

end VG360
