<!--
  SPDX-License-Identifier: MIT
  Copyright (c) 2026 Maifee Ul Asad
-->

# MUA Engine — physics

> Author: **Maifee Ul Asad** · License: **MIT**

Collision detection and rigid-body dynamics.

---

## Why this is a separate repository

Risk R4 in the
[risk register](https://github.com/MUAEngine/docs/blob/main/analysis/07-risk-register.md):
the prior-art survey found no permissively licensed, GPU-friendly physics core.
PhysX is Nvidia-controlled and C++-heavy; Jolt and Rapier are credible but
CPU-oriented; writing a complete one is a multi-year project.

So physics lives **outside the engine**, as something an application opts into.
That is R4's entire mitigation: the choice can change — to Rapier, to Jolt
behind a C shim, to something else — without touching the engine. An engine
with physics welded into its core has made that decision permanently.

## What it does

Discrete rigid-body simulation with spheres and axis-aligned boxes: gravity,
collision response with restitution, positional correction, a uniform-grid
broad phase, raycasts and sphere overlap queries.

Enough for projectiles, debris, props and gameplay queries. **52 tests.**

```bash
make test
```

## What it does not do

Listed because discovering these later is more expensive than reading them now.

| Missing | Consequence |
|---------|-------------|
| Convex hulls and meshes | Only spheres and boxes collide |
| Oriented boxes | A rotated crate collides as if unrotated |
| Continuous collision | A fast body can pass through a thin wall |
| Constraints and joints | No hinges, ragdolls or motors |
| Oriented box collision | A rotating box still *collides* as its axis-aligned extent |
| Box-box contact manifolds | One point per pair, so a stack of crates rocks where spheres do not |

## Contacts are warm-started

Each contact's accumulated normal impulse is cached by body pair and carried
into the next frame. A contact that has been holding weight for a hundred
frames starts the next frame already knowing roughly how much force that
takes, instead of rediscovering it from zero and over-correcting on the way.

The cache also remembers each contact's **normal**, so a reversal can be
rejected — a persistent contact does not reverse direction in one frame, so a
reversal is the geometry being read wrong rather than the body having come
from the other side.

## The dense-pile "instability" was a wrong diagnosis

For three rounds of work this repository carried a failing test called
`a_dense_pile_is_not_yet_stable`, and a table of measurements explaining it:

| Change | Result |
|--------|--------|
| Velocity iterations 8 → 16 → 32 → 64 | Failed at **exactly** step 2786, every time |
| Position iterations 4 → 8 → 16 → 32 | Plateaued at ~2,772 |
| Baumgarte bias added | **Worse** — 1,825, because the bias injects energy nothing removes |

The reasoning drawn from that was sound as far as it went: a failure
bit-identical across a 16× range of solver effort is not a convergence limit.
The conclusion — that it was geometric, in the sphere-inside-box path — was
wrong, and the measurements could not have revealed it, because **the failing
body was never inside the floor.**

Printing its position took one minute and ended the question. At the moment of
failure it was at **x = 100.7**, on a floor that ends at x = 100. It had slid
off the edge and was falling, correctly, through empty space. The test asserted
`y > -5.0` and read "fell off the world" as "sank through the floor".

On a floor wide enough that nothing can leave it, the same sixty spheres hold
for 3,000 steps while their kinetic energy decays monotonically to near zero.
The solver was never the problem.

**Why they slide:** there is no friction, so a body keeps whatever lateral
velocity the pile's collapse gave it. Sixty spheres landing on each other turn
potential energy into lateral motion, and a frictionless pile pancakes and
spreads — in this scene, to a radius of 121 units before damping alone stops
it. That is correct for the physics as implemented, and it is `Body::friction`
that changes it, not the solver.

The test now asserts what the solver is actually responsible for — nothing
sinks, and the energy goes down — and it **passes**. The whole history above is
kept in a comment on it. A wrong diagnosis that survived three rounds of
measurement is worth more written down than deleted.

## Friction

Coulomb friction, solved per contact right after its normal impulse and warm
started across frames like the normal impulse is.

| Decision | Why |
|----------|-----|
| Solved **after** the normal impulse, not before | The limit is `mu` times the normal impulse; using last pass's value lags a frame, visible as a body creeping on the step it lands |
| The **accumulated** tangential impulse is clamped, not each delta | Same reason as the normal impulse: a pass must be able to undo a previous over-estimate, or a sliding body ratchets toward a stop it never reaches |
| Stored as a **vector** in the contact plane | Two scalars would need a tangent basis stored and kept consistent across frames for warm starting to mean anything; with no angular terms the vector carries the same information |
| Combined as the **geometric mean** | Rubber on ice is ice. An average — the obvious thing to write — would not give that |
| **No normal impulse means no friction** | A contact that is not being pressed cannot resist sliding. Without the check, a body sticks to a wall it is merely brushing past |

What it changed in the pile above:

| | Frictionless | With friction |
|---|---|---|
| Spread after 3,000 steps | **121.2** units | **6.3** units |
| Kinetic energy at 3,000 steps | 0.002, still decaying | **0.0000** by step 500 |

It is **sliding friction only.** Nothing in this solver rotates, so a sphere on
a slope slides to a stop rather than rolling. That is the missing angular
dynamics, not a friction bug.

## The broad phase was not culling at all

Sizing grid cells from the *largest* body is the obvious way to keep a big body
from spanning many cells. It is also how a 200-unit floor produced **283-unit
cells**, which put an entire scene in one cell and turned the grid into a
brute-force loop wearing a hash map. The sixty-sphere pile was testing all
**1,830** pairs, silently, for as long as the grid has existed.

Cells are now sized from the **median** body, and a body spanning more than 64
cells at that size is kept out of the grid entirely, in a list that pairs
against everything. For a floor that is not a concession: everything in the
scene really is a candidate against the floor, and the grid should spend its
effort on the bodies that are genuinely spread out.

The same pile now produces **fewer than 400** candidate pairs, 60 of which are
the unavoidable floor pairs.

## Spheres roll

Contacts carry a **point**, not just a normal and a depth. An impulse applied
there produces a torque — `omega += I⁻¹ (r × J)` — and that offset is the whole
difference between a sphere that slides and one that rolls.

| Decision | Why |
|----------|-----|
| The **effective mass** along a contact includes the angular terms | Without them a glancing impulse at the rim is as hard to apply as one through the centre, which is wrong in the direction that makes stacks jitter |
| Friction is solved at the contact point too | That is the coupling: friction below the centre spins a sliding ball up until `v = omega × r`, and then the spin carries it |
| The inertia tensor rotates with the body | `R I⁻¹ Rᵀ`, computed by rotating the vector into body space and back rather than forming the matrix |
| A **sphere's** inertia does not depend on its orientation | Which is exactly why rolling here is exact, and a tumbling crate is not |
| Orientation integrates first-order and renormalizes | `q += ½ ω ⊗ q dt`. Wrong by `O(dt²)` for a fast spin; an exact exponential map costs a trig call per body per step and buys accuracy nothing here can see |
| **Rolling resistance**, limited by the normal impulse | Without it a ball rolls until something stops it — nearly true of a ball bearing on glass, wrong for everything else |
| Sleeping tests spin as well as speed | A body spinning in place is not still. Without it a rolling ball freezes mid-roll |

The limitation that follows honestly from `Shape::Aabb`: **a rotating box still
collides as its unrotated extent.** Orientation drives its inertia and is what a
renderer should draw, but its contacts come from the axis-aligned box. Combined
with one contact point per pair — a real box-box contact is a manifold of up to
four, and a single point cannot resist a tipping moment — a stack of crates
rocks where a stack of spheres does not. Both are listed above rather than
smoothed over.

### The afternoon the damping documentation cost

`damping` was documented as "velocity retained **per second**" and applied **per
step**. Harmless for the linear default of 0.999, and not harmless at all for
the angular default: 0.98 looked gentle, and `0.98^60` a second braked a rolling
ball to a stop in four seconds. The rolling test failed, and it looked like the
angular solver was eating energy.

It was a comment. The field is per step, the documentation now says so, and the
angular default matches the linear one.

## Sleeping, by contact island

A body is never put to sleep on its own. Bodies that are touching form an
**island** — a group that can transmit force to each other — and the island is
what sleeps or wakes. One sphere jittering at the top of a pile keeps the whole
pile awake, which is correct: the pile is one mechanical system, and freezing
half of it would leave the other half resting on a lie.

| Decision | Why |
|----------|-----|
| Islands are built from contacts between **two dynamic bodies** | A static body is not a member. A floor would otherwise join every pile in the level into one island, and nothing could sleep while anything moved |
| Union-find over the already-sorted contact list, with path compression | A deep pile is a long contact chain, which is where the naive version goes quadratic. Sorted input keeps it deterministic (NFR-06) |
| An island wakes if **any** member is awake | So a pile reacts in the step something lands on it, not one body per step as a hop-by-hop rule would give |
| A moving **kinematic** body also wakes an island it presses on | It is not an island member, so "wake on contact with something awake" misses it. A moving platform is the case |
| A fixed body never wakes anything | A floor is not news |
| Sleeping bodies are still run through the narrow phase | It is cheap, and a complete contact set is what makes the one-pass island wake possible. The saving is the solver, not the collision test |
| A sleeping body reports **zero inverse mass** | Otherwise a correction is split with a body that then does not move, and the other body gets half the push it needed |
| `body_mut` wakes the body it hands out | Anyone reaching for a mutable body is about to move it. The solver uses a private path that does not wake |
| Waking zeroes nothing, sleeping zeroes velocity | So a body woken after a thousand steps does not resume a drift from before it slept |

A world where nothing can move does not get stepped at all: a settled scene
skips the broad phase, the narrow phase and the island build as well, so the
saving is the whole step rather than the solver's share of it. "Nothing can
move" means every dynamic body is asleep and no kinematic body is being driven,
since a kinematic body is the one thing that can disturb a sleeping world from
outside the solver.

Measured on the sixty-sphere pile: asleep by **step 400**, and a settled step
costs **0.1 µs against 57 µs** awake.

Three things wake a sleeping body that no contact touches, and each one is a
bug if it is missed:

| Event | Why it must wake |
|-------|------------------|
| `set_gravity` with a different value | A sleeping body is not integrated, so it would keep resting against a floor the new gravity no longer presses it into. Setting the *same* gravity wakes nothing, or a per-frame `set_gravity(world.gravity())` would keep a scene awake forever |
| `remove` | Whatever was resting on the removed body has lost its support and would hang in the air. Only its contact neighbours wake, so a despawning projectile does not cost a scene-wide wake |
| `body_mut` | The caller is about to change something |

### Sleeping is not only an optimization here

With sleeping off, this pile keeps slowly flattening: after 1,200 steps it is
**0.445 units high** — one sphere deep, completely pancaked. With sleeping on it
stops at **1.33**, two layers, where it actually came to rest.

Neither is a bug. Sliding friction cannot hold a sphere resting on two other
spheres indefinitely: the contact normals are steep, and with no rolling
resistance — nothing here rotates — a tiny residual velocity keeps converting
into a slightly flatter pile, forever. Freezing a mechanical system that has
stopped moving is the standard answer, and it is why every engine ships it.

Both runs agree on what the solver is responsible for: everything comes to rest
and nothing sinks.

```rust
world.set_sleep_enabled(false);   // for debugging a scene that freezes
world.wake(body);                 // or just touch it with body_mut
world.sleeping_count();           // how much of the scene is free
```

**The lesson, stated plainly:** three rounds of solver work were spent on a
mechanism that was not happening, because the failure was interpreted instead
of observed. One `println!` of the failing body's position would have ended it
at the start.

## Three real bugs the tests caught

1. **Stale contact depths.** Contacts were computed once per step and the
   solver iterated over them, re-applying a correction for an overlap already
   fixed. Four iterations pushed roughly four times too far — far enough that
   boxes shot past each other and a stack dropped through the floor. Contacts
   are now recomputed every iteration.

2. **Non-deterministic simulation.** The broad phase iterated a `HashMap`,
   whose order is unspecified and varies between runs, so the solver saw
   contacts in a different order each time and produced different results.
   That breaks
   [NFR-06](https://github.com/MUAEngine/docs/blob/main/analysis/03-requirements.md)
   and makes any bug in a long run irreproducible. Pairs are now sorted.

3. **Ejection through static geometry.** A body that sinks past the *midpoint*
   of a static body has its nearest face flip to the far side, so the next
   correction pushes it out the back — for a floor, that means falling forever.
   Deep overlaps are now corrected in full rather than gently.

## Documentation

[Risk register](https://github.com/MUAEngine/docs/blob/main/analysis/07-risk-register.md) ·
[Architecture](https://github.com/MUAEngine/docs/blob/main/analysis/04-architecture-overview.md) ·
[Contributing](https://github.com/MUAEngine/docs/blob/main/CONTRIBUTING.md)
