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
| Friction | Contacts are frictionless; stacks slide |
| Sleeping | Resting bodies keep costing time |
| **Warm-started, system-wide contact solving** | **Dense piles are not stable** — see below |

## Contacts are warm-started

Each contact's accumulated normal impulse is cached by body pair and carried
into the next frame. A contact that has been holding weight for a hundred
frames starts the next frame already knowing roughly how much force that
takes, instead of rediscovering it from zero and over-correcting on the way.

The cache also remembers each contact's **normal**, so a reversal can be
rejected — a persistent contact does not reverse direction in one frame, so a
reversal is the geometry being read wrong rather than the body having come
from the other side.

## The remaining instability, and what the measurements say

A deep pile still eventually puts one body inside the floor. Warm starting
roughly **tripled** how long it holds — about 1,000 steps to 2,786 — but did
not eliminate it.

Three measurements narrow what is left, and they are more useful than the
failure itself:

| Change | Result |
|--------|--------|
| Velocity iterations 8 → 16 → 32 → 64 | Fails at **exactly** step 2786, every time |
| Position iterations 4 → 8 → 16 → 32 | Plateaus at ~2,772 |
| Baumgarte bias added | **Worse** — 1,825, because the bias injects energy nothing removes |

A failure that is bit-identical across a 16× range of solver effort is
**not a convergence limit**. It is geometric or bookkeeping. The next place to
look is the sphere-inside-box path, which is where a body at that depth is
resolved and which has no equivalent in the shallow case that works correctly.

There is a **failing `#[ignore]`d test** carrying all of this
(`a_dense_pile_is_not_yet_stable`). A known limitation that is recorded — with
the measurements that bound it — is a different thing from one that is
forgotten.

```bash
cargo test -- --ignored    # watch it fail, on purpose
```

```bash
cargo test -- --ignored    # watch it fail, on purpose
```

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
