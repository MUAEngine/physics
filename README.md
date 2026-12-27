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

## The known instability, stated plainly

A pile several bodies deep holds for roughly a thousand steps and then one body
is launched at several metres per second, bounces, penetrates past the floor's
midpoint, and is ejected out the bottom.

That is a convergence limit of a sequential-impulse solver with a fixed
iteration count, not a logic error: each contact resolves correctly in
isolation, but a body with many simultaneous contacts receives their
corrections in sequence and can be over-corrected. Fixing it means
warm-starting contacts across frames and solving them as a system.

There is a **failing `#[ignore]`d test** recording exactly this
(`a_dense_pile_is_not_yet_stable`). A known limitation that is recorded is a
different thing from one that is forgotten.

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
