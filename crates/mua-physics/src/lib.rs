// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Physics for MUA Engine.
//!
//! # Why this is a separate repository
//!
//! Risk R4 in the [risk register] is that the prior-art survey found no
//! permissively licensed, GPU-friendly physics core. `PhysX` is Nvidia-controlled
//! and C++-heavy; Jolt and Rapier are credible but CPU-oriented; writing a
//! complete one is a multi-year project.
//!
//! So physics lives **outside the engine**, as something an application opts
//! into. That is R4's entire mitigation: the choice can change — to Rapier, to
//! Jolt behind a C shim, to something else — without touching the engine. An
//! engine with physics welded into its core has made that decision permanently.
//!
//! # Contacts are warm-started
//!
//! Each contact's accumulated normal impulse is cached by body pair and
//! carried into the next frame. This is what makes a stack converge: a contact
//! that has been holding weight for a hundred frames starts the next frame
//! already knowing roughly how much force that takes, instead of rediscovering
//! it from zero and over-correcting on the way.
//!
//! The cache also remembers each contact's **normal**, so a reversal can be
//! rejected. A body that sinks past the midpoint of a static body has its
//! nearest face swap to the far side, and the narrow phase then correctly
//! reports a normal pointing the other way — at which point the next
//! correction pushes it out the back. A persistent contact does not reverse
//! direction in one frame, so a reversal is the geometry being read wrong.
//!
//! Entries unseen for a few steps are evicted, or the cache would grow for the
//! lifetime of the world.
//!
//! # Scope, stated honestly
//!
//! This is a **discrete rigid-body solver with sphere and AABB shapes**. It is
//! enough for projectiles, debris, simple props and gameplay queries. It is
//! explicitly not a replacement for a mature physics engine.
//!
//! What it does **not** do, and would need before it could claim to:
//!
//! | Missing | Why it matters |
//! |---------|----------------|
//! | Convex hulls and meshes | Only spheres and boxes collide today |
//! | Continuous collision | A fast object tunnels through a thin wall |
//! | Constraints and joints | No hinges, no ragdolls, no motors |
//! | Broad phase beyond a uniform grid | Fine to a few thousand bodies, not more |
//! | Oriented box collision | A rotating box still *collides* as its axis-aligned extent |
//! | Box-box contact manifolds | One contact point per pair, so a stack of crates rocks |
//!
//! The dense-pile instability that was listed here is **not a solver bug**, and
//! was never one. The failing body had slid off the *edge* of the floor and was
//! falling through empty space; three rounds of solver work had been aimed at a
//! mechanism that was not happening. The history is kept in
//! `a_dense_pile_holds_and_loses_energy`, because a wrong diagnosis that
//! survived three rounds of measurement is worth more written down than
//! deleted. The underlying cause is the missing friction above: a frictionless
//! pile pancakes and spreads indefinitely. **Friction now exists**, and with it
//! the same pile settles by about step 500 and does not move again, and
//! **sleeping** then freezes it: islands of touching bodies that have been
//! still for a second stop being simulated at all, and a world where nothing
//! can move is not stepped — 0.1 microseconds against 57.
//!
//! **Spheres roll.** Contacts carry a point, impulses produce torque, and the
//! inertia tensor rotates with the body, so friction at the contact spins a
//! sliding ball up until `v = omega x r` and the spin carries it on. A sphere's
//! inertia and collision shape are both unchanged by rotation, which is why
//! rolling here is exact — and why a tumbling crate is not: `Shape::Aabb` means
//! what it says, so a rotating box's contacts still come from its unrotated
//! extent.
//!
//! Each of those is a real project. Listing them is cheaper than discovering
//! them.
//!
//! [risk register]: https://github.com/MUAEngine/docs/blob/main/analysis/07-risk-register.md
//!
//! # Example
//!
//! ```
//! use mua_math::Vec3;
//! use mua_physics::{Body, Shape, World};
//!
//! let mut world = World::new();
//! world.set_gravity(Vec3::new(0.0, -9.81, 0.0));
//!
//! let ball = world.add(Body::dynamic(Vec3::new(0.0, 10.0, 0.0), Shape::sphere(0.5), 1.0));
//! let _floor = world.add(Body::fixed(Vec3::new(0.0, -0.5, 0.0), Shape::aabb(Vec3::new(50.0, 0.5, 50.0))));
//!
//! for _ in 0..600 {
//!     world.step(1.0 / 60.0);
//! }
//!
//! // The ball comes to rest on the floor rather than falling through it.
//! let y = world.body(ball).unwrap().position.y;
//! assert!(y > -0.1 && y < 1.0, "ball settled at {y}");
//! ```

mod body;
mod broadphase;
mod collide;
mod world;

pub use body::{Body, BodyId, BodyKind, Shape};
pub use broadphase::BroadPhase;
pub use collide::{Contact, ContactKey, Ray, RayHit};
pub use world::World;
