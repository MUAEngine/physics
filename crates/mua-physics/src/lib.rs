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
//! | Friction | Contacts are frictionless; stacks slide apart |
//! | Sleeping | Resting bodies keep costing time |
//! | Broad phase beyond a uniform grid | Fine to a few thousand bodies, not more |
//! | Warm-started, system-wide contact solving | **Dense piles are not stable.** Each contact is resolved correctly in isolation, but a body with many simultaneous contacts gets them applied in sequence and can be over-corrected — enough to launch it. A pile several bodies deep holds for about a thousand steps and then one escapes. There is a failing `#[ignore]`d test recording exactly this. |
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
pub use collide::{Contact, Ray, RayHit};
pub use world::World;
