// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Bodies and shapes.

use mua_math::Vec3;

/// A handle to a body in a [`crate::World`].
///
/// Generational, like every other handle in the engine: removing a body bumps
/// its slot's generation, so a stale id resolves to `None` rather than
/// silently addressing whoever reused the slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BodyId {
    pub(crate) index: u32,
    pub(crate) generation: u32,
}

impl BodyId {
    /// A handle that never resolves.
    pub const NONE: Self = Self { index: u32::MAX, generation: 0 };

    /// `true` for [`BodyId::NONE`].
    #[inline]
    #[must_use]
    pub const fn is_none(self) -> bool {
        self.index == u32::MAX
    }
}

/// How a body participates in simulation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BodyKind {
    /// Moved by forces and collisions.
    #[default]
    Dynamic,
    /// Never moves and is never pushed. Floors, walls, terrain.
    ///
    /// Treated as having infinite mass, so a dynamic body bounces off it with
    /// the whole correction applied to the dynamic side.
    Fixed,
    /// Moved by the application, never by forces, but pushes dynamic bodies.
    /// Platforms, doors, a player capsule.
    Kinematic,
}

impl BodyKind {
    /// `true` when forces and collisions may move this body.
    #[inline]
    #[must_use]
    pub const fn is_movable(self) -> bool {
        matches!(self, Self::Dynamic)
    }
}

/// A collision shape.
///
/// Two shapes only, deliberately. Sphere–sphere, sphere–box and box–box cover
/// projectiles, debris, props and level geometry, and each has an exact,
/// cheap test. Convex hulls need GJK/EPA, which is a different and much larger
/// piece of work than it looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// A sphere of this radius, centred on the body's position.
    Sphere {
        /// Radius in world units.
        radius: f32,
    },
    /// An axis-aligned box extending `half_extents` in each direction from the
    /// body's position.
    ///
    /// Axis-aligned rather than oriented: an OBB needs the separating-axis
    /// test with 15 axes and a different contact-generation path. Honest
    /// limitation — a rotated crate collides as if it were not rotated.
    Aabb {
        /// Half-size on each axis.
        half_extents: Vec3,
    },
}

impl Shape {
    /// A sphere. Radius is clamped to a small positive value.
    #[must_use]
    pub fn sphere(radius: f32) -> Self {
        Self::Sphere { radius: radius.max(1.0e-4) }
    }

    /// A box. Extents are clamped to small positive values.
    #[must_use]
    pub fn aabb(half_extents: Vec3) -> Self {
        Self::Aabb {
            half_extents: Vec3::new(
                half_extents.x.max(1.0e-4),
                half_extents.y.max(1.0e-4),
                half_extents.z.max(1.0e-4),
            ),
        }
    }

    /// A cube with the given half-width.
    #[must_use]
    pub fn cube(half_width: f32) -> Self {
        Self::aabb(Vec3::new(half_width, half_width, half_width))
    }

    /// World-space bounds for a body at `position`.
    #[must_use]
    pub fn bounds(self, position: Vec3) -> (Vec3, Vec3) {
        match self {
            Self::Sphere { radius } => {
                let r = Vec3::new(radius, radius, radius);
                (position - r, position + r)
            }
            Self::Aabb { half_extents } => (position - half_extents, position + half_extents),
        }
    }

    /// The largest distance from the body's centre to its surface.
    ///
    /// Used by the broad phase to size grid cells.
    #[must_use]
    pub fn bounding_radius(self) -> f32 {
        match self {
            Self::Sphere { radius } => radius,
            Self::Aabb { half_extents } => half_extents.length(),
        }
    }
}

/// A rigid body.
#[derive(Clone, Copy, Debug)]
pub struct Body {
    /// World position of the body's centre.
    pub position: Vec3,
    /// Linear velocity in units per second.
    pub velocity: Vec3,
    /// Collision shape.
    pub shape: Shape,
    /// How it participates in simulation.
    pub kind: BodyKind,
    /// Reciprocal mass. Zero means infinite mass — fixed and kinematic bodies.
    ///
    /// Stored inverted because every use divides by mass, and because infinite
    /// mass then falls out as zero rather than needing a special case at each
    /// site.
    pub inverse_mass: f32,
    /// Fraction of approach speed retained through a bounce, in `[0, 1]`.
    pub restitution: f32,
    /// Velocity retained per second, in `[0, 1]`.
    pub damping: f32,
    /// `true` when this body has been put to sleep and is not being simulated.
    ///
    /// Owned by the [`crate::World`], which sleeps and wakes whole contact
    /// islands rather than individual bodies — see `World::step`. Reading it is
    /// how you tell whether a body is costing simulation time; writing it by
    /// hand forces the decision, and writing `false` is what
    /// `World::body_mut` does for you.
    pub sleeping: bool,
    /// Consecutive steps this body has been below the sleep velocity.
    ///
    /// Owned by the [`crate::World`]. Exposed because a body that will not
    /// sleep is a question people ask, and the answer is almost always this
    /// counter being reset by something.
    pub still_steps: u32,
    /// Coulomb friction coefficient, in `[0, 2]`.
    ///
    /// Combined between two bodies as the geometric mean, the standard
    /// convention: a frictionless body sliding on anything stays frictionless,
    /// which is the behaviour a caller asking for zero expects.
    ///
    /// **This is sliding friction only.** Nothing in this solver rotates, so a
    /// sphere on a slope slides to a stop rather than rolling. That is the
    /// missing angular dynamics, not a friction bug.
    pub friction: f32,
}

impl Body {
    /// A dynamic body with the given mass.
    ///
    /// A mass at or below zero is treated as infinite, which is almost
    /// certainly a mistake at the call site — but crashing on it would be
    /// worse than behaving like a fixed body.
    #[must_use]
    pub fn dynamic(position: Vec3, shape: Shape, mass: f32) -> Self {
        Self {
            position,
            velocity: Vec3::ZERO,
            shape,
            kind: BodyKind::Dynamic,
            inverse_mass: if mass > 0.0 { 1.0 / mass } else { 0.0 },
            restitution: 0.3,
            damping: 0.999,
            friction: 0.5,
            sleeping: false,
            still_steps: 0,
        }
    }

    /// An immovable body.
    #[must_use]
    pub fn fixed(position: Vec3, shape: Shape) -> Self {
        Self {
            position,
            velocity: Vec3::ZERO,
            shape,
            kind: BodyKind::Fixed,
            inverse_mass: 0.0,
            restitution: 0.3,
            damping: 1.0,
            friction: 0.5,
            sleeping: false,
            still_steps: 0,
        }
    }

    /// A body the application moves, which pushes dynamic bodies.
    #[must_use]
    pub fn kinematic(position: Vec3, shape: Shape) -> Self {
        Self {
            position,
            velocity: Vec3::ZERO,
            shape,
            kind: BodyKind::Kinematic,
            inverse_mass: 0.0,
            restitution: 0.3,
            damping: 1.0,
            friction: 0.5,
            sleeping: false,
            still_steps: 0,
        }
    }

    /// Sets restitution, clamped to `[0, 1]`.
    #[must_use]
    pub fn with_restitution(mut self, restitution: f32) -> Self {
        self.restitution = restitution.clamp(0.0, 1.0);
        self
    }

    /// Sets per-second damping, clamped to `[0, 1]`.
    #[must_use]
    pub fn with_damping(mut self, damping: f32) -> Self {
        self.damping = damping.clamp(0.0, 1.0);
        self
    }

    /// Sets the friction coefficient, clamped to `[0, 2]`.
    ///
    /// Zero is genuinely frictionless — ice, or a test that wants nothing in
    /// the way. One is roughly rubber on concrete.
    #[must_use]
    pub fn with_friction(mut self, friction: f32) -> Self {
        self.friction = friction.clamp(0.0, 2.0);
        self
    }

    /// Sets the initial velocity.
    #[must_use]
    pub fn with_velocity(mut self, velocity: Vec3) -> Self {
        self.velocity = velocity;
        self
    }

    /// `true` when forces and collisions may move this body *right now*.
    ///
    /// [`BodyKind::is_movable`] answers what kind of body this is; this answers
    /// whether it is participating in the current step. A sleeping body is
    /// immovable for as long as it sleeps, which is what makes sleeping worth
    /// anything: the solver treats it exactly as it treats a floor.
    #[inline]
    #[must_use]
    pub const fn is_simulated(&self) -> bool {
        self.kind.is_movable() && !self.sleeping
    }

    /// Reciprocal mass as the solver should use it this step.
    ///
    /// Zero for fixed, kinematic *and sleeping* bodies. A sleeping body that
    /// reported its real inverse mass would have corrections split with it and
    /// then not move, so the other body would get half the push it needed.
    #[inline]
    #[must_use]
    pub fn effective_inverse_mass(&self) -> f32 {
        if self.is_simulated() {
            self.inverse_mass
        } else {
            0.0
        }
    }

    /// Mass, or `f32::INFINITY` for a body that cannot be moved.
    #[must_use]
    pub fn mass(&self) -> f32 {
        if self.inverse_mass > 0.0 {
            1.0 / self.inverse_mass
        } else {
            f32::INFINITY
        }
    }

    /// World-space bounds.
    #[must_use]
    pub fn bounds(&self) -> (Vec3, Vec3) {
        self.shape.bounds(self.position)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::float_cmp)]
    fn inverse_mass_makes_infinite_mass_fall_out_naturally() {
        let d = Body::dynamic(Vec3::ZERO, Shape::sphere(1.0), 2.0);
        assert!((d.inverse_mass - 0.5).abs() < 1e-6);
        assert!((d.mass() - 2.0).abs() < 1e-6);

        let f = Body::fixed(Vec3::ZERO, Shape::sphere(1.0));
        assert_eq!(f.inverse_mass, 0.0);
        assert_eq!(f.mass(), f32::INFINITY);
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn a_nonsensical_mass_behaves_like_a_fixed_body_rather_than_crashing() {
        for mass in [0.0_f32, -5.0] {
            let b = Body::dynamic(Vec3::ZERO, Shape::sphere(1.0), mass);
            assert_eq!(b.inverse_mass, 0.0, "mass {mass} should give infinite mass");
            assert!(b.mass().is_infinite());
        }
    }

    #[test]
    fn degenerate_shapes_are_clamped_not_rejected() {
        // A zero-radius sphere would make every distance test divide by zero.
        assert!(matches!(Shape::sphere(0.0), Shape::Sphere { radius } if radius > 0.0));
        assert!(matches!(Shape::sphere(-3.0), Shape::Sphere { radius } if radius > 0.0));
        let Shape::Aabb { half_extents } = Shape::aabb(Vec3::ZERO) else { panic!() };
        assert!(half_extents.x > 0.0 && half_extents.y > 0.0 && half_extents.z > 0.0);
    }

    #[test]
    fn bounds_are_centred_on_the_position() {
        let p = Vec3::new(10.0, 20.0, 30.0);
        let (lo, hi) = Shape::sphere(2.0).bounds(p);
        assert!(lo.approx_eq(Vec3::new(8.0, 18.0, 28.0)), "{lo:?}");
        assert!(hi.approx_eq(Vec3::new(12.0, 22.0, 32.0)), "{hi:?}");

        let (lo, hi) = Shape::cube(1.0).bounds(p);
        assert!(lo.approx_eq(Vec3::new(9.0, 19.0, 29.0)));
        assert!(hi.approx_eq(Vec3::new(11.0, 21.0, 31.0)));
    }

    #[test]
    fn a_box_bounding_radius_reaches_its_corner() {
        // Not the half-width: the corner is further away, and a broad phase
        // sized by the half-width would miss corner contacts.
        let r = Shape::cube(1.0).bounding_radius();
        assert!((r - 3.0_f32.sqrt()).abs() < 1e-5, "got {r}");
    }

    #[test]
    fn only_dynamic_bodies_are_movable() {
        assert!(BodyKind::Dynamic.is_movable());
        assert!(!BodyKind::Fixed.is_movable());
        assert!(!BodyKind::Kinematic.is_movable(), "the application moves these, not forces");
    }

    #[test]
    fn builders_clamp_out_of_range_values() {
        let b = Body::dynamic(Vec3::ZERO, Shape::sphere(1.0), 1.0)
            .with_restitution(5.0)
            .with_damping(-1.0);
        assert!((b.restitution - 1.0).abs() < f32::EPSILON);
        assert!(b.damping.abs() < f32::EPSILON);
    }

    #[test]
    fn a_none_handle_is_recognizable() {
        assert!(BodyId::NONE.is_none());
        assert!(!BodyId { index: 0, generation: 0 }.is_none());
    }
}
