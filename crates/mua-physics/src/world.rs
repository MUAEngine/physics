// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The simulation.

use std::collections::HashMap;

use mua_math::Vec3;

use crate::body::{Body, BodyId, BodyKind};
use crate::broadphase::BroadPhase;
use crate::collide::{self, Contact, ContactKey, Ray, RayHit};

/// Fraction of a cached impulse carried into the next frame.
///
/// Slightly under 1 so that a contact which has genuinely gone away decays
/// instead of holding a body up with a force nothing is applying any more.
const WARM_START_DECAY: f32 = 0.95;

/// Contacts older than this many steps are dropped from the cache.
///
/// Without eviction the cache grows for the lifetime of the world, and a pair
/// that touched once would keep its impulse forever.
const CONTACT_LIFETIME: u64 = 4;

/// How much of the remaining overlap is corrected each iteration.
///
/// Correcting all of it at once makes resting stacks jitter: the correction
/// overshoots, the next frame corrects back, and nothing settles. 80% converges
/// over a few iterations without oscillating.
const CORRECTION_FRACTION: f32 = 0.8;

/// Overlap below this is left alone.
///
/// Without a slop term, bodies in permanent contact generate a correction every
/// frame and vibrate. This is the standard remedy and it is why a resting box
/// sinks very slightly into the floor.
const PENETRATION_SLOP: f32 = 0.005;

/// Overlap above this is corrected in full rather than at
/// [`CORRECTION_FRACTION`].
///
/// Gentle correction is right for the shallow overlaps of resting contact. It
/// is wrong for deep penetration, which must be escaped immediately: a body
/// that sinks past the **midpoint** of a static body has its nearest face
/// flip to the far side, and the next correction ejects it out the back.
/// For a floor that means falling forever, which is what happened before this
/// threshold existed — a pile of spheres held for about 1,100 steps and then
/// one dropped through and never came back.
const DEEP_PENETRATION: f32 = 0.2;

/// Below this approach speed, a bounce is suppressed.
///
/// Otherwise a resting body bounces forever at an ever-smaller amplitude and
/// never sleeps — visible as a permanent shimmer.
const RESTING_SPEED: f32 = 1.0;

struct Slot {
    body: Option<Body>,
    generation: u32,
}

/// What the cache remembers about one contact between frames.
#[derive(Clone, Copy, Debug)]
struct CachedContact {
    impulse: f32,
    friction: Vec3,
    last_seen: u64,
    /// The direction this contact separated along last frame.
    ///
    /// Kept so a *flip* can be detected. A body that sinks past the midpoint
    /// of a static body has its nearest face swap to the far side, and the
    /// narrow phase then correctly reports a normal pointing the other way —
    /// at which point the next correction pushes it out the back. For a floor
    /// that means falling forever. A persistent contact does not reverse
    /// direction in one frame, so a reversal is the geometry being read
    /// wrong, not the body having genuinely come from the other side.
    normal: Vec3,
}

/// A physics world.
///
/// Discrete stepping: bodies move, then overlaps are resolved. Fast enough and
/// simple enough to reason about; its known failure is tunnelling, where a body
/// moving faster than its own size per step passes through a thin wall. Fixing
/// that needs continuous collision detection, which is listed as missing in the
/// crate documentation rather than silently absent.
pub struct World {
    slots: Vec<Slot>,
    free: Vec<u32>,
    len: usize,
    gravity: Vec3,
    broad: BroadPhase,
    contacts: Vec<Contact>,
    /// Accumulated impulses carried between frames.
    ///
    /// This is what makes a stack converge. Without it, every frame
    /// rediscovers from zero how much force it takes to hold a pile up, and a
    /// body with many simultaneous contacts receives their corrections in
    /// sequence and gets over-corrected — far enough to be launched. With it,
    /// a contact that has been holding weight for a hundred frames starts the
    /// next frame already knowing roughly the answer.
    cache: HashMap<ContactKey, CachedContact>,
    solver_iterations: u32,
    position_iterations: u32,
    steps: u64,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    /// An empty world with Earth gravity.
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            len: 0,
            gravity: Vec3::new(0.0, -9.81, 0.0),
            broad: BroadPhase::new(),
            contacts: Vec::new(),
            cache: HashMap::new(),
            solver_iterations: 8,
            position_iterations: 4,
            steps: 0,
        }
    }

    /// Sets gravity.
    pub fn set_gravity(&mut self, gravity: Vec3) {
        self.gravity = gravity;
    }

    /// Current gravity.
    #[inline]
    #[must_use]
    pub const fn gravity(&self) -> Vec3 {
        self.gravity
    }

    /// Sets how many position-correction passes run per step.
    pub fn set_position_iterations(&mut self, iterations: u32) {
        self.position_iterations = iterations.max(1);
    }

    /// Sets how many times the solver passes over the contact set.
    ///
    /// More iterations make stacks settle faster and cost linearly. Clamped to
    /// at least one, because zero would collect contacts and resolve none —
    /// which looks exactly like collision being broken.
    pub fn set_solver_iterations(&mut self, iterations: u32) {
        self.solver_iterations = iterations.max(1);
    }

    /// Live body count.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// `true` when there are no bodies.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Steps taken since construction.
    #[inline]
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// Contacts found in the last step.
    #[must_use]
    pub fn contacts(&self) -> &[Contact] {
        &self.contacts
    }

    /// Contacts whose impulse is being carried between frames.
    ///
    /// Roughly the number of resting contacts. A count that grows without
    /// bound means eviction is not working.
    #[must_use]
    pub fn cached_contacts(&self) -> usize {
        self.cache.len()
    }

    /// Candidate pairs the broad phase produced last step.
    #[must_use]
    pub const fn pairs_tested(&self) -> usize {
        self.broad.pairs_tested()
    }

    /// Adds a body.
    ///
    /// # Panics
    ///
    /// Panics if the world exceeds `u32::MAX` bodies.
    pub fn add(&mut self, body: Body) -> BodyId {
        self.len += 1;
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.body = Some(body);
            return BodyId { index, generation: slot.generation };
        }
        let index = u32::try_from(self.slots.len()).expect("World exceeded u32::MAX bodies");
        self.slots.push(Slot { body: Some(body), generation: 0 });
        BodyId { index, generation: 0 }
    }

    /// Removes a body, invalidating every handle to it.
    pub fn remove(&mut self, id: BodyId) -> Option<Body> {
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        let body = slot.body.take()?;
        // Bumping the generation is what makes stale handles detectable.
        if slot.generation != u32::MAX {
            slot.generation += 1;
            self.free.push(id.index);
        }
        self.len -= 1;
        Some(body)
    }

    /// Borrows a body, or `None` if the handle is stale.
    #[must_use]
    pub fn body(&self, id: BodyId) -> Option<&Body> {
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation == id.generation {
            slot.body.as_ref()
        } else {
            None
        }
    }

    /// Mutably borrows a body.
    pub fn body_mut(&mut self, id: BodyId) -> Option<&mut Body> {
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation == id.generation {
            slot.body.as_mut()
        } else {
            None
        }
    }

    /// Every live body with its handle.
    pub fn iter(&self) -> impl Iterator<Item = (BodyId, &Body)> {
        self.slots.iter().enumerate().filter_map(|(i, slot)| {
            slot.body.as_ref().map(|b| {
                #[allow(clippy::cast_possible_truncation)]
                let index = i as u32;
                (BodyId { index, generation: slot.generation }, b)
            })
        })
    }

    /// Advances the simulation by `dt` seconds.
    ///
    /// A non-finite or negative `dt` is ignored rather than propagating `NaN`
    /// into every position in the world, which is unrecoverable.
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.steps += 1;

        self.integrate(dt);

        // The broad phase is rebuilt once per step: which bodies are near each
        // other barely changes within a single step, and rebuilding it per
        // solver iteration would dominate the cost.
        let snapshot: Vec<(BodyId, Body)> = self.iter().map(|(id, b)| (id, *b)).collect();
        self.broad.rebuild(&snapshot);
        let pairs = self.broad.pairs();

        // Contacts, however, ARE recomputed every iteration.
        //
        // The first version computed them once and then iterated the solver
        // over those fixed depths. Each iteration re-applied a correction for
        // an overlap that had already been fixed, so four iterations pushed
        // roughly four times too far — far enough that boxes shot past each
        // other and the "axis of least overlap" then pointed *down*, dropping
        // a stack through the floor. Fresh depths make each iteration a
        // genuine refinement instead of a repeat.
        // Contacts are found once per step and kept, so each one carries its
        // accumulated impulse across every iteration. An earlier version
        // recomputed them each iteration, which threw that accumulation away
        // and made warm starting impossible.
        self.contacts.clear();
        for &(a, b) in &pairs {
            let (Some(ba), Some(bb)) = (self.body(a), self.body(b)) else { continue };
            // Two immovable bodies can never resolve anything, so testing them
            // is pure cost.
            if !ba.kind.is_movable() && !bb.kind.is_movable() {
                continue;
            }
            if let Some(mut c) = collide::test(a, ba, b, bb) {
                // Carry forward what this contact was holding last frame.
                if let Some(cached) = self.cache.get(&ContactKey::new(a, b)) {
                    if self.steps.saturating_sub(cached.last_seen) <= CONTACT_LIFETIME {
                        c.accumulated_impulse = cached.impulse * WARM_START_DECAY;
                        c.accumulated_friction = cached.friction * WARM_START_DECAY;
                        // Reject a normal that has reversed against a contact
                        // that was live last frame. See `CachedContact::normal`.
                        if c.normal.dot(cached.normal) < -0.5 {
                            c.normal = cached.normal;
                        }
                    }
                }
                self.contacts.push(c);
            }
        }

        if self.contacts.is_empty() {
            self.evict_stale_contacts();
            return;
        }

        self.apply_warm_start();
        for _ in 0..self.solver_iterations {
            self.solve_velocities();
        }
        for _ in 0..self.position_iterations {
            self.solve_positions();
        }
        self.store_impulses();
        self.evict_stale_contacts();
    }

    /// Replays last frame's impulses before solving.
    ///
    /// The solver then only has to find the *difference* from last frame,
    /// which for a resting stack is almost nothing — which is exactly why a
    /// stack that was stable stays stable.
    fn apply_warm_start(&mut self) {
        let contacts = std::mem::take(&mut self.contacts);
        for c in &contacts {
            if c.accumulated_impulse <= 0.0 {
                continue;
            }
            // The friction impulse is replayed with the normal one. Replaying
            // only the normal part would have a resting body start each frame
            // with the weight held but nothing opposing the slide, and the
            // slide is exactly what friction is for.
            let impulse = c.normal * c.accumulated_impulse + c.accumulated_friction;
            self.apply_impulse(c.a, -impulse);
            self.apply_impulse(c.b, impulse);
        }
        self.contacts = contacts;
    }

    fn apply_impulse(&mut self, id: BodyId, impulse: Vec3) {
        if let Some(body) = self.body_mut(id) {
            if body.kind.is_movable() {
                body.velocity += impulse * body.inverse_mass;
            }
        }
    }

    /// One velocity-solver pass over every contact.
    fn solve_velocities(&mut self) {
        let mut contacts = std::mem::take(&mut self.contacts);
        for c in &mut contacts {
            let (Some(a), Some(b)) = (self.body(c.a).copied(), self.body(c.b).copied()) else {
                continue;
            };
            let inv_sum = a.inverse_mass + b.inverse_mass;
            if inv_sum <= 0.0 {
                continue;
            }

            let relative = b.velocity - a.velocity;
            let along_normal = relative.dot(c.normal);

            // Suppress the bounce at low speed, or a resting body shimmers.
            let restitution = if along_normal.abs() < RESTING_SPEED {
                0.0
            } else {
                a.restitution.min(b.restitution)
            };

            // NOTE: plain Baumgarte bias was tried here — folding penetration
            // recovery into the velocity solve as `+bias`. It made the dense
            // pile *worse*, failing at step 1825 against 2786 without it,
            // because the bias adds energy that nothing removes. Penetration
            // recovery stays in the position solver, which moves bodies
            // without touching their velocities and so cannot inject energy.
            let delta = -(1.0 + restitution) * along_normal / inv_sum;

            // Clamp the ACCUMULATED impulse, not this pass's delta. A contact
            // may only ever push, never pull — but an individual pass is
            // allowed to reduce a previous over-estimate, which is what lets
            // the solver converge rather than ratchet.
            let old = c.accumulated_impulse;
            let new = (old + delta).max(0.0);
            let applied = new - old;
            c.accumulated_impulse = new;

            if applied.abs() > 0.0 {
                let impulse = c.normal * applied;
                self.apply_impulse(c.a, -impulse);
                self.apply_impulse(c.b, impulse);
            }

            self.solve_friction(c, inv_sum, a.friction, b.friction);
        }
        self.contacts = contacts;
    }

    /// Coulomb friction for one contact, solved after its normal impulse.
    ///
    /// After, not before, because the friction limit is `mu` times the normal
    /// impulse and using last pass's value lags a frame behind — visible as a
    /// body creeping on the step it lands.
    ///
    /// The *accumulated* tangential impulse is what gets clamped, for the same
    /// reason the normal impulse is: a pass must be able to reduce a previous
    /// over-estimate, and clamping each delta instead would let a sliding body
    /// ratchet its way to a stop it never reaches.
    fn solve_friction(&mut self, c: &mut Contact, inv_sum: f32, fa: f32, fb: f32) {
        // Geometric mean. A frictionless body sliding on anything stays
        // frictionless, which is what a caller asking for zero expects.
        let mu = (fa * fb).sqrt();
        if mu <= 0.0 || c.accumulated_impulse <= 0.0 {
            // No normal force means no friction. A contact that is not being
            // pressed cannot resist sliding, and pretending otherwise is how a
            // body sticks to a wall it is merely touching.
            c.accumulated_friction = Vec3::ZERO;
            return;
        }
        let (Some(a), Some(b)) = (self.body(c.a).copied(), self.body(c.b).copied()) else {
            return;
        };

        let relative = b.velocity - a.velocity;
        let tangential = relative - c.normal * relative.dot(c.normal);
        let speed = tangential.length();

        let old = c.accumulated_friction;
        // The impulse that would stop the sliding outright — against the
        // slide, hence the minus, in the same sign convention the normal
        // impulse uses (applied as `-x` to `a` and `+x` to `b`). Coulomb's
        // limit then decides how much of it is actually available.
        let delta = if speed > 1.0e-6 { -tangential / inv_sum } else { Vec3::ZERO };
        let mut new = old + delta;
        let limit = mu * c.accumulated_impulse;
        let magnitude = new.length();
        if magnitude > limit {
            // Past the limit the surfaces slip: friction stops opposing the
            // slide fully and settles at the maximum it can supply, in the
            // direction it was already acting.
            new *= limit / magnitude;
        }
        c.accumulated_friction = new;

        let applied = new - old;
        if applied.length_squared() > 0.0 {
            self.apply_impulse(c.a, -applied);
            self.apply_impulse(c.b, applied);
        }
    }

    /// Pushes overlapping bodies apart, using fresh depths.
    fn solve_positions(&mut self) {
        let contacts = std::mem::take(&mut self.contacts);
        for c in &contacts {
            // Depth is re-measured: the velocity solver has moved nothing, but
            // an earlier position pass has, and correcting against a stale
            // depth is how a stack gets pushed four times too far.
            let (Some(a), Some(b)) = (self.body(c.a).copied(), self.body(c.b).copied()) else {
                continue;
            };
            let Some(fresh) = collide::test(c.a, &a, c.b, &b) else { continue };
            let inv_sum = a.inverse_mass + b.inverse_mass;
            if inv_sum <= 0.0 {
                continue;
            }

            // Use the contact's own normal, which may have been corrected
            // against a flip, rather than whatever the geometry says now.
            let normal = if fresh.normal.dot(c.normal) < -0.5 { c.normal } else { fresh.normal };

            let fraction = if fresh.depth > DEEP_PENETRATION { 1.0 } else { CORRECTION_FRACTION };
            let correction = (fresh.depth - PENETRATION_SLOP).max(0.0) * fraction / inv_sum;
            if correction <= 0.0 {
                continue;
            }
            let push = normal * correction;
            if let Some(ba) = self.body_mut(c.a) {
                if ba.kind.is_movable() {
                    ba.position -= push * ba.inverse_mass;
                }
            }
            if let Some(bb) = self.body_mut(c.b) {
                if bb.kind.is_movable() {
                    bb.position += push * bb.inverse_mass;
                }
            }
        }
        self.contacts = contacts;
    }

    /// Records this frame's impulses for the next one.
    fn store_impulses(&mut self) {
        let step = self.steps;
        for c in &self.contacts {
            self.cache.insert(
                ContactKey::new(c.a, c.b),
                CachedContact {
                    impulse: c.accumulated_impulse,
                    friction: c.accumulated_friction,
                    last_seen: step,
                    normal: c.normal,
                },
            );
        }
    }

    /// Drops contacts that have not been seen recently.
    ///
    /// Without this the cache grows for the lifetime of the world, and a pair
    /// that touched once keeps its impulse forever.
    fn evict_stale_contacts(&mut self) {
        let now = self.steps;
        self.cache.retain(|_, c| now.saturating_sub(c.last_seen) <= CONTACT_LIFETIME);
    }

    fn integrate(&mut self, dt: f32) {
        let gravity = self.gravity;
        for slot in &mut self.slots {
            let Some(body) = slot.body.as_mut() else { continue };
            if !body.kind.is_movable() {
                // A kinematic body still moves by whatever velocity the
                // application set; it just is not accelerated.
                if body.kind == BodyKind::Kinematic {
                    body.position += body.velocity * dt;
                }
                continue;
            }
            body.velocity += gravity * dt;
            body.velocity *= body.damping;

            // Never move further than the body's own size in one step.
            // Discrete collision cannot see anything it jumps over, so without
            // this a fast body tunnels through a wall. This is a floor on the
            // damage, not continuous collision — a body moving this fast is
            // being slowed, which is visible, and that is better than one
            // passing silently through geometry.
            let step = body.velocity * dt;
            let limit = body.shape.bounding_radius();
            let distance = step.length();
            body.position += if distance > limit && distance > 1.0e-6 {
                step * (limit / distance)
            } else {
                step
            };
        }
    }

    /// Casts a ray and returns the nearest hit.
    #[must_use]
    pub fn raycast(&self, ray: Ray) -> Option<RayHit> {
        let mut best: Option<RayHit> = None;
        for (id, body) in self.iter() {
            if let Some(hit) = collide::raycast(ray, id, body) {
                if best.as_ref().is_none_or(|h| hit.distance < h.distance) {
                    best = Some(hit);
                }
            }
        }
        best
    }

    /// Every body overlapping a sphere.
    ///
    /// The common gameplay query: an explosion, a pickup radius, an alert
    /// range.
    #[must_use]
    pub fn overlap_sphere(&self, centre: Vec3, radius: f32) -> Vec<BodyId> {
        let probe = Body::fixed(centre, crate::body::Shape::sphere(radius));
        self.iter()
            .filter(|(id, body)| collide::test(BodyId::NONE, &probe, *id, body).is_some())
            .map(|(id, _)| id)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::Shape;

    fn floor(world: &mut World) -> BodyId {
        world.add(Body::fixed(Vec3::new(0.0, -1.0, 0.0), Shape::aabb(Vec3::new(100.0, 1.0, 100.0))))
    }

    #[test]
    fn a_body_falls_under_gravity() {
        let mut w = World::new();
        let b = w.add(Body::dynamic(Vec3::new(0.0, 100.0, 0.0), Shape::sphere(0.5), 1.0));
        for _ in 0..60 {
            w.step(1.0 / 60.0);
        }
        let y = w.body(b).unwrap().position.y;
        // One second of free fall from 100 is about 95.
        assert!((93.0..97.0).contains(&y), "after 1s it should be near 95, got {y}");
    }

    #[test]
    fn a_body_lands_on_a_floor_instead_of_falling_through() {
        let mut w = World::new();
        floor(&mut w);
        let ball = w.add(Body::dynamic(Vec3::new(0.0, 10.0, 0.0), Shape::sphere(0.5), 1.0));
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        let y = w.body(ball).unwrap().position.y;
        assert!(y > -0.2, "it fell through: {y}");
        assert!(y < 1.0, "it never landed: {y}");
    }

    #[test]
    fn a_landed_body_comes_to_rest_rather_than_shimmering() {
        // Without the resting-speed cutoff and the slop term, a resting body
        // bounces forever at ever-smaller amplitude and never settles.
        let mut w = World::new();
        floor(&mut w);
        let ball = w.add(Body::dynamic(Vec3::new(0.0, 5.0, 0.0), Shape::sphere(0.5), 1.0));
        for _ in 0..900 {
            w.step(1.0 / 60.0);
        }
        let v = w.body(ball).unwrap().velocity;
        assert!(v.length() < 0.5, "it is still moving at {} after 15s", v.length());
    }

    #[test]
    fn a_fixed_body_is_never_moved_by_a_collision() {
        let mut w = World::new();
        let f = floor(&mut w);
        let before = w.body(f).unwrap().position;
        for _ in 0..10 {
            w.add(Body::dynamic(Vec3::new(0.0, 2.0, 0.0), Shape::sphere(0.5), 100.0));
        }
        for _ in 0..300 {
            w.step(1.0 / 60.0);
        }
        let after = w.body(f).unwrap().position;
        assert!(after.approx_eq(before), "the floor moved: {before:?} -> {after:?}");
    }

    #[test]
    fn a_light_body_is_pushed_further_than_a_heavy_one() {
        // The whole point of splitting correction by inverse mass.
        let mut w = World::new();
        w.set_gravity(Vec3::ZERO);
        let light = w.add(Body::dynamic(Vec3::new(-0.4, 0.0, 0.0), Shape::sphere(0.5), 1.0));
        let heavy = w.add(Body::dynamic(Vec3::new(0.4, 0.0, 0.0), Shape::sphere(0.5), 100.0));
        let (l0, h0) = (w.body(light).unwrap().position, w.body(heavy).unwrap().position);
        w.step(1.0 / 60.0);
        let l_moved = (w.body(light).unwrap().position - l0).length();
        let h_moved = (w.body(heavy).unwrap().position - h0).length();
        assert!(l_moved > h_moved * 10.0, "light moved {l_moved}, heavy moved {h_moved}");
    }

    #[test]
    fn momentum_is_conserved_in_a_head_on_collision() {
        let mut w = World::new();
        w.set_gravity(Vec3::ZERO);
        let a = w.add(
            Body::dynamic(Vec3::new(-5.0, 0.0, 0.0), Shape::sphere(0.5), 2.0)
                .with_velocity(Vec3::new(10.0, 0.0, 0.0))
                .with_damping(1.0),
        );
        let b = w.add(
            Body::dynamic(Vec3::new(5.0, 0.0, 0.0), Shape::sphere(0.5), 3.0)
                .with_velocity(Vec3::new(-4.0, 0.0, 0.0))
                .with_damping(1.0),
        );
        let p0 = 2.0 * 10.0 + 3.0 * -4.0;
        for _ in 0..120 {
            w.step(1.0 / 60.0);
        }
        let p1 = 2.0 * w.body(a).unwrap().velocity.x + 3.0 * w.body(b).unwrap().velocity.x;
        assert!((p1 - p0).abs() < 0.5, "momentum went from {p0} to {p1}");
    }

    #[test]
    fn a_stack_of_boxes_stays_stacked() {
        let mut w = World::new();
        floor(&mut w);
        let boxes: Vec<BodyId> = (0..5)
            .map(|i| {
                w.add(Body::dynamic(
                    Vec3::new(0.0, 0.5 + i as f32 * 1.01, 0.0),
                    Shape::cube(0.5),
                    1.0,
                ))
            })
            .collect();
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        // They should still be in order and roughly where they started.
        let mut ys: Vec<f32> = boxes.iter().map(|&b| w.body(b).unwrap().position.y).collect();
        for (i, y) in ys.iter().enumerate() {
            assert!(y.is_finite(), "box {i} diverged");
            assert!(*y > -0.5 && *y < 10.0, "box {i} escaped at y={y}");
        }
        let sorted = {
            ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ys.clone()
        };
        let current: Vec<f32> = boxes.iter().map(|&b| w.body(b).unwrap().position.y).collect();
        assert_eq!(sorted, current, "the stack reordered itself");
    }

    #[test]
    fn a_stale_handle_resolves_to_none() {
        let mut w = World::new();
        let b = w.add(Body::dynamic(Vec3::ZERO, Shape::sphere(1.0), 1.0));
        assert!(w.remove(b).is_some());
        assert!(w.body(b).is_none(), "this is invariant I3");
        assert!(w.remove(b).is_none(), "double remove must not succeed");
        assert_eq!(w.len(), 0);
    }

    #[test]
    fn a_recycled_slot_does_not_revive_the_old_handle() {
        let mut w = World::new();
        let old = w.add(Body::dynamic(Vec3::ZERO, Shape::sphere(1.0), 1.0));
        w.remove(old);
        let new = w.add(Body::dynamic(Vec3::ONE, Shape::sphere(1.0), 1.0));
        assert_eq!(new.index, old.index, "the slot should be reused");
        assert_ne!(new.generation, old.generation);
        assert!(w.body(old).is_none());
        assert!(w.body(new).is_some());
    }

    #[test]
    fn a_non_finite_timestep_is_ignored_rather_than_poisoning_the_world() {
        let mut w = World::new();
        let b = w.add(Body::dynamic(Vec3::new(0.0, 10.0, 0.0), Shape::sphere(0.5), 1.0));
        for dt in [f32::NAN, f32::INFINITY, -1.0, 0.0] {
            w.step(dt);
        }
        let p = w.body(b).unwrap().position;
        assert!(p.y.is_finite() && (p.y - 10.0).abs() < 1e-5, "position became {p:?}");
        assert_eq!(w.steps(), 0, "an invalid step should not count");
    }

    #[test]
    fn the_broad_phase_culls_in_a_populated_world() {
        let mut w = World::new();
        for i in 0..300 {
            let f = i as f32;
            w.add(Body::dynamic(
                Vec3::new((f * 11.3) % 150.0, 5.0, (f * 7.7) % 150.0),
                Shape::sphere(0.4),
                1.0,
            ));
        }
        w.step(1.0 / 60.0);
        let brute = 300 * 299 / 2;
        assert!(
            w.pairs_tested() < brute / 10,
            "{} pairs against {brute} brute force",
            w.pairs_tested()
        );
    }

    #[test]
    fn a_raycast_finds_the_nearest_body() {
        let mut w = World::new();
        w.set_gravity(Vec3::ZERO);
        let near = w.add(Body::fixed(Vec3::new(0.0, 0.0, -5.0), Shape::sphere(1.0)));
        let _far = w.add(Body::fixed(Vec3::new(0.0, 0.0, -20.0), Shape::sphere(1.0)));
        let hit = w.raycast(Ray::new(Vec3::ZERO, -Vec3::Z, 100.0)).expect("hit");
        assert_eq!(hit.body, near, "it should return the nearest, not the first found");
        assert!((hit.distance - 4.0).abs() < 1e-3, "distance {}", hit.distance);
    }

    #[test]
    fn a_raycast_into_nothing_misses() {
        let w = World::new();
        assert!(w.raycast(Ray::new(Vec3::ZERO, Vec3::X, 100.0)).is_none());
    }

    #[test]
    fn overlap_sphere_finds_what_is_in_range_and_nothing_else() {
        let mut w = World::new();
        w.set_gravity(Vec3::ZERO);
        let inside = w.add(Body::fixed(Vec3::new(1.0, 0.0, 0.0), Shape::sphere(0.5)));
        let _outside = w.add(Body::fixed(Vec3::new(50.0, 0.0, 0.0), Shape::sphere(0.5)));
        let hits = w.overlap_sphere(Vec3::ZERO, 3.0);
        assert_eq!(hits, vec![inside]);
    }

    #[test]
    fn a_kinematic_body_moves_the_application_not_gravity() {
        let mut w = World::new();
        let k = w.add(
            Body::kinematic(Vec3::ZERO, Shape::cube(1.0)).with_velocity(Vec3::new(1.0, 0.0, 0.0)),
        );
        for _ in 0..60 {
            w.step(1.0 / 60.0);
        }
        let p = w.body(k).unwrap().position;
        assert!((p.x - 1.0).abs() < 0.05, "it should have moved 1 unit in x, got {p:?}");
        assert!(p.y.abs() < 1e-4, "gravity should not have pulled it down: {p:?}");
    }

    #[test]
    fn solver_iterations_are_clamped_to_at_least_one() {
        // Zero would collect contacts and resolve none, which looks exactly
        // like collision being broken.
        let mut w = World::new();
        w.set_solver_iterations(0);
        floor(&mut w);
        let b = w.add(Body::dynamic(Vec3::new(0.0, 2.0, 0.0), Shape::sphere(0.5), 1.0));
        for _ in 0..300 {
            w.step(1.0 / 60.0);
        }
        assert!(w.body(b).unwrap().position.y > -1.0, "nothing was resolved");
    }

    #[test]
    fn simulation_is_deterministic() {
        let run = || {
            let mut w = World::new();
            w.add(Body::fixed(Vec3::new(0.0, -1.0, 0.0), Shape::aabb(Vec3::new(50.0, 1.0, 50.0))));
            for i in 0..40 {
                let f = i as f32;
                w.add(Body::dynamic(
                    Vec3::new((f * 0.37).sin() * 3.0, 3.0 + f * 0.6, (f * 0.53).cos() * 3.0),
                    Shape::sphere(0.4),
                    1.0,
                ));
            }
            for _ in 0..300 {
                w.step(1.0 / 60.0);
            }
            w.iter().map(|(_, b)| b.position).collect::<Vec<_>>()
        };
        let a = run();
        let b = run();
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(x.approx_eq(*y), "body {i} diverged: {x:?} vs {y:?}");
        }
    }

    #[test]
    fn a_moderate_scene_is_stable_over_a_long_run() {
        // Bodies spread over a floor, a few resting against each other. This
        // is the regime the solver is built for, and it must hold indefinitely.
        let mut w = World::new();
        floor(&mut w);
        for i in 0..24 {
            let f = i as f32;
            w.add(Body::dynamic(
                Vec3::new((f * 1.7).sin() * 12.0, 1.0 + f * 1.2, (f * 1.3).cos() * 12.0),
                Shape::sphere(0.45),
                1.0,
            ));
        }
        for step in 0..3_000 {
            w.step(1.0 / 60.0);
            if step % 500 == 0 {
                for (id, b) in w.iter() {
                    assert!(
                        b.position.y.is_finite() && b.position.x.is_finite(),
                        "body {id:?} diverged at step {step}: {:?}",
                        b.position
                    );
                    assert!(
                        b.position.y > -2.0,
                        "body {id:?} sank at step {step}: y={}",
                        b.position.y
                    );
                }
            }
        }
    }

    #[test]
    fn a_dense_pile_holds_and_loses_energy() {
        // Sixty spheres dropped into a four-unit area, piling several deep.
        //
        // THIS TEST USED TO FAIL, and the diagnosis in it was wrong. It ran on
        // the 200x200 floor and asserted that no body ended up below y=-5,
        // reporting "dense piles are not yet stable". Three rounds of solver
        // work went into it: warm starting tripled how long it held, more
        // velocity iterations changed nothing, Baumgarte bias made it worse.
        //
        // Then the failing body was actually printed. At the moment of failure
        // it was at **x = 100.7** — it had not sunk through the floor at all.
        // It had slid off the edge of it and was falling, correctly, through
        // empty space. Every solver measurement had been read against a
        // mechanism that was not happening.
        //
        // Why it slides: there is no friction, so a body keeps whatever
        // lateral velocity the pile's collapse gave it. Sixty spheres landing
        // on each other convert their potential energy into lateral motion,
        // and a frictionless pile therefore pancakes and spreads indefinitely.
        // That is correct for the physics as implemented, and `Body::friction`
        // is what changes it.
        //
        // What this test asserts is what the solver is actually responsible
        // for: **nothing sinks, and the energy goes down.** The floor is wide
        // enough that sliding off it is not what is under test; that case has
        // its own test below.
        let mut w = World::new();
        w.add(Body::fixed(Vec3::new(0.0, -1.0, 0.0), Shape::aabb(Vec3::new(500.0, 1.0, 500.0))));
        for i in 0..60 {
            let f = i as f32;
            w.add(Body::dynamic(
                Vec3::new((f * 0.9).sin() * 4.0, 2.0 + f * 0.4, (f * 0.7).cos() * 4.0),
                Shape::sphere(0.45),
                1.0,
            ));
        }

        let kinetic = |w: &World| -> f32 {
            w.iter()
                .filter(|(_, b)| b.kind.is_movable())
                .map(|(_, b)| 0.5 * b.velocity.length_squared())
                .sum()
        };

        let mut peak = 0.0_f32;
        for step in 0..3_000 {
            w.step(1.0 / 60.0);
            for (id, b) in w.iter().filter(|(_, b)| b.kind.is_movable()) {
                assert!(b.position.y.is_finite(), "body {id:?} diverged at step {step}");
                // Resting height is the radius, 0.45. Anything appreciably
                // below the floor's surface is a solver failure.
                assert!(b.position.y > -0.2, "body {id:?} sank at step {step}: y={}", b.position.y);
            }
            peak = peak.max(kinetic(&w));
        }

        // The pile must be shedding energy, not gaining it. A solver that
        // injects energy — as Baumgarte bias did here — fails this even while
        // nothing sinks.
        let settled = kinetic(&w);
        assert!(
            settled < peak * 0.05,
            "the pile is not settling: {settled:.3} against a peak of {peak:.3}"
        );
    }

    #[test]
    fn a_body_sliding_off_the_edge_of_a_floor_falls() {
        // The behaviour that the dense-pile test above mistook for a solver
        // failure for three rounds. It is correct: past the edge there is
        // nothing underneath.
        let mut w = World::new();
        let id = w.add(
            Body::dynamic(Vec3::new(99.0, 0.45, 0.0), Shape::sphere(0.45), 1.0)
                .with_velocity(Vec3::new(4.0, 0.0, 0.0)),
        );
        floor(&mut w);
        for _ in 0..240 {
            w.step(1.0 / 60.0);
        }
        let b = w.body(id).expect("alive");
        assert!(b.position.x > 100.0, "it should have crossed the edge: {:?}", b.position);
        assert!(b.position.y < -1.0, "it should be falling: {:?}", b.position);
    }

    #[test]
    fn friction_brings_a_sliding_body_to_rest() {
        // The whole point. Without this a body keeps whatever lateral velocity
        // it was given, forever, and a pile of them spreads indefinitely.
        let mut w = World::new();
        floor(&mut w);
        let id = w.add(
            Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0)
                .with_velocity(Vec3::new(5.0, 0.0, 0.0)),
        );
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        let b = w.body(id).expect("alive");
        assert!(b.velocity.length() < 0.05, "still sliding at {:?}", b.velocity);
        assert!(b.position.x > 0.0 && b.position.x < 40.0, "{:?}", b.position);
    }

    #[test]
    fn a_frictionless_body_keeps_sliding() {
        // Zero means zero. A solver that quietly applies a little friction
        // anyway makes an ice surface impossible to write.
        let mut w = World::new();
        w.add(
            Body::fixed(Vec3::new(0.0, -1.0, 0.0), Shape::aabb(Vec3::new(500.0, 1.0, 500.0)))
                .with_friction(0.0),
        );
        let id = w.add(
            Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0)
                .with_velocity(Vec3::new(5.0, 0.0, 0.0))
                .with_friction(0.0)
                .with_damping(1.0),
        );
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        let b = w.body(id).expect("alive");
        assert!(b.velocity.x > 4.9, "it should still be sliding: {:?}", b.velocity);
    }

    #[test]
    fn friction_combines_as_the_geometric_mean_so_zero_wins() {
        // Rubber on ice is ice. The geometric mean gives that for free; `min`
        // would too, but an average would not, and an average is the obvious
        // thing to write.
        let mut w = World::new();
        w.add(
            Body::fixed(Vec3::new(0.0, -1.0, 0.0), Shape::aabb(Vec3::new(500.0, 1.0, 500.0)))
                .with_friction(0.0),
        );
        let id = w.add(
            Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0)
                .with_velocity(Vec3::new(5.0, 0.0, 0.0))
                .with_friction(2.0)
                .with_damping(1.0),
        );
        for _ in 0..300 {
            w.step(1.0 / 60.0);
        }
        assert!(w.body(id).unwrap().velocity.x > 4.9, "the frictionless floor should win");
    }

    #[test]
    fn friction_scales_with_the_normal_force_it_is_pressed_by() {
        // Coulomb's law. A heavier body pressing harder is held harder, so the
        // two stop in a comparable distance rather than the heavy one sliding
        // further.
        let distance = |mass: f32| {
            let mut w = World::new();
            floor(&mut w);
            let id = w.add(
                Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), mass)
                    .with_velocity(Vec3::new(5.0, 0.0, 0.0)),
            );
            for _ in 0..600 {
                w.step(1.0 / 60.0);
            }
            w.body(id).unwrap().position.x
        };
        let light = distance(1.0);
        let heavy = distance(50.0);
        assert!(
            (heavy - light).abs() < light.max(heavy) * 0.5,
            "mass should barely matter: {light:.3} against {heavy:.3}"
        );
    }

    #[test]
    fn friction_does_not_hold_a_body_that_nothing_is_pressing() {
        // A contact with no normal impulse cannot resist sliding. Without this
        // check a body sticks to a wall it is merely brushing past.
        let mut w = World::new();
        // A wall to the side; gravity pulls the body down along its face.
        w.add(Body::fixed(Vec3::new(1.0, 0.0, 0.0), Shape::aabb(Vec3::new(0.5, 10.0, 10.0))));
        let id = w.add(Body::dynamic(Vec3::new(0.05, 5.0, 0.0), Shape::sphere(0.45), 1.0));
        for _ in 0..120 {
            w.step(1.0 / 60.0);
        }
        let b = w.body(id).expect("alive");
        assert!(b.position.y < 3.0, "it stuck to the wall: {:?}", b.position);
    }

    #[test]
    fn a_dense_pile_settles_and_stays_put() {
        // The scene that used to be `#[ignore]`d as a known limitation, with
        // the assertion it was always trying to make. Friction is what makes it
        // pass: before it, the pile converted its collapse into lateral motion
        // and spread to a radius of 121 units; now it settles by about step 500
        // and does not move again.
        let mut w = World::new();
        floor(&mut w);
        for i in 0..60 {
            let f = i as f32;
            w.add(Body::dynamic(
                Vec3::new((f * 0.9).sin() * 4.0, 2.0 + f * 0.4, (f * 0.7).cos() * 4.0),
                Shape::sphere(0.45),
                1.0,
            ));
        }
        for step in 0..3_000 {
            w.step(1.0 / 60.0);
            for (id, b) in w.iter().filter(|(_, b)| b.kind.is_movable()) {
                assert!(b.position.y > -0.2, "body {id:?} sank at step {step}: {:?}", b.position);
            }
        }

        let (kinetic, spread) = w.iter().filter(|(_, b)| b.kind.is_movable()).fold(
            (0.0_f32, 0.0_f32),
            |(ke, sp), (_, b)| {
                (ke + 0.5 * b.velocity.length_squared(), sp.max(b.position.x.hypot(b.position.z)))
            },
        );
        assert!(kinetic < 0.01, "the pile is still moving: {kinetic:.4}");
        // The spheres start within a radius of 5.63 and a settled pile spreads
        // a little as it flattens. 121 was the frictionless result.
        assert!(spread < 10.0, "the pile spread to {spread:.3}");
    }
}
