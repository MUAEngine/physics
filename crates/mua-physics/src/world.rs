// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! The simulation.

use std::collections::HashMap;

use mua_math::{Quat, Vec3};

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

/// A body moving slower than this counts as still, for sleeping.
///
/// Generous rather than tight: a resting contact keeps a small residual
/// velocity from the penetration slop, and a threshold below it means nothing
/// ever sleeps.
const SLEEP_VELOCITY: f32 = 0.08;

/// A body spinning slower than this counts as still, in radians per second.
///
/// Roughly a degree and a half per second: slow enough that nothing visible is
/// frozen, fast enough that the numerical residue of a settled contact does
/// not keep a pile awake forever.
const SLEEP_SPIN: f32 = 0.025;

/// Consecutive still steps before an island may sleep.
///
/// One second at 60 Hz. Short enough that a settled pile stops costing time
/// promptly, long enough that a body pausing at the top of a bounce does not
/// freeze in mid-air.
const SLEEP_STEPS: u32 = 60;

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
    sleep_enabled: bool,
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
            sleep_enabled: true,
            steps: 0,
        }
    }

    /// Sets gravity.
    pub fn set_gravity(&mut self, gravity: Vec3) {
        if gravity == self.gravity {
            return;
        }
        self.gravity = gravity;
        // Everything wakes. A sleeping body is not being integrated, so it
        // would otherwise keep resting against a floor that the new gravity no
        // longer presses it into — ignoring the change until something happened
        // to touch it.
        self.wake_all();
    }

    /// Wakes every body in the world.
    pub fn wake_all(&mut self) {
        for slot in &mut self.slots {
            if let Some(body) = slot.body.as_mut() {
                body.sleeping = false;
                body.still_steps = 0;
            }
        }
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

        // Anything that was resting against it has just lost what it was
        // resting on. Waking only its contact neighbours rather than the whole
        // world keeps a despawning projectile from costing a scene-wide wake.
        let neighbours: Vec<BodyId> = self.cache.keys().filter_map(|k| k.other(id)).collect();
        for n in neighbours {
            self.wake(n);
        }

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

    /// Mutably borrows a body, **waking it**.
    ///
    /// Anyone reaching for a mutable body is about to move it, retarget it or
    /// shove it, and a body that stayed asleep through that would ignore the
    /// change until something else happened to touch it. Waking here means a
    /// caller never has to know sleeping exists.
    ///
    /// The solver does not go through this path, or it would wake every
    /// sleeping body it looked at.
    pub fn body_mut(&mut self, id: BodyId) -> Option<&mut Body> {
        let body = self.body_mut_internal(id)?;
        body.sleeping = false;
        body.still_steps = 0;
        Some(body)
    }

    /// Mutably borrows a body without waking it. Internal to the solver.
    fn body_mut_internal(&mut self, id: BodyId) -> Option<&mut Body> {
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation == id.generation {
            slot.body.as_mut()
        } else {
            None
        }
    }

    /// Turns sleeping on or off. On by default.
    ///
    /// Off is for debugging a scene that is freezing when it should not, and
    /// for measuring what sleeping is worth. Turning it off wakes everything
    /// immediately, rather than leaving bodies frozen by a decision the world
    /// will no longer revisit.
    pub fn set_sleep_enabled(&mut self, enabled: bool) {
        self.sleep_enabled = enabled;
        if !enabled {
            for slot in &mut self.slots {
                if let Some(body) = slot.body.as_mut() {
                    body.sleeping = false;
                    body.still_steps = 0;
                }
            }
        }
    }

    /// `true` when sleeping is enabled.
    #[must_use]
    pub const fn sleep_enabled(&self) -> bool {
        self.sleep_enabled
    }

    /// Wakes a body and everything its island will reach next step.
    ///
    /// Waking one body is enough: the island is rebuilt every step, and an
    /// island with one awake member wakes entirely.
    pub fn wake(&mut self, id: BodyId) {
        if let Some(body) = self.body_mut_internal(id) {
            body.sleeping = false;
            body.still_steps = 0;
        }
    }

    /// How many bodies are currently asleep. Diagnostic.
    #[must_use]
    pub fn sleeping_count(&self) -> usize {
        self.iter().filter(|(_, b)| b.sleeping).count()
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

        // A world where nothing can move does not need a step. Not an
        // optimization of the solver — a settled scene skips the broad phase,
        // the narrow phase and the island build as well, which is what makes a
        // sleeping pile nearly free rather than merely cheaper.
        //
        // "Nothing can move" means every dynamic body is asleep and no
        // kinematic body is being driven. A kinematic body is the one thing
        // that can disturb a sleeping world from outside the solver, since the
        // application moves it directly.
        if !self.anything_can_move() {
            return;
        }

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
            // is pure cost. Sleeping bodies are deliberately still tested: the
            // narrow phase is cheap, and a complete contact set is what lets
            // islands be built and woken in one pass instead of one body per
            // step.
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

        // Contact islands — groups of bodies that can transmit force to each
        // other — are the unit of sleeping. A body is never slept on its own:
        // one jittering sphere at the top of a pile keeps the whole pile
        // awake, which is correct, because the pile is one mechanical system
        // and freezing half of it would make the other half rest on a lie.
        let islands = self.islands();
        self.wake_disturbed_islands(&islands);

        if self.contacts.is_empty() {
            self.update_sleep(&islands);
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
        self.update_sleep(&islands);
        self.evict_stale_contacts();
    }

    /// `true` when at least one body could move this step.
    fn anything_can_move(&self) -> bool {
        self.slots.iter().filter_map(|s| s.body.as_ref()).any(|b| {
            b.is_simulated()
                || (b.kind == BodyKind::Kinematic
                    && b.velocity.length_squared() > SLEEP_VELOCITY * SLEEP_VELOCITY)
        })
    }

    /// Groups bodies that are touching into islands.
    ///
    /// Union-find over this step's contacts, counting only pairs where **both**
    /// bodies are dynamic. A static body is not a member: a floor would
    /// otherwise join every pile in the level into one island, and nothing
    /// resting on that floor could ever sleep while anything on it moved.
    ///
    /// Islands are returned sorted, and built from the already-sorted contact
    /// list, so the result does not depend on hash iteration order (NFR-06).
    fn islands(&self) -> Vec<Vec<BodyId>> {
        fn find(parent: &mut HashMap<BodyId, BodyId>, id: BodyId) -> BodyId {
            let mut root = id;
            while let Some(&next) = parent.get(&root) {
                if next == root {
                    break;
                }
                root = next;
            }
            // Path compression, so a tall chain of contacts — which is exactly
            // what a deep pile is — does not make this quadratic.
            let mut walk = id;
            while let Some(&next) = parent.get(&walk) {
                if next == root {
                    break;
                }
                parent.insert(walk, root);
                walk = next;
            }
            root
        }

        let mut parent: HashMap<BodyId, BodyId> = HashMap::new();
        for (id, _) in self.iter().filter(|(_, b)| b.kind.is_movable()) {
            parent.insert(id, id);
        }
        for c in &self.contacts {
            let both_dynamic = self.body(c.a).is_some_and(|b| b.kind.is_movable())
                && self.body(c.b).is_some_and(|b| b.kind.is_movable());
            if !both_dynamic {
                continue;
            }
            let (ra, rb) = (find(&mut parent, c.a), find(&mut parent, c.b));
            if ra != rb {
                parent.insert(ra, rb);
            }
        }

        let mut grouped: HashMap<BodyId, Vec<BodyId>> = HashMap::new();
        let members: Vec<BodyId> = {
            let mut m: Vec<BodyId> = parent.keys().copied().collect();
            m.sort_unstable();
            m
        };
        for id in members {
            let root = find(&mut parent, id);
            grouped.entry(root).or_default().push(id);
        }
        let mut islands: Vec<Vec<BodyId>> = grouped.into_values().collect();
        islands.sort_unstable();
        islands
    }

    /// Wakes any island that something is doing anything to.
    ///
    /// Two ways an island is disturbed: one of its own members is awake, or a
    /// moving kinematic body is pressing on it. A fixed body never wakes
    /// anything — a floor is not news.
    fn wake_disturbed_islands(&mut self, islands: &[Vec<BodyId>]) {
        let mut disturbed: Vec<BodyId> = Vec::new();
        for c in &self.contacts {
            for (self_id, other_id) in [(c.a, c.b), (c.b, c.a)] {
                let (Some(me), Some(other)) = (self.body(self_id), self.body(other_id)) else {
                    continue;
                };
                if me.kind.is_movable()
                    && me.sleeping
                    && other.kind == BodyKind::Kinematic
                    && other.velocity.length_squared() > SLEEP_VELOCITY * SLEEP_VELOCITY
                {
                    disturbed.push(self_id);
                }
            }
        }
        for island in islands {
            let awake = island.iter().any(|id| self.body(*id).is_some_and(|b| !b.sleeping))
                || island.iter().any(|id| disturbed.contains(id));
            if awake {
                for id in island {
                    if let Some(b) = self.body_mut_internal(*id) {
                        if b.sleeping {
                            b.sleeping = false;
                            b.still_steps = 0;
                        }
                    }
                }
            }
        }
    }

    /// Counts still steps and sleeps islands that have stopped.
    fn update_sleep(&mut self, islands: &[Vec<BodyId>]) {
        if !self.sleep_enabled {
            return;
        }
        for slot in &mut self.slots {
            let Some(body) = slot.body.as_mut() else { continue };
            if !body.is_simulated() {
                continue;
            }
            // A body spinning in place is not still, however slowly its
            // centre is moving. Without the angular test a rolling ball sleeps
            // mid-roll and freezes in the air on the next slope.
            let spinning = body.angular_velocity.length_squared() > SLEEP_SPIN * SLEEP_SPIN;
            if !spinning && body.velocity.length_squared() < SLEEP_VELOCITY * SLEEP_VELOCITY {
                body.still_steps = body.still_steps.saturating_add(1);
            } else {
                body.still_steps = 0;
            }
        }

        for island in islands {
            let all_still = island
                .iter()
                .all(|id| self.body(*id).is_some_and(|b| b.still_steps >= SLEEP_STEPS));
            if !all_still {
                continue;
            }
            for id in island {
                if let Some(b) = self.body_mut_internal(*id) {
                    b.sleeping = true;
                    // Zeroed so that waking does not resume a stale drift from
                    // whatever the body was doing a thousand steps ago.
                    b.velocity = Vec3::ZERO;
                    b.angular_velocity = Vec3::ZERO;
                }
            }
        }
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
            let point = c.point;
            self.apply_impulse_at(c.a, -impulse, point);
            self.apply_impulse_at(c.b, impulse, point);
        }
        self.contacts = contacts;
    }

    /// Applies an impulse at a point, which changes spin as well as velocity.
    ///
    /// `omega += I⁻¹ (r × J)`. Dropping the angular half is what made every
    /// sphere in this engine slide instead of roll.
    fn apply_impulse_at(&mut self, id: BodyId, impulse: Vec3, point: Vec3) {
        if let Some(body) = self.body_mut_internal(id) {
            if !body.is_simulated() {
                return;
            }
            body.velocity += impulse * body.inverse_mass;
            let offset = point - body.position;
            let torque = offset.cross(impulse);
            body.angular_velocity += body.apply_inverse_inertia(torque);
        }
    }

    /// One velocity-solver pass over every contact.
    fn solve_velocities(&mut self) {
        let mut contacts = std::mem::take(&mut self.contacts);
        for c in &mut contacts {
            let (Some(a), Some(b)) = (self.body(c.a).copied(), self.body(c.b).copied()) else {
                continue;
            };
            // Zero when neither body can move *this step*, which includes both
            // being asleep. This is where sleeping actually pays: a settled
            // pile falls out of every solver pass here.
            let inv_sum = a.effective_inverse_mass() + b.effective_inverse_mass();
            if inv_sum <= 0.0 {
                continue;
            }

            let ra = c.point - a.position;
            let rb = c.point - b.position;
            // The *effective* mass along the normal includes how much the
            // bodies will spin rather than translate. Without the angular
            // terms a glancing impulse at the rim of a sphere is as hard to
            // apply as one through its centre, which is wrong in the direction
            // that makes stacks jitter.
            let angular = c.normal.dot(
                a.apply_inverse_inertia(ra.cross(c.normal)).cross(ra)
                    + b.apply_inverse_inertia(rb.cross(c.normal)).cross(rb),
            );
            let effective = inv_sum + angular;
            if effective <= 0.0 {
                continue;
            }

            let relative = b.velocity_at(rb) - a.velocity_at(ra);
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
            let delta = -(1.0 + restitution) * along_normal / effective;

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
                let point = c.point;
                self.apply_impulse_at(c.a, -impulse, point);
                self.apply_impulse_at(c.b, impulse, point);
            }

            self.solve_friction(c, inv_sum, a.friction, b.friction);
            self.solve_rolling(c, a.rolling_friction, b.rolling_friction);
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

        let ra = c.point - a.position;
        let rb = c.point - b.position;
        let relative = b.velocity_at(rb) - a.velocity_at(ra);
        let tangential = relative - c.normal * relative.dot(c.normal);
        let speed = tangential.length();

        // The same effective-mass correction as the normal impulse, along the
        // slide direction. This is the term that converts a sliding ball into
        // a rolling one: friction at the contact point spins it up, and the
        // spin is what carries it forward once sliding stops.
        let effective = if speed > 1.0e-6 {
            let direction = tangential / speed;
            let angular = direction.dot(
                a.apply_inverse_inertia(ra.cross(direction)).cross(ra)
                    + b.apply_inverse_inertia(rb.cross(direction)).cross(rb),
            );
            (inv_sum + angular).max(1.0e-6)
        } else {
            inv_sum
        };

        let old = c.accumulated_friction;
        // The impulse that would stop the sliding outright — against the
        // slide, hence the minus, in the same sign convention the normal
        // impulse uses (applied as `-x` to `a` and `+x` to `b`). Coulomb's
        // limit then decides how much of it is actually available.
        let delta = if speed > 1.0e-6 { -tangential / effective } else { Vec3::ZERO };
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
            let point = c.point;
            self.apply_impulse_at(c.a, -applied, point);
            self.apply_impulse_at(c.b, applied, point);
        }
    }

    /// Rolling resistance for one contact.
    ///
    /// Applied as a torque against the relative spin, limited by the normal
    /// impulse the way sliding friction is. Without it a ball on a flat floor
    /// rolls until something stops it — which is very nearly true of a ball
    /// bearing on glass, and looks wrong for everything else.
    ///
    /// Not a full rolling-resistance model: that depends on how far the contact
    /// patch is displaced by deformation, and nothing here deforms.
    fn solve_rolling(&mut self, c: &Contact, ra_coefficient: f32, rb_coefficient: f32) {
        let mu = (ra_coefficient * rb_coefficient).sqrt();
        if mu <= 0.0 || c.accumulated_impulse <= 0.0 {
            return;
        }
        let (Some(a), Some(b)) = (self.body(c.a).copied(), self.body(c.b).copied()) else {
            return;
        };
        let relative_spin = b.angular_velocity - a.angular_velocity;
        let magnitude = relative_spin.length();
        if magnitude < 1.0e-6 {
            return;
        }
        let axis = relative_spin / magnitude;

        // How much angular impulse the two bodies would need to stop spinning
        // relative to each other about this axis.
        let resistance = axis.dot(a.apply_inverse_inertia(axis) + b.apply_inverse_inertia(axis));
        if resistance <= 1.0e-9 {
            return;
        }
        let stop = magnitude / resistance;
        let limit = mu * c.accumulated_impulse;
        let applied = axis * -stop.min(limit);

        if let Some(body) = self.body_mut_internal(c.a) {
            if body.is_simulated() {
                body.angular_velocity -= body.apply_inverse_inertia(applied);
            }
        }
        if let Some(body) = self.body_mut_internal(c.b) {
            if body.is_simulated() {
                body.angular_velocity += body.apply_inverse_inertia(applied);
            }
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
            let inv_sum = a.effective_inverse_mass() + b.effective_inverse_mass();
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
            if let Some(ba) = self.body_mut_internal(c.a) {
                if ba.is_simulated() {
                    ba.position -= push * ba.inverse_mass;
                }
            }
            if let Some(bb) = self.body_mut_internal(c.b) {
                if bb.is_simulated() {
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
            if body.sleeping {
                // No gravity, no movement, no accumulated drift. A sleeping
                // body is exactly where it was left, which is the other half of
                // why sleeping is worth having: a pile that sleeps cannot creep.
                continue;
            }
            body.velocity += gravity * dt;
            body.velocity *= body.damping;
            body.angular_velocity *= body.angular_damping;

            // q' = q + 0.5 * omega ⊗ q * dt, renormalized. First-order and
            // therefore wrong by O(dt²) for a fast spin, which is the standard
            // trade: an exact exponential map costs a trig call per body per
            // step and buys accuracy nothing here can see.
            let spin = Quat::new(
                body.angular_velocity.x,
                body.angular_velocity.y,
                body.angular_velocity.z,
                0.0,
            );
            let derivative = spin.mul_quat(body.orientation);
            let scaled = 0.5 * dt;
            body.orientation = Quat::new(
                body.orientation.x + derivative.x * scaled,
                body.orientation.y + derivative.y * scaled,
                body.orientation.z + derivative.z * scaled,
                body.orientation.w + derivative.w * scaled,
            )
            .normalize();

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

    /// Sixty spheres dropped into a four-unit area.
    fn dense_pile(w: &mut World) {
        floor(w);
        for i in 0..60 {
            let f = i as f32;
            w.add(Body::dynamic(
                Vec3::new((f * 0.9).sin() * 4.0, 2.0 + f * 0.4, (f * 0.7).cos() * 4.0),
                Shape::sphere(0.45),
                1.0,
            ));
        }
    }

    #[test]
    fn a_settled_pile_goes_to_sleep() {
        let mut w = World::new();
        dense_pile(&mut w);
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        assert_eq!(w.sleeping_count(), 60, "the whole pile should be asleep");
    }

    #[test]
    fn a_sleeping_pile_does_not_creep() {
        // The other half of why sleeping is worth having. A body that is not
        // integrated cannot accumulate a thousandth of a unit per step.
        let mut w = World::new();
        dense_pile(&mut w);
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        let before: Vec<Vec3> = w.iter().map(|(_, b)| b.position).collect();
        for _ in 0..2_000 {
            w.step(1.0 / 60.0);
        }
        let after: Vec<Vec3> = w.iter().map(|(_, b)| b.position).collect();
        assert_eq!(before, after, "a sleeping pile must be bit-identical after 2000 steps");
    }

    #[test]
    fn sleeping_costs_nothing_in_correctness_only_in_motion() {
        // A body resting *on* a sleeping body must stay up. The sleeping body
        // is treated as immovable, exactly as a floor is, so this is the test
        // that the effective-inverse-mass path is right.
        let mut w = World::new();
        floor(&mut w);
        let lower = w.add(Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0));
        for _ in 0..300 {
            w.step(1.0 / 60.0);
        }
        assert!(w.body(lower).unwrap().sleeping, "the lower body should be asleep");

        let upper = w.add(Body::dynamic(Vec3::new(0.0, 3.0, 0.0), Shape::sphere(0.45), 1.0));
        for _ in 0..300 {
            w.step(1.0 / 60.0);
        }
        let u = w.body(upper).unwrap();
        assert!(u.position.y > 1.0, "it fell through the sleeping body: {:?}", u.position);
    }

    #[test]
    fn dropping_a_body_on_a_sleeping_pile_wakes_it() {
        let mut w = World::new();
        dense_pile(&mut w);
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        assert_eq!(w.sleeping_count(), 60);

        w.add(Body::dynamic(Vec3::new(0.0, 8.0, 0.0), Shape::sphere(0.45), 5.0));
        let mut woke = false;
        for _ in 0..180 {
            w.step(1.0 / 60.0);
            if w.sleeping_count() < 60 {
                woke = true;
                break;
            }
        }
        assert!(woke, "the impact should have woken part of the pile");
    }

    #[test]
    fn an_island_is_the_unit_of_sleeping_not_a_body() {
        // Two piles far apart. Disturbing one must not wake the other — that
        // is the whole reason islands exist rather than a global awake flag.
        let mut w = World::new();
        floor(&mut w);
        let mut near = Vec::new();
        let mut far = Vec::new();
        for i in 0..4 {
            let f = i as f32;
            near.push(w.add(Body::dynamic(
                Vec3::new(0.0, 0.45 + f * 0.9, 0.0),
                Shape::sphere(0.45),
                1.0,
            )));
            far.push(w.add(Body::dynamic(
                Vec3::new(40.0, 0.45 + f * 0.9, 0.0),
                Shape::sphere(0.45),
                1.0,
            )));
        }
        for _ in 0..400 {
            w.step(1.0 / 60.0);
        }
        assert_eq!(w.sleeping_count(), 8, "both stacks should be asleep");

        // Shove the top of the near stack sideways.
        w.body_mut(near[3]).expect("alive").velocity = Vec3::new(3.0, 0.0, 0.0);
        w.step(1.0 / 60.0);

        assert!(
            far.iter().all(|id| w.body(*id).unwrap().sleeping),
            "the far stack must still be asleep"
        );
        assert!(
            near.iter().any(|id| !w.body(*id).unwrap().sleeping),
            "the near stack must have woken"
        );
    }

    #[test]
    fn taking_a_mutable_borrow_wakes_a_body() {
        // Anyone reaching for `body_mut` is about to change something. A body
        // that stayed asleep through that would ignore the change.
        let mut w = World::new();
        floor(&mut w);
        let id = w.add(Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0));
        for _ in 0..300 {
            w.step(1.0 / 60.0);
        }
        assert!(w.body(id).unwrap().sleeping);
        let _ = w.body_mut(id);
        assert!(!w.body(id).unwrap().sleeping, "body_mut must wake");
    }

    #[test]
    fn waking_explicitly_works_and_sleeping_can_be_turned_off() {
        let mut w = World::new();
        floor(&mut w);
        let id = w.add(Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0));
        for _ in 0..300 {
            w.step(1.0 / 60.0);
        }
        assert!(w.body(id).unwrap().sleeping);
        w.wake(id);
        assert!(!w.body(id).unwrap().sleeping);

        w.set_sleep_enabled(false);
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        assert_eq!(w.sleeping_count(), 0, "nothing may sleep when sleeping is off");
        assert!(!w.sleep_enabled());
    }

    #[test]
    fn disabling_sleeping_wakes_what_is_already_asleep() {
        // Otherwise a body frozen by a decision the world will no longer
        // revisit stays frozen forever.
        let mut w = World::new();
        floor(&mut w);
        let id = w.add(Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0));
        for _ in 0..300 {
            w.step(1.0 / 60.0);
        }
        assert!(w.body(id).unwrap().sleeping);
        w.set_sleep_enabled(false);
        assert!(!w.body(id).unwrap().sleeping);
    }

    #[test]
    fn a_body_at_the_apex_of_a_throw_does_not_freeze_in_mid_air() {
        // Its velocity passes through zero there. A sleep threshold measured
        // over a single step would catch it; one second of stillness does not.
        let mut w = World::new();
        floor(&mut w);
        let id = w.add(
            Body::dynamic(Vec3::new(0.0, 1.0, 0.0), Shape::sphere(0.45), 1.0)
                .with_velocity(Vec3::new(0.0, 12.0, 0.0)),
        );
        let mut highest = 0.0_f32;
        for _ in 0..120 {
            w.step(1.0 / 60.0);
            let b = w.body(id).unwrap();
            highest = highest.max(b.position.y);
            assert!(!b.sleeping, "it fell asleep in the air at y={}", b.position.y);
        }
        assert!(highest > 5.0, "it should have gone up: {highest}");
    }

    #[test]
    fn a_kinematic_body_pressing_on_a_sleeping_island_wakes_it() {
        // A moving platform is the case that a "wake on contact with something
        // awake" rule misses, because a kinematic body is not an island member.
        let mut w = World::new();
        floor(&mut w);
        let ball = w.add(Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0));
        for _ in 0..300 {
            w.step(1.0 / 60.0);
        }
        assert!(w.body(ball).unwrap().sleeping);

        let pusher = w.add(
            Body::kinematic(Vec3::new(-3.0, 0.45, 0.0), Shape::cube(0.5))
                .with_velocity(Vec3::new(2.0, 0.0, 0.0)),
        );
        let _ = pusher;
        for _ in 0..120 {
            w.step(1.0 / 60.0);
        }
        assert!(!w.body(ball).unwrap().sleeping, "the platform should have woken it");
        assert!(w.body(ball).unwrap().position.x > 0.1, "and pushed it");
    }

    #[test]
    fn sleeping_is_what_keeps_a_settled_pile_a_pile() {
        // Sleeping turns out to be more than an optimization here, and it is
        // worth being exact about why.
        //
        // With sleeping off, this pile keeps slowly flattening. After 1,200
        // steps it is **0.445 units high** — one sphere deep, completely
        // pancaked. With sleeping on it stops at **1.33**, two layers, which is
        // where it actually came to rest.
        //
        // Neither is a bug. Sliding friction cannot hold a sphere resting on
        // two other spheres indefinitely: the contact normals are steep, and
        // with no rolling resistance — nothing in this solver rotates — a tiny
        // residual velocity keeps converting into a slightly flatter pile,
        // forever. Freezing a mechanical system that has stopped moving is the
        // standard answer, and it is why every engine ships it.
        //
        // What both runs agree on is the part the solver is responsible for:
        // everything comes to rest and nothing sinks.
        let settle = |sleep: bool| -> (f32, f32, f32) {
            let mut w = World::new();
            w.set_sleep_enabled(sleep);
            dense_pile(&mut w);
            for _ in 0..1_200 {
                w.step(1.0 / 60.0);
            }
            w.iter().filter(|(_, b)| b.kind.is_movable()).fold(
                (0.0_f32, f32::MAX, 0.0_f32),
                |(top, lowest, ke), (_, b)| {
                    (
                        top.max(b.position.y),
                        lowest.min(b.position.y),
                        ke + 0.5 * b.velocity.length_squared(),
                    )
                },
            )
        };
        let (top_asleep, low_asleep, ke_asleep) = settle(true);
        let (top_awake, low_awake, ke_awake) = settle(false);

        assert!(ke_asleep < 0.01 && ke_awake < 0.01, "both must rest: {ke_asleep} {ke_awake}");
        assert!(
            low_asleep > -0.2 && low_awake > -0.2,
            "nothing may sink: {low_asleep} {low_awake}"
        );

        // The measured numbers above. Asserted so that a change to the sleep
        // thresholds that quietly lets the pile collapse shows up here.
        let one_sphere_deep = 0.45 * 2.0;
        assert!(
            top_asleep > one_sphere_deep,
            "a slept pile should still be stacked, not flat: {top_asleep:.3}"
        );
        assert!(
            top_awake < top_asleep,
            "the awake pile should be the flatter one: {top_awake:.3} against {top_asleep:.3}"
        );
    }
    #[test]
    fn a_settled_world_costs_almost_nothing_to_step() {
        // The whole point of sleeping. A settled scene skips the broad phase,
        // the narrow phase and the island build, not merely the solver — so
        // the saving is not 20%, it is the whole step.
        let cost = |sleep: bool| -> f64 {
            let mut w = World::new();
            w.set_sleep_enabled(sleep);
            dense_pile(&mut w);
            for _ in 0..600 {
                w.step(1.0 / 60.0);
            }
            let t = std::time::Instant::now();
            for _ in 0..600 {
                w.step(1.0 / 60.0);
            }
            t.elapsed().as_secs_f64() / 600.0
        };
        let asleep = cost(true);
        let awake = cost(false);
        // Measured at roughly 0.1 us against 57 us. A factor of ten is asserted
        // rather than the measured 500, because a test that fails on a loaded
        // machine is worse than a loose bound.
        assert!(
            asleep * 10.0 < awake,
            "a settled scene should be nearly free: {:.3} us against {:.3} us",
            asleep * 1.0e6,
            awake * 1.0e6
        );
    }

    #[test]
    fn changing_gravity_wakes_everything() {
        // A sleeping body is not integrated, so it would otherwise keep resting
        // against a floor the new gravity no longer presses it into.
        let mut w = World::new();
        dense_pile(&mut w);
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        assert_eq!(w.sleeping_count(), 60);

        w.set_gravity(Vec3::new(0.0, 9.81, 0.0));
        assert_eq!(w.sleeping_count(), 0, "reversing gravity must wake the world");
        for _ in 0..60 {
            w.step(1.0 / 60.0);
        }
        let highest = w
            .iter()
            .filter(|(_, b)| b.kind.is_movable())
            .fold(0.0_f32, |h, (_, b)| h.max(b.position.y));
        assert!(highest > 2.0, "they should be rising: {highest}");
    }

    #[test]
    fn setting_the_same_gravity_does_not_wake_anything() {
        // Otherwise a per-frame `set_gravity(world.gravity())` — which is a
        // perfectly reasonable thing for an application to do — would keep the
        // entire scene awake forever.
        let mut w = World::new();
        dense_pile(&mut w);
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        w.set_gravity(w.gravity());
        assert_eq!(w.sleeping_count(), 60);
    }

    #[test]
    fn removing_a_body_wakes_what_was_resting_on_it() {
        // Pull the bottom body out of a stack and the one above has nothing
        // underneath. Asleep, it would hang in the air.
        let mut w = World::new();
        floor(&mut w);
        let lower = w.add(Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0));
        let upper = w.add(Body::dynamic(Vec3::new(0.0, 1.35, 0.0), Shape::sphere(0.45), 1.0));
        for _ in 0..400 {
            w.step(1.0 / 60.0);
        }
        assert!(w.body(upper).unwrap().sleeping, "the stack should be asleep");
        let resting_height = w.body(upper).unwrap().position.y;

        w.remove(lower);
        assert!(!w.body(upper).unwrap().sleeping, "removing its support must wake it");
        for _ in 0..120 {
            w.step(1.0 / 60.0);
        }
        assert!(
            w.body(upper).unwrap().position.y < resting_height - 0.3,
            "it should have fallen: {:?}",
            w.body(upper).unwrap().position
        );
    }
    #[test]
    fn friction_spins_a_sliding_sphere_up_until_it_rolls() {
        // The headline of angular dynamics. A sphere pushed along the floor
        // used to slide to a stop; now friction at the contact point — which is
        // below its centre — spins it, and the spin carries it on.
        //
        // Rolling without slipping means v = omega x r. For a sphere moving
        // along +X resting on a floor below it, the contact offset is -Y, so
        // the spin is about -Z.
        let mut w = World::new();
        floor(&mut w);
        let id = w.add(
            Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0)
                .with_rolling_friction(0.0)
                .with_damping(1.0),
        );
        w.body_mut(id).expect("alive").velocity = Vec3::new(4.0, 0.0, 0.0);

        for _ in 0..240 {
            w.step(1.0 / 60.0);
        }
        let b = w.body(id).expect("alive");
        assert!(b.angular_velocity.z < -1.0, "it should be spinning: {:?}", b.angular_velocity);

        // Rolling condition: the surface speed matches the centre speed.
        let surface = -b.angular_velocity.z * 0.45;
        assert!(
            (surface - b.velocity.x).abs() < 0.4,
            "not rolling: centre {:.3}, surface {:.3}",
            b.velocity.x,
            surface
        );
        // And it kept most of its speed, rather than being stopped by friction.
        assert!(b.velocity.x > 2.0, "a rolling ball should not have stopped: {:?}", b.velocity);
    }

    #[test]
    fn a_spinning_sphere_set_down_on_the_floor_drives_itself_forward() {
        // The reverse of the above, and the test that the coupling runs both
        // ways: spin alone, with no initial velocity, must turn into motion.
        let mut w = World::new();
        floor(&mut w);
        let id = w.add(
            Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0)
                .with_angular_velocity(Vec3::new(0.0, 0.0, -8.0))
                .with_rolling_friction(0.0)
                .with_damping(1.0)
                .with_angular_damping(1.0),
        );
        for _ in 0..120 {
            w.step(1.0 / 60.0);
        }
        let b = w.body(id).expect("alive");
        assert!(b.velocity.x > 0.5, "backspin should have driven it along +X: {:?}", b.velocity);
    }

    #[test]
    fn rolling_resistance_eventually_stops_a_rolling_ball() {
        // Without it a ball rolls until something stops it, which is very
        // nearly true of a ball bearing on glass and looks wrong for anything
        // else.
        let mut w = World::new();
        w.add(Body::fixed(Vec3::new(0.0, -1.0, 0.0), Shape::aabb(Vec3::new(500.0, 1.0, 500.0))));
        let id = w.add(
            Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0)
                .with_velocity(Vec3::new(4.0, 0.0, 0.0))
                .with_rolling_friction(0.2),
        );
        for _ in 0..1_200 {
            w.step(1.0 / 60.0);
        }
        let b = w.body(id).expect("alive");
        assert!(
            b.velocity.length() < 0.2 && b.angular_velocity.length() < 1.0,
            "it should have come to rest: v={:?} w={:?}",
            b.velocity,
            b.angular_velocity
        );
    }

    #[test]
    fn a_frictionless_sphere_slides_without_spinning() {
        // No friction means no torque at the contact, so nothing starts it
        // spinning. If this test ever shows spin, the angular path is inventing
        // energy.
        let mut w = World::new();
        w.add(
            Body::fixed(Vec3::new(0.0, -1.0, 0.0), Shape::aabb(Vec3::new(500.0, 1.0, 500.0)))
                .with_friction(0.0),
        );
        let id = w.add(
            Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0)
                .with_velocity(Vec3::new(4.0, 0.0, 0.0))
                .with_friction(0.0)
                .with_damping(1.0),
        );
        for _ in 0..240 {
            w.step(1.0 / 60.0);
        }
        let b = w.body(id).expect("alive");
        assert!(b.angular_velocity.length() < 0.05, "it should not spin: {:?}", b.angular_velocity);
        assert!(b.velocity.x > 3.9, "and it should still be sliding: {:?}", b.velocity);
    }

    #[test]
    fn orientation_follows_angular_velocity() {
        // Half a turn about Y in one second at pi radians per second.
        let mut w = World::new();
        let id = w.add(
            Body::dynamic(Vec3::new(0.0, 100.0, 0.0), Shape::cube(0.5), 1.0)
                .with_angular_velocity(Vec3::new(0.0, std::f32::consts::PI, 0.0))
                .with_angular_damping(1.0),
        );
        for _ in 0..60 {
            w.step(1.0 / 60.0);
        }
        let b = w.body(id).expect("alive");
        // +X should now point along -X.
        let rotated = b.orientation.mul_vec3(Vec3::X);
        assert!(
            (rotated.x + 1.0).abs() < 0.05 && rotated.z.abs() < 0.05,
            "half a turn about Y should take +X to -X: {rotated:?}"
        );
        // And the quaternion stays normalized, or everything downstream drifts.
        assert!((b.orientation.length() - 1.0).abs() < 1.0e-4);
    }

    #[test]
    fn a_body_with_nothing_touching_it_keeps_its_spin() {
        // No contacts, no damping: angular momentum is conserved because
        // nothing is there to take it.
        let mut w = World::new();
        let id = w.add(
            Body::dynamic(Vec3::new(0.0, 100.0, 0.0), Shape::sphere(0.5), 1.0)
                .with_angular_velocity(Vec3::new(1.0, 2.0, -3.0))
                .with_angular_damping(1.0),
        );
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        let b = w.body(id).expect("alive");
        assert!(
            (b.angular_velocity - Vec3::new(1.0, 2.0, -3.0)).length() < 1.0e-3,
            "spin changed with nothing to change it: {:?}",
            b.angular_velocity
        );
    }

    #[test]
    fn angular_damping_bleeds_spin_away() {
        let mut w = World::new();
        let id = w.add(
            Body::dynamic(Vec3::new(0.0, 100.0, 0.0), Shape::sphere(0.5), 1.0)
                .with_angular_velocity(Vec3::new(0.0, 10.0, 0.0))
                .with_angular_damping(0.9),
        );
        for _ in 0..120 {
            w.step(1.0 / 60.0);
        }
        let spin = w.body(id).expect("alive").angular_velocity.length();
        assert!(spin < 1.0, "damping should have taken most of it: {spin}");
    }

    #[test]
    fn inertia_matches_the_shape() {
        // A solid sphere is 2/5 m r^2 about every axis; a box differs per axis,
        // and the long axis is the easy one to spin about.
        let sphere = Body::dynamic(Vec3::ZERO, Shape::sphere(2.0), 3.0);
        let expected = 1.0 / (0.4 * 3.0 * 4.0);
        let inverse = sphere.inverse_inertia_local();
        assert!((inverse.x - expected).abs() < 1.0e-5, "{inverse:?} against {expected}");
        assert!((inverse.x - inverse.y).abs() < 1.0e-6, "a sphere is isotropic");

        let slab = Body::dynamic(Vec3::ZERO, Shape::aabb(Vec3::new(4.0, 0.5, 0.5)), 1.0);
        let inverse = slab.inverse_inertia_local();
        assert!(inverse.x > inverse.y, "the long axis should be the easiest to spin about");

        // And nothing immovable rotates.
        assert_eq!(Body::fixed(Vec3::ZERO, Shape::cube(1.0)).inverse_inertia_local(), Vec3::ZERO);
        assert_eq!(
            Body::kinematic(Vec3::ZERO, Shape::cube(1.0)).inverse_inertia_local(),
            Vec3::ZERO
        );
    }

    #[test]
    fn the_inertia_tensor_rotates_with_the_body() {
        // R I⁻¹ Rᵀ. For a slab, spinning about its long axis is easy; turn the
        // body a quarter turn and that ease must follow it.
        let slab = Body::dynamic(Vec3::ZERO, Shape::aabb(Vec3::new(4.0, 0.5, 0.5)), 1.0);
        let easy_unrotated = slab.apply_inverse_inertia(Vec3::X).length();

        let turned =
            slab.with_orientation(Quat::from_axis_angle(Vec3::Z, std::f32::consts::FRAC_PI_2));
        let easy_rotated = turned.apply_inverse_inertia(Vec3::Y).length();
        assert!(
            (easy_unrotated - easy_rotated).abs() < 1.0e-3,
            "the long axis moved to +Y, so spinning about +Y should now be as easy: \
             {easy_unrotated} against {easy_rotated}"
        );
    }

    #[test]
    fn a_sphere_s_inertia_does_not_depend_on_its_orientation() {
        // Which is exactly why rolling is exact here and a tumbling crate is
        // not: a sphere's collision shape and its inertia are both unchanged by
        // rotation.
        let plain = Body::dynamic(Vec3::ZERO, Shape::sphere(0.7), 2.0);
        let turned = plain
            .with_orientation(Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize(), 1.1));
        let a = plain.apply_inverse_inertia(Vec3::new(0.3, -0.7, 0.2));
        let b = turned.apply_inverse_inertia(Vec3::new(0.3, -0.7, 0.2));
        assert!((a - b).length() < 1.0e-5, "{a:?} against {b:?}");
    }

    #[test]
    fn a_spinning_body_does_not_fall_asleep() {
        // Its centre is still. Without the angular test it would freeze
        // mid-roll, and then hang in the air on the next slope.
        let mut w = World::new();
        floor(&mut w);
        let id = w.add(
            Body::dynamic(Vec3::new(0.0, 0.45, 0.0), Shape::sphere(0.45), 1.0)
                .with_angular_velocity(Vec3::new(0.0, 6.0, 0.0))
                .with_angular_damping(1.0)
                .with_rolling_friction(0.0),
        );
        for _ in 0..300 {
            w.step(1.0 / 60.0);
        }
        let b = w.body(id).expect("alive");
        assert!(!b.sleeping, "it is still spinning at {:?}", b.angular_velocity);
        assert!(b.angular_velocity.length() > 1.0);
    }

    #[test]
    fn sleeping_stops_a_body_spinning() {
        // And when it does sleep, the spin is zeroed with the velocity, so
        // waking a thousand steps later does not resume a stale rotation.
        let mut w = World::new();
        floor(&mut w);
        let id = w.add(Body::dynamic(Vec3::new(0.0, 2.0, 0.0), Shape::sphere(0.45), 1.0));
        for _ in 0..600 {
            w.step(1.0 / 60.0);
        }
        let b = w.body(id).expect("alive");
        assert!(b.sleeping);
        assert_eq!(b.angular_velocity, Vec3::ZERO);
    }

    #[test]
    fn the_angular_solver_does_not_add_energy_to_a_resting_pile() {
        // The failure mode of a badly coupled angular term: contacts feed spin,
        // spin feeds contacts, and a settled pile slowly boils. The pile tests
        // above would still pass while this one would not.
        let mut w = World::new();
        dense_pile(&mut w);
        let mut peak_spin = 0.0_f32;
        for _ in 0..1_200 {
            w.step(1.0 / 60.0);
            for (_, b) in w.iter().filter(|(_, b)| b.kind.is_movable()) {
                peak_spin = peak_spin.max(b.angular_velocity.length());
            }
        }
        let final_spin = w
            .iter()
            .filter(|(_, b)| b.kind.is_movable())
            .fold(0.0_f32, |m, (_, b)| m.max(b.angular_velocity.length()));
        assert!(peak_spin > 0.1, "the spheres should have spun at all while settling");
        assert!(final_spin < 0.05, "the pile is still spinning: {final_spin}");
    }

    #[test]
    fn rotation_is_deterministic() {
        // NFR-06 applies to the angular path too, and the inertia tensor is the
        // easiest place to introduce an ordering dependence.
        let run = || {
            let mut w = World::new();
            floor(&mut w);
            for i in 0..12 {
                let f = i as f32;
                w.add(
                    Body::dynamic(
                        Vec3::new((f * 0.7).sin() * 2.0, 1.0 + f * 0.6, (f * 1.1).cos() * 2.0),
                        Shape::sphere(0.4),
                        1.0,
                    )
                    .with_angular_velocity(Vec3::new(f * 0.1, 1.0, -f * 0.2)),
                );
            }
            for _ in 0..600 {
                w.step(1.0 / 60.0);
            }
            w.iter().map(|(_, b)| (b.position, b.angular_velocity)).collect::<Vec<_>>()
        };
        let a = run();
        let b = run();
        assert_eq!(a.len(), b.len());
        for (i, ((pa, wa), (pb, wb))) in a.iter().zip(b.iter()).enumerate() {
            assert!(pa.approx_eq(*pb), "body {i} position diverged");
            assert!(wa.approx_eq(*wb), "body {i} spin diverged");
        }
    }
}
