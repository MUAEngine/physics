// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Narrow phase: exact shape tests and ray casts.

use mua_math::Vec3;

use crate::body::{Body, BodyId, Shape};

/// A point where two bodies touch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    /// The first body.
    pub a: BodyId,
    /// The second body.
    pub b: BodyId,
    /// Unit vector pointing from `a` toward `b`.
    pub normal: Vec3,
    /// How far the shapes overlap, always positive.
    pub depth: f32,
    /// Where the shapes touch, in world space.
    ///
    /// Needed for angular response: an impulse applied away from a body's
    /// centre produces a torque, and that offset is the whole difference
    /// between a sphere that slides and one that rolls.
    pub point: Vec3,
    /// Total tangential impulse applied to this contact so far.
    ///
    /// A vector in the contact plane rather than two scalars against a tangent
    /// basis: the basis would have to be stored and kept consistent across
    /// frames for warm starting to mean anything, and for a solver with no
    /// angular terms the vector form carries the same information.
    pub accumulated_friction: Vec3,
    /// Total normal impulse applied to this contact so far.
    ///
    /// Carried across frames by the contact cache. This is what makes a stack
    /// converge: a contact that has been holding weight for a hundred frames
    /// starts the next frame already knowing roughly how much force that
    /// takes, instead of rediscovering it from zero every time.
    pub accumulated_impulse: f32,
}

/// Identifies a contact across frames, so its impulse can be carried forward.
///
/// Ordered, so `(a, b)` and `(b, a)` are the same key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ContactKey(BodyId, BodyId);

impl ContactKey {
    /// The other body in this pair, if `id` is one of them.
    ///
    /// For finding what was touching a body that is about to be removed.
    #[must_use]
    pub fn other(&self, id: BodyId) -> Option<BodyId> {
        if self.0 == id {
            Some(self.1)
        } else if self.1 == id {
            Some(self.0)
        } else {
            None
        }
    }

    /// The key for a pair, in canonical order.
    #[must_use]
    pub fn new(a: BodyId, b: BodyId) -> Self {
        if a <= b {
            Self(a, b)
        } else {
            Self(b, a)
        }
    }
}

/// A ray for queries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    /// Where it starts.
    pub origin: Vec3,
    /// Direction, normalized on construction.
    pub direction: Vec3,
    /// How far to look.
    pub max_distance: f32,
}

impl Ray {
    /// A ray. `direction` is normalized; a degenerate one points along +X so
    /// that a caller's mistake produces a miss rather than a `NaN`.
    #[must_use]
    pub fn new(origin: Vec3, direction: Vec3, max_distance: f32) -> Self {
        let d = direction.normalize();
        Self {
            origin,
            direction: if d.length_squared() < 0.5 { Vec3::X } else { d },
            max_distance: max_distance.max(0.0),
        }
    }

    /// The point `t` units along the ray.
    #[inline]
    #[must_use]
    pub fn at(self, t: f32) -> Vec3 {
        self.origin + self.direction * t
    }
}

/// What a ray hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    /// The body hit.
    pub body: BodyId,
    /// Distance along the ray.
    pub distance: f32,
    /// Where it hit.
    pub point: Vec3,
    /// Surface normal at the hit, pointing back toward the ray.
    pub normal: Vec3,
}

/// Clamps a point into an axis-aligned box.
#[inline]
fn clamp_to_box(point: Vec3, centre: Vec3, half: Vec3) -> Vec3 {
    Vec3::new(
        point.x.clamp(centre.x - half.x, centre.x + half.x),
        point.y.clamp(centre.y - half.y, centre.y + half.y),
        point.z.clamp(centre.z - half.z, centre.z + half.z),
    )
}

/// Tests two bodies, returning a contact if they overlap.
#[must_use]
pub fn test(a_id: BodyId, a: &Body, b_id: BodyId, b: &Body) -> Option<Contact> {
    match (a.shape, b.shape) {
        (Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) => {
            sphere_sphere(a_id, a.position, ra, b_id, b.position, rb)
        }
        (Shape::Sphere { radius }, Shape::Aabb { half_extents }) => {
            sphere_box(a_id, a.position, radius, b_id, b.position, half_extents, false)
        }
        (Shape::Aabb { half_extents }, Shape::Sphere { radius }) => {
            // Same test with the roles swapped, then the normal flipped so it
            // still points from `a` to `b`.
            sphere_box(b_id, b.position, radius, a_id, a.position, half_extents, true).map(|c| {
                Contact {
                    a: a_id,
                    b: b_id,
                    normal: -c.normal,
                    depth: c.depth,
                    point: c.point,
                    accumulated_impulse: 0.0,
                    accumulated_friction: Vec3::ZERO,
                }
            })
        }
        (Shape::Aabb { half_extents: ha }, Shape::Aabb { half_extents: hb }) => {
            box_box(a_id, a.position, ha, b_id, b.position, hb)
        }
    }
}

fn sphere_sphere(a: BodyId, pa: Vec3, ra: f32, b: BodyId, pb: Vec3, rb: f32) -> Option<Contact> {
    let delta = pb - pa;
    let dist_sq = delta.length_squared();
    let radii = ra + rb;
    if dist_sq >= radii * radii {
        return None;
    }
    let dist = dist_sq.sqrt();
    // Exactly coincident centres have no meaningful direction. Pick one rather
    // than returning NaN, which would propagate into every later frame.
    let normal = if dist < 1.0e-6 { Vec3::Y } else { delta / dist };
    // Midway through the overlap, on the line between the centres.
    let point = pa + normal * (ra - (radii - dist) * 0.5);
    Some(Contact {
        a,
        b,
        normal,
        depth: radii - dist,
        point,
        accumulated_impulse: 0.0,
        accumulated_friction: Vec3::ZERO,
    })
}

fn sphere_box(
    sphere: BodyId,
    sphere_pos: Vec3,
    radius: f32,
    boxy: BodyId,
    box_pos: Vec3,
    half: Vec3,
    _swapped: bool,
) -> Option<Contact> {
    let closest = clamp_to_box(sphere_pos, box_pos, half);
    let delta = closest - sphere_pos;
    let dist_sq = delta.length_squared();

    if dist_sq > radius * radius {
        return None;
    }

    if dist_sq > 1.0e-12 {
        let dist = dist_sq.sqrt();
        return Some(Contact {
            a: sphere,
            b: boxy,
            normal: delta / dist,
            depth: radius - dist,
            // The closest point on the box is where they touch.
            point: closest,
            accumulated_impulse: 0.0,
            accumulated_friction: Vec3::ZERO,
        });
    }

    // The sphere's centre is inside the box. The closest exit is along the
    // axis with the least remaining penetration.
    let local = sphere_pos - box_pos;
    let dx = half.x - local.x.abs();
    let dy = half.y - local.y.abs();
    let dz = half.z - local.z.abs();
    let (axis, overlap) = if dx <= dy && dx <= dz {
        (Vec3::new(local.x.signum(), 0.0, 0.0), dx)
    } else if dy <= dz {
        (Vec3::new(0.0, local.y.signum(), 0.0), dy)
    } else {
        (Vec3::new(0.0, 0.0, local.z.signum()), dz)
    };
    Some(Contact {
        a: sphere,
        b: boxy,
        normal: -axis,
        depth: overlap + radius,
        // Deep inside, the nearest face is the only sensible contact point.
        point: sphere_pos + axis * overlap,
        accumulated_impulse: 0.0,
        accumulated_friction: Vec3::ZERO,
    })
}

fn box_box(a: BodyId, pa: Vec3, ha: Vec3, b: BodyId, pb: Vec3, hb: Vec3) -> Option<Contact> {
    let delta = pb - pa;
    let overlap = Vec3::new(
        (ha.x + hb.x) - delta.x.abs(),
        (ha.y + hb.y) - delta.y.abs(),
        (ha.z + hb.z) - delta.z.abs(),
    );
    if overlap.x <= 0.0 || overlap.y <= 0.0 || overlap.z <= 0.0 {
        return None;
    }
    // Separate along the axis of least overlap — the shortest way out, which
    // is what keeps a resting stack from jittering sideways.
    let (normal, depth) = if overlap.x <= overlap.y && overlap.x <= overlap.z {
        (Vec3::new(delta.x.signum(), 0.0, 0.0), overlap.x)
    } else if overlap.y <= overlap.z {
        (Vec3::new(0.0, delta.y.signum(), 0.0), overlap.y)
    } else {
        (Vec3::new(0.0, 0.0, delta.z.signum()), overlap.z)
    };
    Some(Contact {
        a,
        b,
        normal,
        depth,
        // The centre of the overlapping region. A real box-box contact is a
        // *manifold* of up to four points, and one point cannot resist a
        // tipping moment — which is why a stack of crates here rocks where a
        // stack of spheres does not. Recorded as a limitation rather than
        // approximated further.
        point: (pa + pb) * 0.5,
        accumulated_impulse: 0.0,
        accumulated_friction: Vec3::ZERO,
    })
}

/// Casts a ray at one body.
#[must_use]
pub fn raycast(ray: Ray, id: BodyId, body: &Body) -> Option<RayHit> {
    match body.shape {
        Shape::Sphere { radius } => ray_sphere(ray, id, body.position, radius),
        Shape::Aabb { half_extents } => ray_box(ray, id, body.position, half_extents),
    }
}

fn ray_sphere(ray: Ray, id: BodyId, centre: Vec3, radius: f32) -> Option<RayHit> {
    let m = ray.origin - centre;
    let b = m.dot(ray.direction);
    let c = m.length_squared() - radius * radius;
    // Pointing away from a sphere it is already outside of.
    if c > 0.0 && b > 0.0 {
        return None;
    }
    let discriminant = b * b - c;
    if discriminant < 0.0 {
        return None;
    }
    let sqrt_d = discriminant.sqrt();
    // The near root, or the far one when the origin is inside.
    let mut t = -b - sqrt_d;
    if t < 0.0 {
        t = -b + sqrt_d;
    }
    if t < 0.0 || t > ray.max_distance {
        return None;
    }
    let point = ray.at(t);
    Some(RayHit { body: id, distance: t, point, normal: (point - centre).normalize() })
}

fn ray_box(ray: Ray, id: BodyId, centre: Vec3, half: Vec3) -> Option<RayHit> {
    let lo = centre - half;
    let hi = centre + half;
    let mut tmin = 0.0_f32;
    let mut tmax = ray.max_distance;
    let mut axis = 0_usize;
    let mut sign = 1.0_f32;

    let o = [ray.origin.x, ray.origin.y, ray.origin.z];
    let d = [ray.direction.x, ray.direction.y, ray.direction.z];
    let l = [lo.x, lo.y, lo.z];
    let h = [hi.x, hi.y, hi.z];

    for i in 0..3 {
        if d[i].abs() < 1.0e-8 {
            // Parallel to this slab: a miss unless the origin is already
            // between its planes.
            if o[i] < l[i] || o[i] > h[i] {
                return None;
            }
            continue;
        }
        let inv = 1.0 / d[i];
        let mut t1 = (l[i] - o[i]) * inv;
        let mut t2 = (h[i] - o[i]) * inv;
        let mut s = -1.0_f32;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
            s = 1.0;
        }
        if t1 > tmin {
            tmin = t1;
            axis = i;
            sign = s;
        }
        if t2 < tmax {
            tmax = t2;
        }
        if tmin > tmax {
            return None;
        }
    }

    let mut normal = Vec3::ZERO;
    match axis {
        0 => normal.x = sign,
        1 => normal.y = sign,
        _ => normal.z = sign,
    }
    Some(RayHit { body: id, distance: tmin, point: ray.at(tmin), normal })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(i: u32) -> BodyId {
        BodyId { index: i, generation: 0 }
    }

    fn sphere_at(p: Vec3, r: f32) -> Body {
        Body::dynamic(p, Shape::sphere(r), 1.0)
    }
    fn box_at(p: Vec3, h: Vec3) -> Body {
        Body::dynamic(p, Shape::aabb(h), 1.0)
    }

    #[test]
    fn separated_spheres_do_not_touch() {
        let a = sphere_at(Vec3::ZERO, 1.0);
        let b = sphere_at(Vec3::new(5.0, 0.0, 0.0), 1.0);
        assert!(test(id(0), &a, id(1), &b).is_none());
    }

    #[test]
    fn overlapping_spheres_report_depth_and_direction() {
        let a = sphere_at(Vec3::ZERO, 1.0);
        let b = sphere_at(Vec3::new(1.5, 0.0, 0.0), 1.0);
        let c = test(id(0), &a, id(1), &b).expect("they overlap");
        assert!((c.depth - 0.5).abs() < 1e-5, "depth {}", c.depth);
        assert!(c.normal.approx_eq(Vec3::X), "normal should point a -> b: {:?}", c.normal);
    }

    #[test]
    fn touching_exactly_is_not_a_contact() {
        // Half-open, so resting bodies do not generate a contact every frame.
        let a = sphere_at(Vec3::ZERO, 1.0);
        let b = sphere_at(Vec3::new(2.0, 0.0, 0.0), 1.0);
        assert!(test(id(0), &a, id(1), &b).is_none());
    }

    #[test]
    fn coincident_spheres_give_a_direction_rather_than_nan() {
        // Two bodies at exactly the same place have no meaningful normal.
        // Returning NaN would poison every later frame.
        let a = sphere_at(Vec3::ZERO, 1.0);
        let b = sphere_at(Vec3::ZERO, 1.0);
        let c = test(id(0), &a, id(1), &b).expect("fully overlapping");
        assert!(c.normal.length() > 0.9, "normal {:?}", c.normal);
        assert!(!c.normal.x.is_nan() && !c.normal.y.is_nan());
        assert!(c.depth > 0.0);
    }

    #[test]
    fn a_sphere_resting_on_a_box_contacts_its_top_face() {
        let sphere = sphere_at(Vec3::new(0.0, 1.4, 0.0), 0.5);
        let floor = box_at(Vec3::ZERO, Vec3::new(10.0, 1.0, 10.0));
        let c = test(id(0), &sphere, id(1), &floor).expect("they overlap");
        assert!(c.normal.y < -0.9, "normal should point down from sphere to box: {:?}", c.normal);
        assert!(c.depth > 0.0 && c.depth < 0.5, "depth {}", c.depth);
    }

    #[test]
    fn the_normal_flips_when_the_shapes_are_given_in_the_other_order() {
        let sphere = sphere_at(Vec3::new(0.0, 1.4, 0.0), 0.5);
        let floor = box_at(Vec3::ZERO, Vec3::new(10.0, 1.0, 10.0));
        let forward = test(id(0), &sphere, id(1), &floor).unwrap();
        let reversed = test(id(1), &floor, id(0), &sphere).unwrap();
        assert!(
            forward.normal.approx_eq(-reversed.normal),
            "{:?} vs {:?}",
            forward.normal,
            reversed.normal
        );
        assert!((forward.depth - reversed.depth).abs() < 1e-5);
    }

    #[test]
    fn a_sphere_inside_a_box_escapes_along_the_nearest_face() {
        // Deeply nested shapes have no "closest surface point", so the test
        // needs a separate path. Getting this wrong makes objects shoot out
        // sideways.
        let sphere = sphere_at(Vec3::new(0.0, 0.8, 0.0), 0.2);
        let boxy = box_at(Vec3::ZERO, Vec3::new(5.0, 1.0, 5.0));
        let c = test(id(0), &sphere, id(1), &boxy).expect("inside counts as overlapping");
        assert!(c.normal.y < -0.9, "should exit through the top: {:?}", c.normal);
        assert!(c.depth > 0.0);
    }

    #[test]
    fn boxes_separate_along_the_axis_of_least_overlap() {
        // A wide, shallow overlap must push vertically, not sideways —
        // otherwise a stack slides apart.
        let a = box_at(Vec3::ZERO, Vec3::new(5.0, 1.0, 5.0));
        let b = box_at(Vec3::new(0.0, 1.9, 0.0), Vec3::new(5.0, 1.0, 5.0));
        let c = test(id(0), &a, id(1), &b).expect("they overlap");
        assert!(c.normal.y > 0.9, "should separate vertically: {:?}", c.normal);
        assert!((c.depth - 0.1).abs() < 1e-4, "depth {}", c.depth);
    }

    #[test]
    fn separated_boxes_do_not_touch() {
        let a = box_at(Vec3::ZERO, Vec3::ONE);
        let b = box_at(Vec3::new(3.0, 0.0, 0.0), Vec3::ONE);
        assert!(test(id(0), &a, id(1), &b).is_none());
    }

    #[test]
    fn a_ray_hits_a_sphere_at_the_near_surface() {
        let s = sphere_at(Vec3::new(0.0, 0.0, -10.0), 1.0);
        let r = Ray::new(Vec3::ZERO, -Vec3::Z, 100.0);
        let hit = raycast(r, id(0), &s).expect("straight at it");
        assert!((hit.distance - 9.0).abs() < 1e-4, "distance {}", hit.distance);
        assert!(hit.normal.approx_eq(Vec3::Z), "normal should face the ray: {:?}", hit.normal);
    }

    #[test]
    fn a_ray_pointing_away_misses() {
        let s = sphere_at(Vec3::new(0.0, 0.0, -10.0), 1.0);
        assert!(raycast(Ray::new(Vec3::ZERO, Vec3::Z, 100.0), id(0), &s).is_none());
    }

    #[test]
    fn a_ray_stops_at_its_max_distance() {
        let s = sphere_at(Vec3::new(0.0, 0.0, -10.0), 1.0);
        assert!(raycast(Ray::new(Vec3::ZERO, -Vec3::Z, 5.0), id(0), &s).is_none());
        assert!(raycast(Ray::new(Vec3::ZERO, -Vec3::Z, 50.0), id(0), &s).is_some());
    }

    #[test]
    fn a_ray_from_inside_a_sphere_exits_through_the_far_side() {
        let s = sphere_at(Vec3::ZERO, 5.0);
        let hit = raycast(Ray::new(Vec3::ZERO, Vec3::X, 100.0), id(0), &s).expect("exits");
        assert!((hit.distance - 5.0).abs() < 1e-4, "distance {}", hit.distance);
    }

    #[test]
    fn a_ray_hits_a_box_face_with_the_right_normal() {
        let b = box_at(Vec3::new(0.0, 0.0, -10.0), Vec3::ONE);
        let hit = raycast(Ray::new(Vec3::ZERO, -Vec3::Z, 100.0), id(0), &b).expect("hit");
        assert!((hit.distance - 9.0).abs() < 1e-4, "distance {}", hit.distance);
        assert!(hit.normal.approx_eq(Vec3::Z), "normal {:?}", hit.normal);
    }

    #[test]
    fn a_ray_parallel_to_a_box_face_misses_unless_it_is_between_the_planes() {
        let b = box_at(Vec3::ZERO, Vec3::ONE);
        // Parallel to X, offset well above the box: a miss, not a divide by zero.
        let outside = Ray::new(Vec3::new(-10.0, 5.0, 0.0), Vec3::X, 100.0);
        assert!(raycast(outside, id(0), &b).is_none());
        // Parallel to X, straight through the middle: a hit.
        let through = Ray::new(Vec3::new(-10.0, 0.0, 0.0), Vec3::X, 100.0);
        assert!(raycast(through, id(0), &b).is_some());
    }

    #[test]
    fn a_degenerate_ray_direction_does_not_produce_nan() {
        let r = Ray::new(Vec3::ZERO, Vec3::ZERO, 10.0);
        assert!(r.direction.length() > 0.9, "direction {:?}", r.direction);
        let s = sphere_at(Vec3::new(0.0, 0.0, -5.0), 1.0);
        // Whatever it does, it must not be NaN.
        if let Some(h) = raycast(r, id(0), &s) {
            assert!(h.distance.is_finite());
        }
    }
}
