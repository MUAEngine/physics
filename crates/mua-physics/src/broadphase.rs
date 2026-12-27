// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Maifee Ul Asad
//
// Author: Maifee Ul Asad

//! Broad phase: finding which pairs are worth testing exactly.

use std::collections::HashMap;

use mua_math::Vec3;

use crate::body::{Body, BodyId};

/// A uniform spatial hash grid.
///
/// # Why a grid
///
/// The alternative to a broad phase is testing every pair — `n(n-1)/2`, which
/// is a million tests at 1,500 bodies. A grid reduces that to roughly the
/// bodies in neighbouring cells.
///
/// A uniform grid rather than a BVH or sweep-and-prune because it is rebuilt
/// from scratch each frame in linear time, has no incremental state to get
/// wrong, and is cache-friendly.
///
/// # The floor problem
///
/// A uniform grid's known weakness is bodies much larger than the cell size,
/// which occupy many cells. The first version avoided that by sizing cells
/// from the *largest* body — and a 200-unit floor then produced 283-unit
/// cells, which put an entire scene in one cell and turned the grid into a
/// brute-force loop wearing a hash map. The culling it existed to do silently
/// stopped happening; the sixty-sphere pile was testing all 1,830 pairs.
///
/// So cells are sized from the **median** body instead, and a body whose bounds
/// span more than [`MAX_CELLS_PER_BODY`] cells is not inserted into the grid at
/// all. It goes in a separate list and is paired with everything, which is
/// exactly right for a floor: everything is a candidate against the floor
/// anyway, and the grid should be spending its effort on the bodies that are
/// genuinely spread out.
#[derive(Debug, Default)]
pub struct BroadPhase {
    cells: HashMap<(i32, i32, i32), Vec<BodyId>>,
    /// Bodies too large to put in the grid. Paired against everything.
    oversized: Vec<BodyId>,
    /// Bodies that did go in the grid, so the oversized ones have something to
    /// be paired against.
    indexed: Vec<BodyId>,
    cell_size: f32,
    pairs_tested: usize,
}

/// How many cells a body may span before it is treated as oversized.
///
/// Low enough that a floor or a terrain chunk is caught, high enough that an
/// ordinary large prop — a crate a few times the size of the debris around it —
/// still gets the grid's culling.
const MAX_CELLS_PER_BODY: i64 = 64;

impl BroadPhase {
    /// An empty broad phase.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cells: HashMap::new(),
            oversized: Vec::new(),
            indexed: Vec::new(),
            cell_size: 1.0,
            pairs_tested: 0,
        }
    }

    /// Bodies currently too large for the grid. Diagnostic.
    #[must_use]
    pub fn oversized_count(&self) -> usize {
        self.oversized.len()
    }

    /// Cell edge length currently in use.
    #[inline]
    #[must_use]
    pub const fn cell_size(&self) -> f32 {
        self.cell_size
    }

    /// Occupied cells. Diagnostic.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Candidate pairs produced by the last [`BroadPhase::pairs`] call.
    ///
    /// Compare against `n(n-1)/2` to see whether the grid is earning its keep.
    #[inline]
    #[must_use]
    pub const fn pairs_tested(&self) -> usize {
        self.pairs_tested
    }

    #[inline]
    fn cell_of(&self, p: Vec3) -> (i32, i32, i32) {
        let s = self.cell_size;
        ((p.x / s).floor() as i32, (p.y / s).floor() as i32, (p.z / s).floor() as i32)
    }

    /// Rebuilds the grid from the current body positions.
    ///
    /// Cell size is twice the **median** bounding radius, so the cells fit the
    /// bodies there are most of. A body that would span more than
    /// [`MAX_CELLS_PER_BODY`] cells at that size is set aside instead — see
    /// the type's documentation for why that is the floor's case.
    pub fn rebuild(&mut self, bodies: &[(BodyId, Body)]) {
        self.cells.clear();
        self.oversized.clear();
        self.indexed.clear();
        if bodies.is_empty() {
            return;
        }

        let mut radii: Vec<f32> = bodies.iter().map(|(_, b)| b.shape.bounding_radius()).collect();
        radii.sort_by(f32::total_cmp);
        let median = radii[radii.len() / 2];
        self.cell_size = (median * 2.0).max(0.1);

        for (id, body) in bodies {
            let (lo, hi) = body.bounds();
            let (lo_c, hi_c) = (self.cell_of(lo), self.cell_of(hi));
            // In i64: a body at an extreme coordinate can span more cells than
            // an i32 can count, and the multiplication below overflows long
            // before the span itself does.
            let span = (i64::from(hi_c.0) - i64::from(lo_c.0) + 1)
                .saturating_mul(i64::from(hi_c.1) - i64::from(lo_c.1) + 1)
                .saturating_mul(i64::from(hi_c.2) - i64::from(lo_c.2) + 1);
            if span > MAX_CELLS_PER_BODY {
                self.oversized.push(*id);
                continue;
            }
            self.indexed.push(*id);
            for x in lo_c.0..=hi_c.0 {
                for y in lo_c.1..=hi_c.1 {
                    for z in lo_c.2..=hi_c.2 {
                        self.cells.entry((x, y, z)).or_default().push(*id);
                    }
                }
            }
        }
    }

    /// Returns candidate pairs, each at most once.
    ///
    /// A body spanning several cells would otherwise be paired with a
    /// neighbour repeatedly, and the solver would apply the same correction
    /// several times in one step — which looks like a body being launched.
    pub fn pairs(&mut self) -> Vec<(BodyId, BodyId)> {
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for ids in self.cells.values() {
            for i in 0..ids.len() {
                for j in (i + 1)..ids.len() {
                    let (a, b) = (ids[i], ids[j]);
                    // Order the pair so (a,b) and (b,a) hash the same.
                    let key = if a <= b { (a, b) } else { (b, a) };
                    if seen.insert(key) {
                        out.push(key);
                    }
                }
            }
        }
        // An oversized body is a candidate against everything. For a floor
        // that is not a concession — everything in the scene really is a
        // candidate against the floor.
        for big in &self.oversized {
            for other in self.indexed.iter().chain(self.oversized.iter()) {
                if big == other {
                    continue;
                }
                let key = if big <= other { (*big, *other) } else { (*other, *big) };
                if seen.insert(key) {
                    out.push(key);
                }
            }
        }
        // Sorted before returning. `HashMap` iteration order is not
        // specified and varies between runs, so without this the solver sees
        // contacts in a different order each time and produces slightly
        // different results — which breaks NFR-06 and makes any bug in a
        // long simulation irreproducible. It cost a test failure to notice.
        out.sort_unstable();
        self.pairs_tested = out.len();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::Shape;

    fn body(x: f32, r: f32) -> Body {
        Body::dynamic(Vec3::new(x, 0.0, 0.0), Shape::sphere(r), 1.0)
    }
    fn id(i: u32) -> BodyId {
        BodyId { index: i, generation: 0 }
    }

    #[test]
    fn an_empty_world_produces_no_pairs() {
        let mut bp = BroadPhase::new();
        bp.rebuild(&[]);
        assert!(bp.pairs().is_empty());
        assert_eq!(bp.cell_count(), 0);
    }

    #[test]
    fn a_single_body_produces_no_pairs() {
        let mut bp = BroadPhase::new();
        bp.rebuild(&[(id(0), body(0.0, 1.0))]);
        assert!(bp.pairs().is_empty());
    }

    #[test]
    fn nearby_bodies_become_a_candidate_pair() {
        let mut bp = BroadPhase::new();
        bp.rebuild(&[(id(0), body(0.0, 1.0)), (id(1), body(0.5, 1.0))]);
        let pairs = bp.pairs();
        assert_eq!(pairs.len(), 1, "{pairs:?}");
    }

    #[test]
    fn distant_bodies_are_culled() {
        let mut bp = BroadPhase::new();
        bp.rebuild(&[(id(0), body(0.0, 0.5)), (id(1), body(1000.0, 0.5))]);
        assert!(bp.pairs().is_empty(), "a body 1000 units away should be culled");
    }

    #[test]
    fn a_pair_is_reported_once_even_when_both_span_cells() {
        // A body spanning several cells would otherwise pair with a neighbour
        // repeatedly, and the solver would apply the same correction several
        // times in one step — which looks like a body being launched.
        let mut bp = BroadPhase::new();
        let big = Body::dynamic(Vec3::ZERO, Shape::aabb(Vec3::new(10.0, 1.0, 10.0)), 1.0);
        let other =
            Body::dynamic(Vec3::new(1.0, 0.0, 1.0), Shape::aabb(Vec3::new(10.0, 1.0, 10.0)), 1.0);
        bp.rebuild(&[(id(0), big), (id(1), other)]);
        let pairs = bp.pairs();
        assert_eq!(pairs.len(), 1, "duplicate pairs: {pairs:?}");
    }

    #[test]
    fn pair_order_is_canonical() {
        let mut bp = BroadPhase::new();
        bp.rebuild(&[(id(7), body(0.0, 1.0)), (id(3), body(0.5, 1.0))]);
        let pairs = bp.pairs();
        assert_eq!(pairs.len(), 1);
        assert!(pairs[0].0 < pairs[0].1, "pairs should be ordered: {:?}", pairs[0]);
    }

    #[test]
    fn cell_size_follows_the_typical_body_not_the_largest() {
        // Sizing from the largest is what put a whole scene in one cell: a
        // 200-unit floor gave 283-unit cells and the grid stopped culling.
        let mut bodies: Vec<(BodyId, Body)> =
            (0..20).map(|i| (id(i), body(i as f32, 0.45))).collect();
        bodies.push((
            id(99),
            Body::fixed(Vec3::new(0.0, -1.0, 0.0), Shape::aabb(Vec3::new(100.0, 1.0, 100.0))),
        ));
        let mut bp = BroadPhase::new();
        bp.rebuild(&bodies);
        assert!(bp.cell_size() < 2.0, "the floor dragged the cell size up: {}", bp.cell_size());
        assert_eq!(bp.oversized_count(), 1, "the floor should be set aside");
    }

    #[test]
    fn an_oversized_body_is_still_a_candidate_against_everything() {
        // Setting it aside must not lose the pairs. Nothing resting on a floor
        // would collide with it otherwise, which is the worst possible bug to
        // introduce while optimizing a broad phase.
        let mut bodies: Vec<(BodyId, Body)> =
            (0..20).map(|i| (id(i), body(i as f32 * 10.0, 0.45))).collect();
        bodies.push((
            id(99),
            Body::fixed(Vec3::new(0.0, -1.0, 0.0), Shape::aabb(Vec3::new(100.0, 1.0, 100.0))),
        ));
        let mut bp = BroadPhase::new();
        bp.rebuild(&bodies);
        let pairs = bp.pairs();
        for i in 0..20 {
            let key = if id(i) <= id(99) { (id(i), id(99)) } else { (id(99), id(i)) };
            assert!(pairs.contains(&key), "body {i} lost its pair with the floor");
        }
    }

    #[test]
    fn a_floor_does_not_stop_the_grid_from_culling() {
        // The sixty-sphere pile: 61 bodies, 1,830 brute-force pairs, and with
        // the old cell sizing every one of them was tested.
        let mut bodies: Vec<(BodyId, Body)> = (0..60)
            .map(|i| {
                let f = i as f32;
                (
                    id(i),
                    Body::dynamic(
                        Vec3::new((f * 0.9).sin() * 4.0, 0.45 + f * 0.1, (f * 0.7).cos() * 4.0),
                        Shape::sphere(0.45),
                        1.0,
                    ),
                )
            })
            .collect();
        bodies.push((
            id(99),
            Body::fixed(Vec3::new(0.0, -1.0, 0.0), Shape::aabb(Vec3::new(100.0, 1.0, 100.0))),
        ));
        let mut bp = BroadPhase::new();
        bp.rebuild(&bodies);
        let pairs = bp.pairs();
        // 60 floor pairs are unavoidable and correct; the rest must be culled.
        assert!(pairs.len() < 400, "{} pairs of 1830 — still not culling", pairs.len());
        assert!(pairs.len() >= 60, "the floor pairs must all be there: {}", pairs.len());
    }

    #[test]
    fn the_grid_beats_testing_every_pair() {
        // The whole justification for a broad phase.
        let mut bp = BroadPhase::new();
        let bodies: Vec<(BodyId, Body)> = (0..400)
            .map(|i| {
                let f = i as f32;
                (
                    id(i),
                    Body::dynamic(
                        Vec3::new((f * 7.3) % 200.0, 0.0, (f * 3.1) % 200.0),
                        Shape::sphere(0.5),
                        1.0,
                    ),
                )
            })
            .collect();
        bp.rebuild(&bodies);
        let pairs = bp.pairs();
        let brute_force = 400 * 399 / 2;
        assert!(
            pairs.len() < brute_force / 10,
            "{} candidate pairs against {brute_force} brute force — the grid is not culling",
            pairs.len()
        );
    }

    #[test]
    fn pair_order_is_stable_across_runs() {
        // HashMap iteration order varies between runs. Without sorting, the
        // solver sees contacts in a different order each time and the
        // simulation stops being reproducible.
        let bodies: Vec<(BodyId, Body)> = (0..40)
            .map(|i| {
                let f = i as f32;
                (id(i), Body::dynamic(Vec3::new(f * 0.3, 0.0, 0.0), Shape::sphere(0.5), 1.0))
            })
            .collect();
        let first = {
            let mut bp = BroadPhase::new();
            bp.rebuild(&bodies);
            bp.pairs()
        };
        for _ in 0..10 {
            let mut bp = BroadPhase::new();
            bp.rebuild(&bodies);
            assert_eq!(bp.pairs(), first, "pair order is not stable");
        }
    }

    #[test]
    fn rebuilding_clears_the_previous_frame() {
        let mut bp = BroadPhase::new();
        bp.rebuild(&[(id(0), body(0.0, 1.0)), (id(1), body(0.5, 1.0))]);
        assert_eq!(bp.pairs().len(), 1);
        bp.rebuild(&[(id(0), body(0.0, 1.0)), (id(1), body(500.0, 1.0))]);
        assert!(bp.pairs().is_empty(), "stale cells leaked into the new frame");
    }
}
