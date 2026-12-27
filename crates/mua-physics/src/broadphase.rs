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
/// wrong, and is cache-friendly. Its weakness is well known and worth stating:
/// **bodies much larger than the cell size occupy many cells**, so a grid sized
/// for debris behaves badly with a terrain-sized collider in it. Sizing the
/// cell from the largest body's radius, as [`BroadPhase::rebuild`] does, keeps
/// that from being pathological at the cost of coarser culling.
#[derive(Debug, Default)]
pub struct BroadPhase {
    cells: HashMap<(i32, i32, i32), Vec<BodyId>>,
    cell_size: f32,
    pairs_tested: usize,
}

impl BroadPhase {
    /// An empty broad phase.
    #[must_use]
    pub fn new() -> Self {
        Self { cells: HashMap::new(), cell_size: 1.0, pairs_tested: 0 }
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
    /// Cell size is twice the largest bounding radius, so no body spans more
    /// than a handful of cells.
    pub fn rebuild(&mut self, bodies: &[(BodyId, Body)]) {
        self.cells.clear();
        if bodies.is_empty() {
            return;
        }

        let largest = bodies.iter().map(|(_, b)| b.shape.bounding_radius()).fold(0.0_f32, f32::max);
        self.cell_size = (largest * 2.0).max(0.1);

        for (id, body) in bodies {
            let (lo, hi) = body.bounds();
            let (lo_c, hi_c) = (self.cell_of(lo), self.cell_of(hi));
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
    fn cell_size_follows_the_largest_body() {
        let mut bp = BroadPhase::new();
        bp.rebuild(&[(id(0), body(0.0, 0.5)), (id(1), body(100.0, 20.0))]);
        assert!(
            bp.cell_size() >= 40.0,
            "cell size {} is too small for a radius-20 body",
            bp.cell_size()
        );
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
