#pragma once

#include <cortado/core/types.h>
#include <cortado/geometry/polygon.h>

namespace cortado::st {

// A spacetime region in the prism (2.5D) model: a convex spatial cross-section
// expressed in the ego-relative frame, extruded over the time interval
// [t_min, t_max]. Because the relative frame nearly cancels the obstacle skew,
// the cross-section is treated as constant across the interval, so the prism
// stands upright along the time axis (the "直立柱体" of the architecture spec).
//
// Connectivity and overlap tests stay entirely in the relative 2D plane plus a
// scalar interval check, reusing the full 2D Polygon machinery without ever
// materializing a 3D polytope.
struct SpacetimeRegion {
  geometry::Polygon spatial;  // Convex cross-section in the relative frame.
  Scalar t_min = 0.0;
  Scalar t_max = 0.0;

  SpacetimeRegion() = default;
  SpacetimeRegion(geometry::Polygon spatial_in, Scalar t_min_in, Scalar t_max_in);

  Scalar duration() const;
  bool isValid(Scalar eps = kEpsilon) const;

  // Midpoint of the time interval; useful as a representative slice.
  Scalar midTime() const;

  // Spacetime representative point (relative-frame centroid, mid time).
  Vec3 representative() const;

  bool containsTime(Scalar t, Scalar eps = kEpsilon) const;
  bool timeOverlaps(const SpacetimeRegion& other, Scalar eps = kEpsilon) const;

  // True when the two prisms share both a spatial overlap (in the relative
  // frame) and a temporal overlap. This is the ST-GCS adjacency predicate.
  bool overlaps(const SpacetimeRegion& other,
                Scalar min_overlap_area = kEpsilon,
                Scalar eps = kEpsilon) const;
};

}  // namespace cortado::st
