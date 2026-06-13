#pragma once

#include <vector>

#include <cortado/core/types.h>
#include <cortado/geometry/half_space.h>
#include <cortado/geometry/polygon.h>

namespace cortado::st {

// A spacetime half-space in the absolute (ground) frame, expressed as
//   normal_xy.dot(x_abs) + normal_t * t <= offset.
// Evaluating it at a fixed time slice yields an ordinary 2D half-space whose
// offset slides linearly with time. This is the linear constraint the MPC/CBF
// backend consumes so the dynamics QP never degenerates into an NLP.
struct SpacetimeHalfSpace {
  Vec2 normal_xy = Vec2::Zero();
  Scalar normal_t = 0.0;
  Scalar offset = 0.0;

  // Reduce the spacetime constraint to the planar half-space valid at time `t`:
  //   normal_xy.dot(x) <= offset - normal_t * t.
  geometry::HalfSpace evaluateAt(Scalar t) const;
  bool isValid(Scalar eps = kEpsilon) const;
};

// Galilean transform between the absolute (ground) frame and an ego-relative
// spacetime frame. The relative position is
//   xi = x_abs - p0 - v_ref * (t - t0),
// with time left unchanged. A constant-velocity ego reference collapses the
// fast obstacle skew so each obstacle prism stands nearly vertical along the
// time axis in the relative frame, which keeps the inflated convex regions tight
// and distortion-free.
struct RelativeTransform {
  Vec2 origin = Vec2::Zero();          // p0: ego reference position at t0.
  Vec2 reference_velocity = Vec2::Zero();  // v_ref: ego reference velocity.
  Scalar t0 = 0.0;                     // Reference time anchoring the frame.

  RelativeTransform() = default;
  RelativeTransform(const Vec2& origin_in,
                    const Vec2& reference_velocity_in,
                    Scalar t0_in = 0.0);

  // Forward map: absolute spacetime point -> relative planar coordinate.
  Vec2 toRelative(const Vec2& absolute_position, Scalar t) const;
  // Inverse map: relative planar coordinate at time t -> absolute position.
  Vec2 toAbsolute(const Vec2& relative_position, Scalar t) const;

  // Transform an obstacle footprint expressed in the absolute frame at time `t`
  // into the relative frame (a rigid translation by -(p0 + v_ref*(t - t0))).
  geometry::Polygon footprintToRelative(const geometry::Polygon& absolute,
                                        Scalar t) const;

  // Inverse-transform a relative-frame half-space (a.dot(xi) <= b) back into an
  // absolute spacetime half-space. Substituting xi = x_abs - p0 - v_ref*(t-t0):
  //   a.dot(x_abs) - (a.dot(v_ref)) * t <= b + a.dot(p0) - (a.dot(v_ref)) * t0.
  SpacetimeHalfSpace inverseTransform(const geometry::HalfSpace& relative) const;
};

}  // namespace cortado::st
