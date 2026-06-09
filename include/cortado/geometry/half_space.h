#pragma once

#include <cortado/core/types.h>

namespace cortado::geometry {

// Represents the feasible side of a line as normal.dot(x) <= offset.
struct HalfSpace {
  Vec2 normal = Vec2::Zero();
  Scalar offset = 0.0;

  HalfSpace() = default;
  HalfSpace(const Vec2& normal_in, Scalar offset_in);

  static HalfSpace FromPointNormal(const Vec2& point, const Vec2& outward_normal);
  static HalfSpace FromLineSegment(const Vec2& start, const Vec2& end);

  Scalar signedDistance(const Vec2& point) const;
  bool contains(const Vec2& point, Scalar eps = kEpsilon) const;
  bool isValid(Scalar eps = kEpsilon) const;
  HalfSpace normalized(Scalar eps = kEpsilon) const;
};

}  // namespace cortado::geometry
