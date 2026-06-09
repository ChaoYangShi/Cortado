#include <cortado/geometry/half_space.h>

#include <cmath>

namespace cortado::geometry {

HalfSpace::HalfSpace(const Vec2& normal_in, Scalar offset_in)
    : normal(normal_in), offset(offset_in) {}

HalfSpace HalfSpace::FromPointNormal(const Vec2& point,
                                     const Vec2& outward_normal) {
  return HalfSpace(outward_normal, outward_normal.dot(point));
}

HalfSpace HalfSpace::FromLineSegment(const Vec2& start, const Vec2& end) {
  const Vec2 edge = end - start;
  const Vec2 outward_normal(edge.y(), -edge.x());
  return FromPointNormal(start, outward_normal);
}

Scalar HalfSpace::signedDistance(const Vec2& point) const {
  const Scalar norm = normal.norm();
  if (!std::isfinite(offset) || !normal.allFinite() || norm <= kEpsilon) {
    return kInfinity;
  }
  return (normal.dot(point) - offset) / norm;
}

bool HalfSpace::contains(const Vec2& point, Scalar eps) const {
  if (!point.allFinite() || !isValid(eps)) {
    return false;
  }
  return signedDistance(point) <= eps;
}

bool HalfSpace::isValid(Scalar eps) const {
  return normal.allFinite() && std::isfinite(offset) && normal.norm() > eps;
}

HalfSpace HalfSpace::normalized(Scalar eps) const {
  const Scalar norm = normal.norm();
  if (!normal.allFinite() || !std::isfinite(offset) || norm <= eps) {
    return *this;
  }
  return HalfSpace(normal / norm, offset / norm);
}

}  // namespace cortado::geometry
