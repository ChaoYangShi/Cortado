#include <cortado/st/relative_transform.h>

#include <cmath>

namespace cortado::st {

geometry::HalfSpace SpacetimeHalfSpace::evaluateAt(Scalar t) const {
  // Slide the offset with time: normal_xy.dot(x) <= offset - normal_t * t.
  return geometry::HalfSpace(normal_xy, offset - normal_t * t);
}

bool SpacetimeHalfSpace::isValid(Scalar eps) const {
  return normal_xy.allFinite() && std::isfinite(normal_t) &&
         std::isfinite(offset) && normal_xy.norm() > eps;
}

RelativeTransform::RelativeTransform(const Vec2& origin_in,
                                     const Vec2& reference_velocity_in,
                                     Scalar t0_in)
    : origin(origin_in),
      reference_velocity(reference_velocity_in),
      t0(t0_in) {}

Vec2 RelativeTransform::toRelative(const Vec2& absolute_position,
                                   Scalar t) const {
  return absolute_position - origin - reference_velocity * (t - t0);
}

Vec2 RelativeTransform::toAbsolute(const Vec2& relative_position,
                                   Scalar t) const {
  return relative_position + origin + reference_velocity * (t - t0);
}

geometry::Polygon RelativeTransform::footprintToRelative(
    const geometry::Polygon& absolute,
    Scalar t) const {
  const Vec2 shift = origin + reference_velocity * (t - t0);
  std::vector<Vec2> vertices = absolute.vertices();
  for (Vec2& vertex : vertices) {
    vertex -= shift;
  }
  return geometry::Polygon(std::move(vertices));
}

SpacetimeHalfSpace RelativeTransform::inverseTransform(
    const geometry::HalfSpace& relative) const {
  SpacetimeHalfSpace result;
  const Scalar normal_dot_vref = relative.normal.dot(reference_velocity);
  result.normal_xy = relative.normal;
  result.normal_t = -normal_dot_vref;
  result.offset =
      relative.offset + relative.normal.dot(origin) - normal_dot_vref * t0;
  return result;
}

}  // namespace cortado::st
