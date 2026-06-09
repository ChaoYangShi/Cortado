#pragma once

#include <cstddef>
#include <optional>
#include <vector>

#include <cortado/core/types.h>
#include <cortado/geometry/half_space.h>

namespace cortado::geometry {

class Polygon {
 public:
  Polygon() = default;
  explicit Polygon(std::vector<Vec2> vertices);

  static Polygon FromHalfSpaces(const std::vector<HalfSpace>& half_spaces,
                                const Polygon& bounding_domain);
  static Polygon Box(const Vec2& min_corner, const Vec2& max_corner);

  const std::vector<Vec2>& vertices() const;
  const std::vector<HalfSpace>& halfSpaces() const;

  bool empty() const;
  std::size_t size() const;
  Scalar area() const;
  Vec2 centroid() const;

  bool contains(const Vec2& point, Scalar eps = kEpsilon) const;
  bool overlaps(const Polygon& other, Scalar eps = kEpsilon) const;
  bool isConvex(Scalar eps = kEpsilon) const;
  bool isValid(Scalar eps = kEpsilon) const;

  Polygon intersect(const HalfSpace& half_space, Scalar eps = kEpsilon) const;
  Polygon intersect(const Polygon& other, Scalar eps = kEpsilon) const;

  std::optional<Polygon> overlapRegion(const Polygon& other,
                                       Scalar eps = kEpsilon) const;

  void setVertices(std::vector<Vec2> vertices);
  void ensureCounterClockwise();
  void rebuildHalfSpaces();

 private:
  std::vector<Vec2> vertices_;
  std::vector<HalfSpace> half_spaces_;
};

}  // namespace cortado::geometry
