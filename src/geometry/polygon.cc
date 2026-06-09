#include <cortado/geometry/polygon.h>

#include <algorithm>
#include <cmath>

namespace cortado::geometry {
namespace {

Scalar Cross(const Vec2& a, const Vec2& b) {
  return a.x() * b.y() - a.y() * b.x();
}

Scalar SignedAreaTwice(const std::vector<Vec2>& vertices) {
  if (vertices.size() < 3) {
    return 0.0;
  }

  Scalar area_twice = 0.0;
  for (std::size_t i = 0; i < vertices.size(); ++i) {
    const Vec2& current = vertices[i];
    const Vec2& next = vertices[(i + 1) % vertices.size()];
    area_twice += Cross(current, next);
  }
  return area_twice;
}

void RemoveAdjacentDuplicates(std::vector<Vec2>* vertices, Scalar eps) {
  if (vertices == nullptr || vertices->empty()) {
    return;
  }

  std::vector<Vec2> filtered;
  filtered.reserve(vertices->size());
  for (const Vec2& vertex : *vertices) {
    if (!vertex.allFinite()) {
      continue;
    }
    if (filtered.empty() || (vertex - filtered.back()).norm() > eps) {
      filtered.push_back(vertex);
    }
  }

  if (filtered.size() > 1 && (filtered.front() - filtered.back()).norm() <= eps) {
    filtered.pop_back();
  }

  *vertices = std::move(filtered);
}

std::optional<Vec2> SegmentBoundaryIntersection(const Vec2& start,
                                                const Vec2& end,
                                                const HalfSpace& half_space,
                                                Scalar eps) {
  const Vec2 delta = end - start;
  const Scalar denominator = half_space.normal.dot(delta);
  if (std::abs(denominator) <= eps) {
    return std::nullopt;
  }

  const Scalar t = (half_space.offset - half_space.normal.dot(start)) /
                   denominator;
  const Scalar clamped_t = std::clamp(t, Scalar{0.0}, Scalar{1.0});
  return start + clamped_t * delta;
}

Vec2 AverageVertices(const std::vector<Vec2>& vertices) {
  if (vertices.empty()) {
    return Vec2::Zero();
  }

  Vec2 sum = Vec2::Zero();
  for (const Vec2& vertex : vertices) {
    sum += vertex;
  }
  return sum / static_cast<Scalar>(vertices.size());
}

}  // namespace

Polygon::Polygon(std::vector<Vec2> vertices) {
  setVertices(std::move(vertices));
}

Polygon Polygon::FromHalfSpaces(const std::vector<HalfSpace>& half_spaces,
                                const Polygon& bounding_domain) {
  Polygon result = bounding_domain;
  for (const HalfSpace& half_space : half_spaces) {
    result = result.intersect(half_space);
    if (result.empty()) {
      break;
    }
  }
  return result;
}

Polygon Polygon::Box(const Vec2& min_corner, const Vec2& max_corner) {
  const Scalar min_x = std::min(min_corner.x(), max_corner.x());
  const Scalar max_x = std::max(min_corner.x(), max_corner.x());
  const Scalar min_y = std::min(min_corner.y(), max_corner.y());
  const Scalar max_y = std::max(min_corner.y(), max_corner.y());

  return Polygon({
      Vec2(min_x, min_y),
      Vec2(max_x, min_y),
      Vec2(max_x, max_y),
      Vec2(min_x, max_y),
  });
}

const std::vector<Vec2>& Polygon::vertices() const {
  return vertices_;
}

const std::vector<HalfSpace>& Polygon::halfSpaces() const {
  return half_spaces_;
}

bool Polygon::empty() const {
  return vertices_.empty();
}

std::size_t Polygon::size() const {
  return vertices_.size();
}

Scalar Polygon::area() const {
  return std::abs(SignedAreaTwice(vertices_)) * 0.5;
}

Vec2 Polygon::centroid() const {
  const Scalar area_twice = SignedAreaTwice(vertices_);
  if (std::abs(area_twice) <= kEpsilon) {
    return AverageVertices(vertices_);
  }

  Vec2 weighted_sum = Vec2::Zero();
  for (std::size_t i = 0; i < vertices_.size(); ++i) {
    const Vec2& current = vertices_[i];
    const Vec2& next = vertices_[(i + 1) % vertices_.size()];
    const Scalar cross = Cross(current, next);
    weighted_sum += (current + next) * cross;
  }

  return weighted_sum / (3.0 * area_twice);
}

bool Polygon::contains(const Vec2& point, Scalar eps) const {
  if (empty() || !point.allFinite()) {
    return false;
  }

  for (const HalfSpace& half_space : half_spaces_) {
    if (!half_space.contains(point, eps)) {
      return false;
    }
  }
  return true;
}

bool Polygon::overlaps(const Polygon& other, Scalar eps) const {
  const Polygon overlap = intersect(other, eps);
  return overlap.area() > eps;
}

bool Polygon::isConvex(Scalar eps) const {
  if (vertices_.size() < 3) {
    return false;
  }

  for (std::size_t i = 0; i < vertices_.size(); ++i) {
    const Vec2& prev = vertices_[(i + vertices_.size() - 1) % vertices_.size()];
    const Vec2& current = vertices_[i];
    const Vec2& next = vertices_[(i + 1) % vertices_.size()];
    const Vec2 incoming = current - prev;
    const Vec2 outgoing = next - current;

    if (incoming.norm() <= eps || outgoing.norm() <= eps) {
      return false;
    }
    if (Cross(incoming, outgoing) < -eps) {
      return false;
    }
  }
  return true;
}

bool Polygon::isValid(Scalar eps) const {
  if (vertices_.size() < 3 || area() <= eps || !isConvex(eps)) {
    return false;
  }

  for (const Vec2& vertex : vertices_) {
    if (!vertex.allFinite()) {
      return false;
    }
  }

  if (half_spaces_.size() != vertices_.size()) {
    return false;
  }
  for (const HalfSpace& half_space : half_spaces_) {
    if (!half_space.isValid(eps)) {
      return false;
    }
  }

  return true;
}

Polygon Polygon::intersect(const HalfSpace& half_space, Scalar eps) const {
  if (empty() || !half_space.isValid(eps)) {
    return Polygon();
  }

  std::vector<Vec2> output;
  output.reserve(vertices_.size() + 1);

  for (std::size_t i = 0; i < vertices_.size(); ++i) {
    const Vec2& current = vertices_[i];
    const Vec2& next = vertices_[(i + 1) % vertices_.size()];
    const bool current_inside = half_space.contains(current, eps);
    const bool next_inside = half_space.contains(next, eps);

    if (current_inside && next_inside) {
      output.push_back(next);
    } else if (current_inside && !next_inside) {
      if (const auto intersection =
              SegmentBoundaryIntersection(current, next, half_space, eps)) {
        output.push_back(*intersection);
      }
    } else if (!current_inside && next_inside) {
      if (const auto intersection =
              SegmentBoundaryIntersection(current, next, half_space, eps)) {
        output.push_back(*intersection);
      }
      output.push_back(next);
    }
  }

  return Polygon(std::move(output));
}

Polygon Polygon::intersect(const Polygon& other, Scalar eps) const {
  if (empty() || other.empty()) {
    return Polygon();
  }

  Polygon result = *this;
  for (const HalfSpace& half_space : other.halfSpaces()) {
    result = result.intersect(half_space, eps);
    if (result.empty()) {
      break;
    }
  }
  return result;
}

std::optional<Polygon> Polygon::overlapRegion(const Polygon& other,
                                              Scalar eps) const {
  Polygon overlap = intersect(other, eps);
  if (!overlap.isValid(eps) || overlap.area() <= eps) {
    return std::nullopt;
  }
  return overlap;
}

void Polygon::setVertices(std::vector<Vec2> vertices) {
  vertices_ = std::move(vertices);
  RemoveAdjacentDuplicates(&vertices_, kEpsilon);
  ensureCounterClockwise();
}

void Polygon::ensureCounterClockwise() {
  if (SignedAreaTwice(vertices_) < 0.0) {
    std::reverse(vertices_.begin(), vertices_.end());
  }
  rebuildHalfSpaces();
}

void Polygon::rebuildHalfSpaces() {
  half_spaces_.clear();
  if (vertices_.size() < 3) {
    return;
  }

  half_spaces_.reserve(vertices_.size());
  for (std::size_t i = 0; i < vertices_.size(); ++i) {
    const Vec2& current = vertices_[i];
    const Vec2& next = vertices_[(i + 1) % vertices_.size()];
    HalfSpace half_space = HalfSpace::FromLineSegment(current, next);
    if (half_space.isValid()) {
      half_spaces_.push_back(half_space);
    }
  }
}

}  // namespace cortado::geometry
