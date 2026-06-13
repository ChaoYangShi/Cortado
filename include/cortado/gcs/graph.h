#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <cortado/core/types.h>
#include <cortado/geometry/polygon.h>

namespace cortado::gcs {

using NodeId = Index;
using EdgeId = Index;

inline constexpr NodeId kInvalidNodeId = static_cast<NodeId>(-1);
inline constexpr EdgeId kInvalidEdgeId = static_cast<EdgeId>(-1);

struct Node {
  NodeId id = kInvalidNodeId;
  geometry::Polygon region;
  Vec2 representative = Vec2::Zero();
  std::string name;

  // Time extent of the spacetime prism this node represents. For purely spatial
  // (2D) graphs both bounds stay 0 and the time checks become no-ops, so legacy
  // usage is unaffected.
  Scalar t_min = 0.0;
  Scalar t_max = 0.0;

  Scalar midTime() const { return 0.5 * (t_min + t_max); }
};

struct Edge {
  EdgeId id = kInvalidEdgeId;
  NodeId source = kInvalidNodeId;
  NodeId target = kInvalidNodeId;
  Scalar cost = 1.0;
  std::optional<geometry::Polygon> transition_region;
  std::string name;
};

class Graph {
 public:
  Graph() = default;

  NodeId addNode(const geometry::Polygon& region,
                 const Vec2& representative = Vec2::Zero(),
                 std::string name = {});

  // Add a spacetime prism node carrying a time interval [t_min, t_max]. The
  // spatial `region` is the relative-frame cross-section.
  NodeId addSpacetimeNode(const geometry::Polygon& region,
                          Scalar t_min,
                          Scalar t_max,
                          const Vec2& representative = Vec2::Zero(),
                          std::string name = {});

  EdgeId addEdge(NodeId source,
                 NodeId target,
                 Scalar cost = 1.0,
                 std::string name = {});

  bool hasNode(NodeId id) const;
  bool hasEdge(EdgeId id) const;

  const Node& node(NodeId id) const;
  Node& node(NodeId id);
  const Edge& edge(EdgeId id) const;
  Edge& edge(EdgeId id);

  const std::vector<Node>& nodes() const;
  const std::vector<Edge>& edges() const;

  std::vector<EdgeId> outgoingEdges(NodeId id) const;
  std::vector<EdgeId> incomingEdges(NodeId id) const;
  std::vector<NodeId> neighbors(NodeId id) const;

  std::optional<NodeId> findContainingNode(const Vec2& point,
                                           Scalar eps = kEpsilon) const;
  void connectOverlappingRegions(Scalar min_overlap_area = kEpsilon,
                                 bool bidirectional = true);

  // Connect spacetime prism nodes: an edge is added only when two nodes overlap
  // spatially AND their time intervals overlap AND time advances along the edge
  // (source.midTime() <= target.midTime()). The result is a directed,
  // time-forward tube graph (a DAG), matching the single-direction connectivity
  // the behavior layer locks in.
  void connectSpacetimeRegions(Scalar min_overlap_area = kEpsilon);

  void clear();

 private:
  std::vector<Node> nodes_;
  std::vector<Edge> edges_;
};

}  // namespace cortado::gcs
