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

  void clear();

 private:
  std::vector<Node> nodes_;
  std::vector<Edge> edges_;
};

}  // namespace cortado::gcs
