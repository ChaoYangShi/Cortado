#include <cortado/gcs/graph.h>

#include <cmath>
#include <stdexcept>
#include <utility>

namespace cortado::gcs {
namespace {

Scalar RepresentativeDistance(const Node& source, const Node& target) {
  return (target.representative - source.representative).norm();
}

}  // namespace

NodeId Graph::addNode(const geometry::Polygon& region,
                      const Vec2& representative,
                      std::string name) {
  const NodeId id = nodes_.size();
  Node node;
  node.id = id;
  node.region = region;
  node.representative = representative;
  node.name = std::move(name);

  if (representative.isZero(kEpsilon) && region.isValid()) {
    node.representative = region.centroid();
  }

  nodes_.push_back(std::move(node));
  return id;
}

EdgeId Graph::addEdge(NodeId source,
                      NodeId target,
                      Scalar cost,
                      std::string name) {
  if (!hasNode(source) || !hasNode(target) || source == target ||
      !std::isfinite(cost) || cost < 0.0) {
    return kInvalidEdgeId;
  }

  Edge edge;
  edge.id = edges_.size();
  edge.source = source;
  edge.target = target;
  edge.cost = cost;
  edge.name = std::move(name);
  edge.transition_region = nodes_[source].region.overlapRegion(nodes_[target].region);

  if (edge.cost <= kEpsilon) {
    edge.cost = RepresentativeDistance(nodes_[source], nodes_[target]);
  }

  edges_.push_back(std::move(edge));
  return edges_.back().id;
}

bool Graph::hasNode(NodeId id) const {
  return id < nodes_.size() && nodes_[id].id == id;
}

bool Graph::hasEdge(EdgeId id) const {
  return id < edges_.size() && edges_[id].id == id;
}

const Node& Graph::node(NodeId id) const {
  if (!hasNode(id)) {
    throw std::out_of_range("invalid GCS node id");
  }
  return nodes_[id];
}

Node& Graph::node(NodeId id) {
  if (!hasNode(id)) {
    throw std::out_of_range("invalid GCS node id");
  }
  return nodes_[id];
}

const Edge& Graph::edge(EdgeId id) const {
  if (!hasEdge(id)) {
    throw std::out_of_range("invalid GCS edge id");
  }
  return edges_[id];
}

Edge& Graph::edge(EdgeId id) {
  if (!hasEdge(id)) {
    throw std::out_of_range("invalid GCS edge id");
  }
  return edges_[id];
}

const std::vector<Node>& Graph::nodes() const {
  return nodes_;
}

const std::vector<Edge>& Graph::edges() const {
  return edges_;
}

std::vector<EdgeId> Graph::outgoingEdges(NodeId id) const {
  std::vector<EdgeId> outgoing;
  if (!hasNode(id)) {
    return outgoing;
  }

  for (const Edge& edge : edges_) {
    if (edge.source == id) {
      outgoing.push_back(edge.id);
    }
  }
  return outgoing;
}

std::vector<EdgeId> Graph::incomingEdges(NodeId id) const {
  std::vector<EdgeId> incoming;
  if (!hasNode(id)) {
    return incoming;
  }

  for (const Edge& edge : edges_) {
    if (edge.target == id) {
      incoming.push_back(edge.id);
    }
  }
  return incoming;
}

std::vector<NodeId> Graph::neighbors(NodeId id) const {
  std::vector<NodeId> result;
  for (const EdgeId edge_id : outgoingEdges(id)) {
    result.push_back(edges_[edge_id].target);
  }
  return result;
}

std::optional<NodeId> Graph::findContainingNode(const Vec2& point,
                                                Scalar eps) const {
  for (const Node& node : nodes_) {
    if (node.region.contains(point, eps)) {
      return node.id;
    }
  }
  return std::nullopt;
}

void Graph::connectOverlappingRegions(Scalar min_overlap_area,
                                      bool bidirectional) {
  for (NodeId i = 0; i < nodes_.size(); ++i) {
    for (NodeId j = i + 1; j < nodes_.size(); ++j) {
      std::optional<geometry::Polygon> overlap =
          nodes_[i].region.overlapRegion(nodes_[j].region, min_overlap_area);
      if (!overlap || overlap->area() <= min_overlap_area) {
        continue;
      }

      const Scalar cost = RepresentativeDistance(nodes_[i], nodes_[j]);
      const EdgeId forward = addEdge(i, j, cost);
      if (hasEdge(forward)) {
        edges_[forward].transition_region = overlap;
      }

      if (bidirectional) {
        const EdgeId backward = addEdge(j, i, cost);
        if (hasEdge(backward)) {
          edges_[backward].transition_region = overlap;
        }
      }
    }
  }
}

void Graph::clear() {
  nodes_.clear();
  edges_.clear();
}

}  // namespace cortado::gcs
