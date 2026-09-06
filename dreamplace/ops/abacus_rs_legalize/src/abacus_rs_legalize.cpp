/**
 * @file   abacus_rs_legalize.cpp
 * @brief  Deterministic CPU-only cross-row Abacus legalization
 */
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "utility/src/torch.h"
#include "utility/src/utils.h"

DREAMPLACE_BEGIN_NAMESPACE

namespace {

constexpr double kTol = 1.0e-9;
constexpr double kTypeTol = 1.0e-6;
// This is only a site-snap guard.  Candidate costs deliberately have no
// tolerance: their ordering is a strict lexicographic total order below.
constexpr double kSnapTol = 1.0e-9;
constexpr int kMaxRows = 64;

struct Cell {
  int id = -1;
  double x1 = 0;
  double y1 = 0;
  double width = 0;
};

struct MultiRowCell {
  int id = -1;
  double x1 = 0;
  double y1 = 0;
  double width = 0;
  int row_span = 0;
};

struct Cluster {
  double x = 0;
  double e = 0;
  double mean = 0;
  double m2 = 0;
  double width = 0;
  // Maximum |x_i-segment.xl| over the cells represented by this cluster.
  // Together with width it gives a conservative bound for every adjusted
  // desired coordinate used by the Chan recurrence; see cluster_span().
  double max_abs_local = 0;
  std::size_t members = 0;
  int head = -1;
  int tail = -1;
};

struct Segment {
  double xl = 0;
  double xh = 0;
  double used_width = 0;
  std::vector<Cluster> clusters;
  // O(1) aggregate upper bounds used before a candidate trial exists.  The
  // maximum is deliberately monotone; cluster_cost_upper is widened outward
  // when a committed trial replaces its merged suffix.
  std::size_t cell_count = 0;
  double max_abs_local = 0;
  double cluster_cost_upper = 0;
};

struct Row {
  std::vector<std::pair<double, double>> subrows;
  std::vector<Segment> segments;
  // Row-wide monotone envelopes.  max_segment_length is initialized after
  // the static segment geometry is built; every other field is changed only
  // after a committed insertion and never decreases.  Thus each one remains
  // an O(1) upper bound for the corresponding aggregate of every segment.
  std::size_t max_cell_count = 0;
  double max_abs_local = 0;
  double max_used_width = 0;
  double max_segment_length = 0;
  double max_cluster_cost_upper = 0;
};

struct Trial {
  bool feasible = false;
  double cost = std::numeric_limits<double>::infinity();
  Cluster cluster;
  std::size_t remove_count = 0;
  int row = -1;
  int segment = -1;
  int row_order = -1;
  double horizontal_new_cost = 0;
  double horizontal_old_cost = 0;
  double horizontal_old_cost_lower = 0;
  double vertical_cost = 0;
};

struct AbacusRSStats {
  std::uint64_t moved_cells = 0;
  double max_disp_h = 0;
  double mean_disp_h = 0;
  double rows_tried_mean = 0;
  std::uint64_t rows_tried_max = 0;
  std::uint64_t handled_cells = 0;
  std::uint64_t rows_expanded_beyond_kmax = 0;
  std::uint64_t segment_prune_checks = 0;
  std::uint64_t old_prunes = 0;
  std::uint64_t new_prunes = 0;
  std::uint64_t side_closures = 0;
  std::uint64_t degraded_trials = 0;
  std::uint64_t infeasible_fast_skips = 0;
  std::uint64_t multi_row_cells = 0;
  double multi_row_max_disp_h = 0;
  double multi_row_mean_disp_h = 0;
  std::uint64_t non_integral_row_height_cells = 0;
};

struct MultiRowPlacement {
  bool feasible = false;
  double cost = std::numeric_limits<double>::infinity();
  double x = 0;
  int row = -1;
};

struct FrontierValue {
  double edge = 0;
  double distance = std::numeric_limits<double>::infinity();
  double distance_squared = std::numeric_limits<double>::infinity();
  double lower_bound = std::numeric_limits<double>::infinity();
};

struct RowPruneEnvelope {
  bool usable = false;
  double k = std::numeric_limits<double>::infinity();
  double a0 = std::numeric_limits<double>::infinity();
  double a2 = std::numeric_limits<double>::infinity();
  double b = std::numeric_limits<double>::infinity();
  double vc_lo = -std::numeric_limits<double>::infinity();
};

double clamp_value(double value, double lower, double upper) {
  return std::max(lower, std::min(value, upper));
}

double cluster_span(const Cluster& cluster) {
  if (cluster.members == 0 || !std::isfinite(cluster.max_abs_local) ||
      !std::isfinite(cluster.width) || cluster.max_abs_local < 0 ||
      cluster.width < 0) {
    throw std::runtime_error("cluster span is not finite");
  }
  const double local_plus_width = cluster.max_abs_local + cluster.width;
  if (!std::isfinite(local_plus_width)) {
    throw std::runtime_error("cluster span overflowed");
  }
  // For the exact sum W of positive widths, the accumulated binary64 width
  // is at least (1-eps)^(n-1) W.  n is bounded by INT_MAX at the op boundary,
  // so this is greater than W/2.  Thus 2*(max |local_x| + width_fl), rounded
  // upward by the factor two, bounds |local_x - prefix_width| for every cell.
  // It also bounds the exact mean (a convex combination of those coordinates).
  const double span = 2.0 * std::max(1.0, local_plus_width);
  if (!std::isfinite(span)) {
    throw std::runtime_error("cluster span overflowed");
  }
  return span;
}

double recurrence_roundoff_bound(double new_cost, double old_cost,
                                 std::size_t members, double span) {
  if (!std::isfinite(new_cost) || !std::isfinite(old_cost) ||
      !std::isfinite(span) || span <= 0 || members == 0) {
    throw std::runtime_error("roundoff bound inputs are not finite");
  }
  const double e = static_cast<double>(members);
  const double span_squared = span * span;
  const double scale = std::abs(new_cost) + std::abs(old_cost) +
                       e * span_squared;
  if (!std::isfinite(e) || !std::isfinite(span_squared) ||
      !std::isfinite(scale)) {
    throw std::runtime_error("roundoff bound is not representable");
  }

  // Inductive binary64 error invariant for this particular recurrence.
  //
  // Let z_i=(x_i-segment.xl)-sum_{j<i} width_j, and let S=span.  The positive
  // width argument in cluster_span() gives |z_i|, |mean| <= S.  For a cluster
  // of n binary64 input cells define coefficients a_n,b_n,c_n by
  //
  //   |width_fl-width| <= a_n*u*S,
  //   |mean_fl-mean|   <= b_n*u*S,
  //   |M2_fl-M2|       <= c_n*u*n*S^2.
  //
  // The singleton coefficients are zero.  For a Chan merge of p and q cells
  // (n=p+q), direct absolute-error propagation through shifted_mean,
  // mean_delta, the weight ratio and the squared correction gives the safe
  // recurrences
  //
  //   a_n = a_p+a_q+2,
  //   b_n = (p*b_p+q*b_q+q*a_p)/n + 16,
  //   c_n = (p*c_p+q*c_q)/n
  //         + 8*p*q*(b_p+b_q+a_p+16)/(n*n) + 64.
  //
  // Only the current cluster is shifted by the previous width, hence the
  // asymmetric q*a_p term.  Using p*q/n >= 1/2 and p*q/n^2 <= 1/4,
  // induction yields a_n<=2n, b_n<=32n and c_n<=4096n.
  // The same ledger, with the clamp's 1-Lipschitz property, three rounded
  // operations in cluster_cost(), the final subtraction, and compensated
  // old-cost summation, bounds an incremental trial by
  //
  //   4096*n*u*(|new|+|old|+n*S^2)
  //
  // when expressed in exact magnitudes.  Write P=4096*n*u.  If M denotes the
  // nonnegative exact scale and M_fl its computed counterpart, the same error
  // ledger gives
  //
  //   M_fl >= M-|M_fl-M| >= (1-P)*M.
  //
  // Since P<1/2 at the API limit n<=INT_MAX, M<=M_fl/(1-P)<=2*M_fl.
  // Therefore replacing exact magnitude by computed scale costs at most a
  // factor two.  The negative-increment guard and the best-trial part of the
  // segment-pruning tolerance share exactly this invariant: C(n)=8192*n.
  const double eps = std::numeric_limits<double>::epsilon();
  const double propagation = 4096.0 * e * eps;
  if (!std::isfinite(propagation) || propagation >= 0.5) {
    throw std::runtime_error("roundoff bound is not representable");
  }
  const double tolerance = 2.0 * propagation * scale;
  if (!std::isfinite(tolerance)) {
    throw std::runtime_error("roundoff bound is not representable");
  }
  return tolerance;
}

double clamp_nonnegative(double value, double new_cost, double old_cost,
                         std::size_t members, double span, const char* what) {
  if (!std::isfinite(value)) {
    throw std::runtime_error(std::string(what) + " is not finite");
  }
  if (value >= 0) return value;
  const double tolerance =
      recurrence_roundoff_bound(new_cost, old_cost, members, span);
  if (value < -tolerance) {
    throw std::runtime_error(std::string(what) + " is unexpectedly negative");
  }
  return 0.0;
}

double cluster_cost(const Cluster& cluster) {
  const double offset = cluster.x - cluster.mean;
  const double mean_displacement = cluster.e * offset * offset;
  const double result = cluster.m2 + mean_displacement;
  if (!std::isfinite(result)) {
    throw std::runtime_error("cluster cost is not finite");
  }
  if (result >= 0) return result;
  return clamp_nonnegative(result, result, 0.0, cluster.members,
                           cluster_span(cluster), "cluster cost");
}

struct CompensatedSum {
  double sum = 0;
  double correction = 0;

  void add(double value) {
    const double next = sum + value;
    if (std::abs(sum) >= std::abs(value)) {
      correction += (sum - next) + value;
    } else {
      correction += (value - next) + sum;
    }
    sum = next;
  }

  double value() const { return sum + correction; }
};

Cluster merge_clusters(const Cluster& previous, const Cluster& current,
                       const Segment& segment) {
  Cluster result;
  result.e = previous.e + current.e;
  const double shifted_mean = current.mean - previous.width;
  const double mean_delta = shifted_mean - previous.mean;
  result.mean = previous.mean + mean_delta * (current.e / result.e);
  result.m2 = previous.m2 + current.m2 +
              mean_delta * mean_delta * (previous.e * current.e / result.e);
  result.width = previous.width + current.width;
  result.max_abs_local =
      std::max(previous.max_abs_local, current.max_abs_local);
  result.members = previous.members + current.members;
  if (!std::isfinite(result.e) || !std::isfinite(result.mean) ||
      !std::isfinite(result.m2) || !std::isfinite(result.width) ||
      !std::isfinite(result.max_abs_local)) {
    throw std::runtime_error("cluster moment merge overflowed");
  }
  result.x = clamp_value(result.mean, 0.0,
                         segment.xh - segment.xl - result.width);
  result.head = previous.head;
  result.tail = current.tail;
  return result;
}

Trial trial_insert(const Segment& segment, const Cell& cell,
                   double vertical_cost) {
  Trial trial;
  if (segment.xh - segment.xl - segment.used_width + kTol < cell.width) return trial;

  Cluster current;
  const double local_x1 = cell.x1 - segment.xl;
  if (!std::isfinite(local_x1) || !std::isfinite(vertical_cost)) {
    throw std::runtime_error("trial displacement is not finite");
  }
  current.e = 1.0;
  current.mean = local_x1;
  current.m2 = 0.0;
  current.width = cell.width;
  current.max_abs_local = std::abs(local_x1);
  current.members = 1;
  current.x = clamp_value(
      local_x1, 0.0, segment.xh - segment.xl - cell.width);
  current.head = current.tail = cell.id;

  CompensatedSum old_cost_sum;
  std::size_t remove_count = 0;
  for (std::size_t offset = 0; offset < segment.clusters.size(); ++offset) {
    const Cluster& previous = segment.clusters[segment.clusters.size() - 1 - offset];
    if (previous.x + previous.width <= current.x + kTol) break;
    const double previous_cost = cluster_cost(previous);
    old_cost_sum.add(previous_cost);
    current = merge_clusters(previous, current, segment);
    ++remove_count;
  }

  trial.feasible = true;
  trial.cluster = current;
  trial.remove_count = remove_count;
  const double old_cost = old_cost_sum.value();
  // A loose first-order envelope for the nonnegative Neumaier sum supplies a
  // directed lower endpoint.  commit_trial subtracts only this endpoint from
  // the segment-wide upper sum, so the resulting aggregate stays an upper
  // bound without rescanning the merged suffix at commit time.
  const double old_sum_propagation =
      8.0 * static_cast<double>(remove_count + 1) *
      std::numeric_limits<double>::epsilon();
  const double old_cost_lower_raw =
      old_cost * std::max(
          0.0, 1.0 - old_sum_propagation -
                   4.0 * std::numeric_limits<double>::epsilon());
  const double old_cost_lower =
      std::isfinite(old_cost_lower_raw) && old_cost_lower_raw >= 0
          ? old_cost_lower_raw
          : 0.0;
  const double new_cost = cluster_cost(current);
  const double raw_delta = new_cost - old_cost;
  if (!std::isfinite(raw_delta)) {
    throw std::runtime_error("cluster displacement increment is not finite");
  }
  const double delta = raw_delta >= 0 ? raw_delta : clamp_nonnegative(
      raw_delta, new_cost, old_cost, current.members, cluster_span(current),
      "cluster displacement increment");
  trial.horizontal_new_cost = new_cost;
  trial.horizontal_old_cost = old_cost;
  trial.horizontal_old_cost_lower = old_cost_lower;
  trial.vertical_cost = vertical_cost;
  trial.cost = delta + vertical_cost;
  if (!std::isfinite(trial.cost)) {
    throw std::runtime_error("trial cost overflowed");
  }
  return trial;
}

bool segment_has_capacity(const Segment& segment, const Cell& cell) {
  // Keep this bit-for-bit identical to trial_insert()'s first feasibility
  // test.  The frontier fast path may therefore skip all proof and trial
  // arithmetic without changing which candidates full enumeration can use.
  return !(segment.xh - segment.xl - segment.used_width + kTol < cell.width);
}

FrontierValue make_frontier_value(const Segment& segment, const Cell& cell) {
  FrontierValue frontier;
  // Before insertion, the committed clusters minimize the old cells' squared
  // horizontal objective for this segment and fixed cell order.  Removing the
  // newly appended cell from any feasible trial leaves a feasible placement
  // for those old cells, so their objective cannot be below the committed
  // optimum.  Hence the cluster-cost increment is at least the new cell's own
  // squared displacement.  Its legal left coordinate lies inside [xl,xh]
  // (using xh rather than xh-width only weakens the bound), which proves
  // distance(cell.x1,[xl,xh])^2 + vertical_cost is a safe lower bound.
  double dx = 0;
  if (cell.x1 < segment.xl) {
    frontier.edge = segment.xl;
    dx = segment.xl - cell.x1;
  } else if (cell.x1 > segment.xh) {
    frontier.edge = segment.xh;
    dx = cell.x1 - segment.xh;
  } else {
    frontier.edge = cell.x1;
  }
  frontier.distance = dx;
  return frontier;
}

void complete_frontier_value(FrontierValue& frontier,
                             double vertical_cost) {
  frontier.distance_squared = frontier.distance * frontier.distance;
  frontier.lower_bound = frontier.distance_squared + vertical_cost;
  if (!std::isfinite(frontier.distance) ||
      !std::isfinite(frontier.distance_squared) ||
      !std::isfinite(frontier.lower_bound)) {
    // A pruning proof is optional.  Infinity is a sentinel that makes this
    // particular frontier execute its ordinary trial instead of aborting.
    frontier.lower_bound = std::numeric_limits<double>::infinity();
  }
}

double finite_sum_or_infinity(double a, double b) {
  const double result = a + b;
  return std::isfinite(result) ? result
                               : std::numeric_limits<double>::infinity();
}

double finite_nonnegative_sum(double a, double b) {
  if (!std::isfinite(a) || !std::isfinite(b) || a < 0 || b < 0) {
    return std::numeric_limits<double>::infinity();
  }
  const double result = a + b;
  return std::isfinite(result) ? result
                               : std::numeric_limits<double>::infinity();
}

double finite_nonnegative_product(double a, double b) {
  if (!std::isfinite(a) || !std::isfinite(b) || a < 0 || b < 0) {
    return std::numeric_limits<double>::infinity();
  }
  const double result = a * b;
  return std::isfinite(result) ? result
                               : std::numeric_limits<double>::infinity();
}

double widen_nonnegative_gamma(double value) {
  if (!std::isfinite(value) || value < 0) {
    return std::numeric_limits<double>::infinity();
  }
  // A 64-operation gamma allowance is deliberately much wider than any
  // straight-line row-envelope expression below.  Consolidating the margin
  // here avoids a nextafter call after every elementary operation.  Even
  // after the multiply/add roundings, more than 60 ulps of outward slack
  // remain for expressions containing fewer than ten operations.
  const double units = 64.0;
  const double widened =
      value * (1.0 + units * std::numeric_limits<double>::epsilon()) +
      units * std::numeric_limits<double>::denorm_min();
  return std::isfinite(widened)
      ? widened
      : std::numeric_limits<double>::infinity();
}

double narrow_nonnegative_gamma(double value) {
  if (!std::isfinite(value) || value <= 0) return 0.0;
  const double units = 64.0;
  // The final multiply/subtract may round upward by at most one ulp; at least
  // 63 ulps of the downward gamma remain, so the returned finite value is
  // still a directed lower endpoint without another hot-path nextafter.
  const double narrowed =
      value * (1.0 - units * std::numeric_limits<double>::epsilon()) -
      units * std::numeric_limits<double>::denorm_min();
  return std::isfinite(narrowed) && narrowed > 0
      ? narrowed
      : 0.0;
}

double trial_roundoff_bound(const Trial& trial) {
  if (!trial.feasible) return std::numeric_limits<double>::infinity();
  try {
    const double recurrence = recurrence_roundoff_bound(
        trial.horizontal_new_cost, trial.horizontal_old_cost,
        trial.cluster.members, cluster_span(trial.cluster));
    const double horizontal = trial.horizontal_new_cost -
                              trial.horizontal_old_cost;
    const double final_add = std::numeric_limits<double>::epsilon() *
        (std::abs(horizontal) + std::abs(trial.vertical_cost)) +
        std::numeric_limits<double>::denorm_min();
    return finite_sum_or_infinity(recurrence, final_add);
  } catch (const std::runtime_error&) {
    // Pruning is optional.  An unrepresentable proof obligation means scan,
    // never a legalization failure or an unsafe stop.
    return std::numeric_limits<double>::infinity();
  }
}

double lower_bound_roundoff_bound(const Cell& cell,
                                  const FrontierValue& frontier,
                                  double vertical_cost) {
  if (frontier.distance == 0) {
    // Comparisons of binary64 inputs are exact; the real interval distance is
    // exactly zero as well.
    const double add_error = std::numeric_limits<double>::epsilon() *
        std::abs(vertical_cost) + std::numeric_limits<double>::denorm_min();
    return std::isfinite(add_error) ? add_error
                                    : std::numeric_limits<double>::infinity();
  }
  const double eps = std::numeric_limits<double>::epsilon();
  const double eta = std::numeric_limits<double>::denorm_min();
  const double subtraction_error =
      eps * (std::abs(cell.x1) + std::abs(frontier.edge)) + eta;
  const double product_error =
      subtraction_error *
          (2.0 * std::abs(frontier.distance) + subtraction_error) +
      eps * std::abs(frontier.distance_squared) + eta;
  const double addition_error =
      eps * (std::abs(frontier.distance_squared) +
             std::abs(vertical_cost)) + eta;
  const double result = finite_sum_or_infinity(product_error, addition_error);
  if (!std::isfinite(frontier.distance) ||
      !std::isfinite(frontier.distance_squared) ||
      !std::isfinite(frontier.lower_bound) ||
      !std::isfinite(subtraction_error)) {
    return std::numeric_limits<double>::infinity();
  }
  return result;
}

double segment_candidate_span(const Segment& segment, const Cell& cell) {
  const double candidate_local = std::abs(cell.x1 - segment.xl);
  const double total_width = segment.used_width + cell.width;
  const double local_and_width =
      std::max(segment.max_abs_local, candidate_local) + total_width;
  const double span = 2.0 * std::max(1.0, local_and_width);
  return std::isfinite(candidate_local) && std::isfinite(total_width) &&
                 std::isfinite(local_and_width) && std::isfinite(span)
             ? span
             : std::numeric_limits<double>::infinity();
}

double segment_prune_tolerance(const Segment& segment, const Cell& cell,
                               double lower_error, double best_cost,
                               double best_roundoff_bound) {
  // Let Delta_s be the exact total displacement increment of the unexecuted
  // candidate and C_s its computed binary64 Trial::cost.  The exact interval
  // bound L_s is below Delta_s, while the computed bound l_s satisfies
  // L_s >= l_s-Bbound.  Therefore the required one-sided chain is
  //
  //   C_s >= Delta_s-Btrial(s)
  //       >= L_s-Btrial(s)
  //       >= l_s-Bbound-Btrial(s).
  //
  // Btrial(s) cannot inspect a trial that pruning would skip.  Instead use the
  // committed segment aggregates
  //
  //   n_s = cell_count+1,
  //   S_s = 2*max(1, max(max_abs_local,|cell.x-xl|)
  //                       + used_width_fl + cell.width),
  //   old_s >= sum of all current nonnegative cluster costs.
  //
  // They cover every suffix merged by the trial.  With K_s=8192*n_s*u and
  // A_s=2*old_s+n_s*S_s^2, new=old_subset+horizontal_delta gives
  //
  //   Btrial(s) <= K_s*(A_s+Delta_s),
  //   C_s >= (1-K_s)*Delta_s-K_s*A_s.
  //
  // For K_s<1/2, choose the outward-rounded closed form
  //
  //   tol = (Bbound+Btrial(best)+K_s*A_s+K_s*best_computed)/(1-K_s).
  //
  // Then l_s>best_computed+tol implies C_s>best_computed.  For completeness,
  // |best_computed-best_exact|<=Btrial(best), so
  // best_computed>=best_exact-Btrial(best) and
  // best_computed<=best_exact+Btrial(best); including that envelope is
  // conservative in both directions.  Any non-finite intermediate (including
  // K_s>=1/2) returns infinity and disables pruning for this frontier.
  if (segment.cell_count == std::numeric_limits<std::size_t>::max()) {
    return std::numeric_limits<double>::infinity();
  }
  const std::size_t members = segment.cell_count + 1;
  const double n = static_cast<double>(members);
  const double k = 8192.0 * n * std::numeric_limits<double>::epsilon();
  if (!std::isfinite(n) || !std::isfinite(k) || k >= 0.5 ||
      !std::isfinite(best_cost) || best_cost < 0 ||
      !std::isfinite(best_roundoff_bound) || best_roundoff_bound < 0 ||
      !std::isfinite(segment.cluster_cost_upper) ||
      segment.cluster_cost_upper < 0) {
    return std::numeric_limits<double>::infinity();
  }

  const double span = segment_candidate_span(segment, cell);
  const double span_squared = finite_nonnegative_product(span, span);
  const double n_span_squared = finite_nonnegative_product(n, span_squared);
  const double twice_old = finite_nonnegative_product(
      2.0, segment.cluster_cost_upper);
  const double a_s = finite_nonnegative_sum(twice_old, n_span_squared);
  const double candidate_scale = finite_nonnegative_sum(a_s, best_cost);
  const double candidate_error = finite_nonnegative_product(k, candidate_scale);
  double numerator = finite_nonnegative_sum(lower_error, best_roundoff_bound);
  numerator = finite_nonnegative_sum(numerator, candidate_error);
  // All terms above are nonnegative.  A single gamma-style margin covers the
  // eight rounded additions/products without paying for directed nextafter at
  // each hot-path operation; the final nextafter completes outward rounding.
  const double arithmetic_margin =
      32.0 * std::numeric_limits<double>::epsilon() * numerator +
      std::numeric_limits<double>::denorm_min();
  numerator = finite_nonnegative_sum(numerator, arithmetic_margin);
  const double denominator = std::nextafter(1.0 - k, 0.0);
  if (!std::isfinite(numerator) || !std::isfinite(denominator) ||
      denominator <= 0) {
    return std::numeric_limits<double>::infinity();
  }
  const double tolerance = numerator / denominator;
  return std::isfinite(tolerance)
      ? std::nextafter(tolerance, std::numeric_limits<double>::infinity())
      : std::numeric_limits<double>::infinity();
}

double old_prune_tolerance(double lower_error, double best_roundoff_bound) {
  double tolerance = finite_nonnegative_sum(lower_error, best_roundoff_bound);
  if (!std::isfinite(tolerance)) {
    return std::numeric_limits<double>::infinity();
  }
  // This is the cheap Bbound+Btrial(best) pretest.  Widen it independently,
  // because it is intentionally evaluated before the full candidate envelope.
  const double margin =
      16.0 * std::numeric_limits<double>::epsilon() * tolerance +
      std::numeric_limits<double>::denorm_min();
  tolerance = finite_nonnegative_sum(tolerance, margin);
  return std::isfinite(tolerance)
      ? std::nextafter(tolerance, std::numeric_limits<double>::infinity())
      : std::numeric_limits<double>::infinity();
}

RowPruneEnvelope make_row_prune_envelope(const Row& row, const Cell& cell,
                                         double vertical_cost) {
  RowPruneEnvelope envelope;
  if (row.max_cell_count == std::numeric_limits<std::size_t>::max() ||
      !std::isfinite(row.max_abs_local) || row.max_abs_local < 0 ||
      !std::isfinite(row.max_used_width) || row.max_used_width < 0 ||
      !std::isfinite(row.max_segment_length) ||
      row.max_segment_length < 0 ||
      !std::isfinite(row.max_cluster_cost_upper) ||
      row.max_cluster_cost_upper < 0 ||
      !std::isfinite(cell.width) || cell.width < 0 ||
      !std::isfinite(vertical_cost) || vertical_cost < 0) {
    return envelope;
  }

  const double n = static_cast<double>(row.max_cell_count + 1);
  const double c0_raw = row.max_abs_local + row.max_segment_length +
                        row.max_used_width + cell.width;
  const double c0_squared = c0_raw * c0_raw;
  // A0 is one nonnegative straight-line expression.  Its single 64-op gamma
  // widening covers the C0 additions, square and all outer products/sums.
  const double a0 = widen_nonnegative_gamma(
      2.0 * row.max_cluster_cost_upper +
      4.0 * n * (1.0 + 2.0 * c0_squared));
  // n<=2^31 and both constants are powers of two, so A2 and K are exactly
  // representable binary scalings of the integer n.
  const double a2 = 8.0 * n;
  const double k = 8192.0 * n * std::numeric_limits<double>::epsilon();
  if (!std::isfinite(n) || !std::isfinite(a0) || !std::isfinite(a2) ||
      !std::isfinite(k) || k >= 0.5) {
    return envelope;
  }
  const double denominator = 1.0 - k;
  const double b = widen_nonnegative_gamma(k * a2 / denominator);
  if (!std::isfinite(denominator) || denominator <= 0 ||
      !std::isfinite(b) || b >= 0.5) {
    return envelope;
  }

  const double eps = std::numeric_limits<double>::epsilon();
  const double eta = std::numeric_limits<double>::denorm_min();
  const double vertical_error = eps * std::abs(vertical_cost) + eta;
  const double vc_lo_raw = vertical_cost - vertical_error;
  const double vc_lo_margin =
      64.0 * eps * (std::abs(vertical_cost) + vertical_error) + 64.0 * eta;
  const double vc_lo_widened = vc_lo_raw - vc_lo_margin;
  const double vc_lo = std::isfinite(vc_lo_widened)
      ? vc_lo_widened
      : -std::numeric_limits<double>::infinity();
  if (!std::isfinite(vc_lo)) return envelope;

  envelope.usable = true;
  envelope.k = k;
  envelope.a0 = a0;
  envelope.a2 = a2;
  envelope.b = b;
  envelope.vc_lo = vc_lo;
  return envelope;
}

double row_close_a(const RowPruneEnvelope& envelope, double best_cost) {
  if (!envelope.usable || !std::isfinite(best_cost) || best_cost < 0) {
    return std::numeric_limits<double>::infinity();
  }
  const double eps = std::numeric_limits<double>::epsilon();
  const double eta = std::numeric_limits<double>::denorm_min();
  const double one_minus_u = 1.0 - eps;
  const double one_minus_k = 1.0 - envelope.k;
  const double scaled_best = (best_cost + eta) / one_minus_u;
  const double numerator = scaled_best + envelope.k * envelope.a0;
  const double quotient = numerator / one_minus_k;
  const double a_raw = quotient - envelope.vc_lo;
  const double subtraction_scale =
      std::abs(scaled_best) +
      std::abs(envelope.k * envelope.a0) +
      std::abs(quotient) + std::abs(envelope.vc_lo);
  const double subtraction_margin =
      256.0 * eps * subtraction_scale + 256.0 * eta;
  const double a_widened = a_raw + subtraction_margin;
  return std::isfinite(one_minus_u) && one_minus_u > 0 &&
                 std::isfinite(one_minus_k) && one_minus_k > 0 &&
                 std::isfinite(a_widened)
      ? a_widened
      : std::numeric_limits<double>::infinity();
}

bool row_envelope_strictly_closes(const RowPruneEnvelope& envelope,
                                  double a, double next_distance) {
  // For every segment j remaining on one monotone side, let d_j be xl_j-x on
  // the right or x-xh_j on the left.  With the commit-only row aggregates
  //
  //   N=1+max cell_count_j, M=max max_abs_local_j,
  //   W=max used_width_fl_j, L=max(xh_j-xl_j), O=max old_j,
  //   C0=M+L+W+w,
  //
  // every trial span obeys S_j<=2*max(1,C0+d_j) and hence
  //
  //   S_j^2 <= 4*(1+2*C0^2+2*d_j^2),
  //   A_j=2*old_j+n_j*S_j^2 <= A0+A2*d_j^2,
  //   A0=2*O+4*N*(1+2*C0^2), A2=8*N, K_j<=K=8192*N*u.
  //
  // The single-trial invariant gives
  // C_j >= (1-K)*Delta_j-K*A_j.  Trial::cost is the rounded sum of the
  // horizontal increment and vc, so the extra final addition is covered by
  // (1-u) and denorm_min in row_close_a().  Since
  // Delta_j>=d_j,exact^2+vc_exact and
  // vc_lo=vc_c-u*|vc_c|-denorm_min<=vc_exact, it is sufficient that
  //
  //   (1-b)*d_j,exact^2 > a,
  //   b=K*A2/(1-K),
  //   a=(((best_c+dmin)/(1-u))+K*A0)/(1-K)-vc_lo.
  //
  // A once-rounded subtraction satisfies
  // d_j,exact >= d_tilde=(d_next,c-dmin)/(1+u).  The distances strictly
  // increase on either suffix.  We round b/a upward and apply one 64-op
  // downward gamma to the complete left side (including d_tilde), so this one
  // strict comparison proves every remaining candidate has C_j>best_c.  Any
  // non-finite quantity, K>=1/2,
  // or the required b>=1/2 leaves the side open for the per-segment rule.
  if (!envelope.usable || !std::isfinite(a) ||
      !std::isfinite(next_distance) || next_distance < 0) {
    return false;
  }
  const double eps = std::numeric_limits<double>::epsilon();
  const double eta = std::numeric_limits<double>::denorm_min();
  const double d_tilde = (next_distance - eta) / (1.0 + eps);
  const double one_minus_b = 1.0 - envelope.b;
  const double lhs = narrow_nonnegative_gamma(
      one_minus_b * d_tilde * d_tilde);
  return std::isfinite(d_tilde) &&
         std::isfinite(one_minus_b) && one_minus_b > 0 &&
         std::isfinite(lhs) && lhs > a;
}

bool lower_bound_strictly_prunes(double lower_bound, double best_cost,
                                 double tolerance) {
  if (!std::isfinite(lower_bound) || !std::isfinite(best_cost) ||
      !std::isfinite(tolerance) || tolerance < 0) {
    return false;
  }
  const double threshold = best_cost + tolerance;
  if (!std::isfinite(threshold)) return false;
  // Make evaluation of best.cost+tol outward-rounded.  Thus the implemented
  // comparison is at least as conservative as lower_bound > best.cost + tol.
  const double upward_threshold = std::nextafter(
      threshold, std::numeric_limits<double>::infinity());
  return lower_bound > upward_threshold;
}

void commit_trial(Segment& segment, const Trial& trial, const Cell& cell,
                  std::vector<int>& next_member) {
  Cluster committed = trial.cluster;
  const std::size_t start = segment.clusters.size() - trial.remove_count;
  double updated_cost_upper = std::numeric_limits<double>::infinity();
  if (std::isfinite(segment.cluster_cost_upper) &&
      std::isfinite(trial.horizontal_old_cost_lower) &&
      std::isfinite(trial.horizontal_new_cost) &&
      segment.cluster_cost_upper >= 0 &&
      trial.horizontal_old_cost_lower >= 0 &&
      trial.horizontal_new_cost >= 0) {
    const double remaining_upper =
        segment.cluster_cost_upper - trial.horizontal_old_cost_lower;
    if (std::isfinite(remaining_upper) && remaining_upper >= 0) {
      const double added = remaining_upper + trial.horizontal_new_cost;
      const double widened =
          added * (1.0 + 8.0 * std::numeric_limits<double>::epsilon()) +
          std::numeric_limits<double>::denorm_min();
      if (std::isfinite(added) && std::isfinite(widened)) {
        updated_cost_upper = widened;
      }
    }
  }
  if (trial.remove_count == 0) {
    committed.head = committed.tail = cell.id;
  } else {
    committed.head = segment.clusters[start].head;
    for (std::size_t i = start; i + 1 < segment.clusters.size(); ++i) {
      next_member.at(static_cast<std::size_t>(segment.clusters[i].tail)) =
          segment.clusters[i + 1].head;
    }
    next_member.at(static_cast<std::size_t>(segment.clusters.back().tail)) = cell.id;
    committed.tail = cell.id;
    segment.clusters.resize(start);
  }
  segment.clusters.push_back(committed);
  segment.cluster_cost_upper = updated_cost_upper;
  segment.max_abs_local = std::max(
      segment.max_abs_local, std::abs(cell.x1 - segment.xl));
  ++segment.cell_count;
  segment.used_width += cell.width;
}

void update_row_envelope_after_commit(Row& row, const Segment& segment) {
  row.max_cell_count = std::max(row.max_cell_count, segment.cell_count);
  row.max_abs_local = std::max(row.max_abs_local, segment.max_abs_local);
  row.max_used_width = std::max(row.max_used_width, segment.used_width);
  row.max_cluster_cost_upper =
      std::max(row.max_cluster_cost_upper, segment.cluster_cost_upper);
}

bool segment_trial_better(const Trial& candidate, const Trial& best) {
  return candidate.feasible &&
         (!best.feasible || candidate.cost < best.cost ||
          (candidate.cost == best.cost && candidate.segment < best.segment));
}

bool row_trial_better(const Trial& candidate, const Trial& best) {
  return candidate.feasible &&
         (!best.feasible || candidate.cost < best.cost ||
          (candidate.cost == best.cost &&
           candidate.row_order < best.row_order));
}


std::vector<Row> build_rows(double xl, double yl, double xh, double yh,
                            double site_width, double row_height,
                            const std::vector<double>& row_boxes,
                            const std::vector<double>& obs_x,
                            const std::vector<double>& obs_y,
                            const std::vector<double>& obs_w,
                            const std::vector<double>& obs_h) {
  const double die_width = xh - xl;
  const double die_height = yh - yl;
  if (!std::isfinite(die_width) || !std::isfinite(die_height)) {
    throw std::runtime_error("placement span overflowed");
  }
  const double row_count_float = die_height / row_height;
  if (!std::isfinite(row_count_float) || row_count_float < 1 ||
      row_count_float > std::numeric_limits<int>::max()) {
    throw std::runtime_error("computed row count is outside the supported range");
  }
  const double rounded_row_count = std::round(row_count_float);
  if (std::abs(row_count_float - rounded_row_count) > 1.0e-7) {
    throw std::runtime_error("die height is not an integer number of rows");
  }
  // rounded_row_count is finite and proved inside [1, INT_MAX] above.
  const int row_count = static_cast<int>(rounded_row_count);
  if (row_boxes.empty() || row_boxes.size() % 4 != 0) {
    throw std::runtime_error("row_boxes must contain [xl,yl,xh,yh] boxes");
  }
  std::vector<Row> rows(row_count);
  for (std::size_t offset = 0; offset < row_boxes.size(); offset += 4) {
    const double rxl = row_boxes[offset];
    const double ryl = row_boxes[offset + 1];
    const double rxh = row_boxes[offset + 2];
    const double ryh = row_boxes[offset + 3];
    if (!std::isfinite(rxl) || !std::isfinite(ryl) ||
        !std::isfinite(rxh) || !std::isfinite(ryh) ||
        !(rxh > rxl) || !(ryh > ryl)) {
      throw std::runtime_error("invalid real subrow box");
    }
    const bool outside_x =
        (rxl < xl && xl - rxl > kTol) ||
        (rxh > xh && rxh - xh > kTol);
    const bool outside_y =
        (ryl < yl && yl - ryl > kTol) ||
        (ryh > yh && ryh - yh > kTol);
    if (outside_x || outside_y) {
      throw std::runtime_error("real subrow lies outside the placement die");
    }
    // Intersect and clamp in floating point before deriving any row/site index.
    const double clipped_rxl = clamp_value(rxl, xl, xh);
    const double clipped_ryl = clamp_value(ryl, yl, yh);
    const double clipped_rxh = clamp_value(rxh, xl, xh);
    const double clipped_ryh = clamp_value(ryh, yl, yh);
    if (!(clipped_rxh > clipped_rxl) || !(clipped_ryh > clipped_ryl)) {
      throw std::runtime_error("real subrow has no area after die intersection");
    }
    const double raw_row_float = (clipped_ryl - yl) / row_height;
    const double box_height = clipped_ryh - clipped_ryl;
    if (!std::isfinite(raw_row_float) || !std::isfinite(box_height) ||
        raw_row_float < -1.0e-7 ||
        raw_row_float > static_cast<double>(row_count - 1) + 1.0e-7) {
      throw std::runtime_error("real subrow row index is outside the supported range");
    }
    const double row_float = clamp_value(
        raw_row_float, 0.0, static_cast<double>(row_count - 1));
    const double rounded_row = std::round(row_float);
    if (std::abs(row_float - rounded_row) > 1.0e-7 ||
        std::abs(box_height - row_height) > 1.0e-7) {
      throw std::runtime_error("real subrow is not aligned to one placement row");
    }
    // rounded_row is finite and proved inside [0, row_count-1].
    const int row_id = static_cast<int>(rounded_row);
    const double left_ratio = (clipped_rxl - xl) / site_width;
    const double right_ratio = (clipped_rxh - xl) / site_width;
    if (!std::isfinite(left_ratio) || !std::isfinite(right_ratio)) {
      throw std::runtime_error("real subrow site ratio is not finite");
    }
    if (std::abs(left_ratio - std::round(left_ratio)) > 1.0e-7 ||
        std::abs(right_ratio - std::round(right_ratio)) > 1.0e-7) {
      throw std::runtime_error("real subrow edge is not site aligned");
    }
    rows[static_cast<std::size_t>(row_id)].subrows.push_back(
        {clipped_rxl, clipped_rxh});
  }
  for (Row& row : rows) {
    std::sort(row.subrows.begin(), row.subrows.end());
    std::vector<std::pair<double, double>> merged;
    for (const auto& interval : row.subrows) {
      if (!merged.empty() && interval.first <= merged.back().second + kTol) {
        merged.back().second = std::max(merged.back().second, interval.second);
      } else {
        merged.push_back(interval);
      }
    }
    row.subrows.swap(merged);
  }
  std::vector<std::vector<std::pair<double, double>>> blocked(row_count);

  for (std::size_t i = 0; i < obs_x.size(); ++i) {
    if (!(obs_w[i] > 0 && obs_h[i] > 0)) continue;
    const double oy0 = obs_y[i];
    const double oy1 = obs_y[i] + obs_h[i];
    const double ox0 = obs_x[i];
    const double ox1 = obs_x[i] + obs_w[i];
    if (!std::isfinite(oy1) || !std::isfinite(ox1)) {
      throw std::runtime_error("obstacle endpoint overflowed");
    }
    if (oy1 <= yl || oy0 >= yh) continue;
    const double clipped_oy0 = clamp_value(oy0, yl, yh);
    const double clipped_oy1 = clamp_value(oy1, yl, yh);
    const double first_ratio = (clipped_oy0 - yl) / row_height;
    const double last_ratio = (clipped_oy1 - yl) / row_height;
    if (!std::isfinite(first_ratio) || !std::isfinite(last_ratio)) {
      throw std::runtime_error("obstacle row ratio is not finite");
    }
    const double first_float = clamp_value(
        std::floor(first_ratio), 0.0, static_cast<double>(row_count - 1));
    const double last_float = clamp_value(
        std::ceil(last_ratio) - 1.0, 0.0,
        static_cast<double>(row_count - 1));
    if (!std::isfinite(first_float) || !std::isfinite(last_float) ||
        first_float < 0 || last_float < 0 ||
        first_float > std::numeric_limits<int>::max() ||
        last_float > std::numeric_limits<int>::max()) {
      throw std::runtime_error("obstacle row index is outside int range");
    }
    // Both endpoints were intersected with the die and proved int-safe.
    const int first = static_cast<int>(first_float);
    const int last = static_cast<int>(last_float);

    if (ox1 <= xl || ox0 >= xh) continue;
    const double clipped_ox0 = clamp_value(ox0, xl, xh);
    const double clipped_ox1 = clamp_value(ox1, xl, xh);
    const double left_ratio = (clipped_ox0 - xl) / site_width;
    const double right_ratio = (clipped_ox1 - xl) / site_width;
    if (!std::isfinite(left_ratio) || !std::isfinite(right_ratio)) {
      throw std::runtime_error("obstacle site ratio is not finite");
    }
    double left = xl + std::floor(left_ratio) * site_width;
    double right = xl + std::ceil(right_ratio) * site_width;
    if (!std::isfinite(left) || !std::isfinite(right)) {
      throw std::runtime_error("snapped obstacle endpoint is not finite");
    }
    left = std::max(xl, left);
    right = std::min(xh, right);
    if (right <= left) continue;
    for (int row = first; row <= last; ++row) {
      const double ry0 = yl + row * row_height;
      const double ry1 = ry0 + row_height;
      if (oy1 > ry0 + kTol && oy0 < ry1 - kTol) {
        blocked[row].push_back({left, right});
      }
    }
  }

  for (int row = 0; row < row_count; ++row) {
    auto& intervals = blocked[row];
    std::sort(intervals.begin(), intervals.end());
    for (const auto& subrow : rows[row].subrows) {
      double cursor = subrow.first;
      for (const auto& interval : intervals) {
        if (interval.second <= cursor + kTol ||
            interval.first >= subrow.second - kTol) {
          continue;
        }
        const double block_left = std::max(subrow.first, interval.first);
        const double block_right = std::min(subrow.second, interval.second);
        if (block_left > cursor + kTol &&
            block_left - cursor + kTol >= site_width) {
          rows[row].segments.push_back({cursor, block_left, 0, {}});
        }
        cursor = std::max(cursor, block_right);
        if (cursor >= subrow.second - kTol) break;
      }
      if (cursor < subrow.second - kTol &&
          subrow.second - cursor + kTol >= site_width) {
        rows[row].segments.push_back({cursor, subrow.second, 0, {}});
      }
    }
    std::stable_sort(rows[row].segments.begin(), rows[row].segments.end(),
                     [](const Segment& a, const Segment& b) {
                       if (a.xl != b.xl) return a.xl < b.xl;
                       return a.xh < b.xh;
                     });
    for (const Segment& segment : rows[row].segments) {
      const double length = segment.xh - segment.xl;
      rows[row].max_segment_length = std::max(
          rows[row].max_segment_length,
          std::nextafter(length, std::numeric_limits<double>::infinity()));
    }
  }
  return rows;
}

void verify_site_integral(double value, double unit, const std::string& what) {
  const double ratio = value / unit;
  if (!std::isfinite(ratio) ||
      std::abs(ratio - std::round(ratio)) > 1.0e-7) {
    throw std::runtime_error(what + " is not an integer multiple of site width");
  }
}

std::vector<std::pair<double, double>> intersect_multi_row_free_intervals(
    const std::vector<Row>& rows, int start_row, int row_span,
    double cell_width) {
  std::vector<std::pair<double, double>> common;
  const Row& first_row = rows.at(static_cast<std::size_t>(start_row));
  common.reserve(first_row.segments.size());
  for (const Segment& segment : first_row.segments) {
    if (segment.xh - segment.xl + kTol >= cell_width) {
      common.push_back({segment.xl, segment.xh});
    }
  }

  for (int offset = 1; offset < row_span && !common.empty(); ++offset) {
    const Row& row = rows.at(static_cast<std::size_t>(start_row + offset));
    std::vector<std::pair<double, double>> next;
    next.reserve(std::min(common.size(), row.segments.size()));
    std::size_t common_id = 0;
    std::size_t segment_id = 0;
    while (common_id < common.size() && segment_id < row.segments.size()) {
      const auto& interval = common[common_id];
      const Segment& segment = row.segments[segment_id];
      const double left = std::max(interval.first, segment.xl);
      const double right = std::min(interval.second, segment.xh);
      if (right - left + kTol >= cell_width) {
        next.push_back({left, right});
      }
      if (interval.second < segment.xh) {
        ++common_id;
      } else {
        ++segment_id;
      }
    }
    common.swap(next);
  }
  return common;
}

bool nearest_site_in_intervals(
    const std::vector<std::pair<double, double>>& intervals,
    const MultiRowCell& cell, double xl, double site_width,
    double* best_x, double* best_horizontal_cost) {
  bool feasible = false;
  double horizontal_cost = std::numeric_limits<double>::infinity();
  double selected_x = 0;
  for (const auto& interval : intervals) {
    double rightmost_left = interval.second - cell.width;
    if (!std::isfinite(rightmost_left) ||
        rightmost_left < interval.first - kTol) {
      continue;
    }
    rightmost_left = std::max(interval.first, rightmost_left);
    const double target =
        clamp_value(cell.x1, interval.first, rightmost_left);
    const double site_ratio = (target - xl) / site_width;
    if (!std::isfinite(site_ratio)) {
      throw std::runtime_error("multi-row site ratio is not finite");
    }
    double snapped = xl + std::round(site_ratio) * site_width;
    if (!std::isfinite(snapped)) {
      throw std::runtime_error("multi-row snapped coordinate is not finite");
    }
    snapped = clamp_value(snapped, interval.first, rightmost_left);
    verify_site_integral(snapped - xl, site_width,
                         "multi-row cell coordinate");
    const double dx = snapped - cell.x1;
    const double cost = dx * dx;
    if (!std::isfinite(cost)) {
      throw std::runtime_error("multi-row horizontal displacement overflowed");
    }
    if (!feasible || cost < horizontal_cost) {
      feasible = true;
      horizontal_cost = cost;
      selected_x = snapped;
    }
  }
  if (feasible) {
    *best_x = selected_x;
    *best_horizontal_cost = horizontal_cost;
  }
  return feasible;
}

void subtract_multi_row_interval(Row& row, double left, double right,
                                 double xl, double site_width) {
  std::vector<Segment> remaining;
  remaining.reserve(row.segments.size() + 1);
  for (const Segment& segment : row.segments) {
    if (right <= segment.xl + kTol || left >= segment.xh - kTol) {
      remaining.push_back(segment);
      continue;
    }
    if (left < segment.xl - kTol || right > segment.xh + kTol) {
      throw std::runtime_error(
          "multi-row placement is not contained in a free interval");
    }
    if (left - segment.xl + kTol >= site_width) {
      Segment before;
      before.xl = segment.xl;
      before.xh = left;
      remaining.push_back(before);
    }
    if (segment.xh - right + kTol >= site_width) {
      Segment after;
      after.xl = right;
      after.xh = segment.xh;
      remaining.push_back(after);
    }
  }
  row.segments.swap(remaining);
  row.max_segment_length = 0;
  double previous_xh = -std::numeric_limits<double>::infinity();
  for (const Segment& segment : row.segments) {
    if (segment.xl < previous_xh - kTol) {
      throw std::runtime_error(
          "multi-row subtraction produced overlapping row segments");
    }
    verify_site_integral(segment.xl - xl, site_width,
                         "multi-row segment left edge");
    verify_site_integral(segment.xh - xl, site_width,
                         "multi-row segment right edge");
    const double length = segment.xh - segment.xl;
    row.max_segment_length = std::max(
        row.max_segment_length,
        std::nextafter(length, std::numeric_limits<double>::infinity()));
    previous_xh = segment.xh;
  }
}

template <typename T>
void place_multi_row_cells(const std::vector<MultiRowCell>& cells,
                           std::vector<Row>& rows, T* x, T* y,
                           double xl, double yl, double site_width,
                           double row_height, AbacusRSStats* stats) {
  double displacement_sum = 0;
  for (const MultiRowCell& cell : cells) {
    const int max_start =
        static_cast<int>(rows.size()) - cell.row_span;
    if (max_start < 0) {
      throw std::runtime_error(
          "no multi-row placement can accommodate cell id " +
          std::to_string(cell.id) + " row_span " +
          std::to_string(cell.row_span) + ": cell is taller than the die");
    }
    const double clamped_y = clamp_value(cell.y1, yl, yl + max_start * row_height);
    const double row_ratio = (clamped_y - yl) / row_height;
    if (!std::isfinite(row_ratio) || row_ratio < 0 ||
        row_ratio > static_cast<double>(max_start)) {
      throw std::runtime_error("multi-row start row ratio is out of range");
    }
    const double rounded_start = clamp_value(
        std::round(row_ratio), 0.0, static_cast<double>(max_start));
    const int start_row = static_cast<int>(rounded_start);

    MultiRowPlacement best;
    for (int distance = 0; distance <= max_start; ++distance) {
      int candidates[2] = {-1, -1};
      int candidate_count = 0;
      const int lower = start_row - distance;
      const int upper = start_row + distance;
      if (lower >= 0) candidates[candidate_count++] = lower;
      if (distance != 0 && upper <= max_start) {
        candidates[candidate_count++] = upper;
      }
      if (candidate_count == 0) continue;

      double ring_min_vertical_cost =
          std::numeric_limits<double>::infinity();
      double vertical_costs[2] = {0, 0};
      for (int i = 0; i < candidate_count; ++i) {
        const double dy = yl + candidates[i] * row_height - cell.y1;
        vertical_costs[i] = dy * dy;
        if (!std::isfinite(vertical_costs[i])) {
          throw std::runtime_error(
              "multi-row vertical displacement overflowed");
        }
        ring_min_vertical_cost =
            std::min(ring_min_vertical_cost, vertical_costs[i]);
      }
      // Both starts at the same |r-r0| are considered as one ring.  Using the
      // ring minimum preserves the requested stop even when r0 is on the
      // lower side of a fractional GP row and the upper start is closer.
      if (best.feasible && ring_min_vertical_cost >= best.cost) break;

      for (int i = 0; i < candidate_count; ++i) {
        if (best.feasible && vertical_costs[i] >= best.cost) continue;
        const auto intervals = intersect_multi_row_free_intervals(
            rows, candidates[i], cell.row_span, cell.width);
        double candidate_x = 0;
        double horizontal_cost = 0;
        if (!nearest_site_in_intervals(intervals, cell, xl, site_width,
                                       &candidate_x, &horizontal_cost)) {
          continue;
        }
        const double cost = horizontal_cost + vertical_costs[i];
        if (!std::isfinite(cost)) {
          throw std::runtime_error("multi-row displacement cost overflowed");
        }
        if (!best.feasible || cost < best.cost) {
          best.feasible = true;
          best.cost = cost;
          best.x = candidate_x;
          best.row = candidates[i];
        }
      }
    }
    if (!best.feasible) {
      throw std::runtime_error(
          "no multi-row placement can accommodate cell id " +
          std::to_string(cell.id) + " row_span " +
          std::to_string(cell.row_span));
    }

    x[cell.id] = static_cast<T>(best.x);
    y[cell.id] = static_cast<T>(yl + best.row * row_height);
    const double placed_x = static_cast<double>(x[cell.id]);
    const double placed_y = static_cast<double>(y[cell.id]);
    const double placed_right = placed_x + cell.width;
    if (!std::isfinite(placed_x) || !std::isfinite(placed_y) ||
        !std::isfinite(placed_right)) {
      throw std::runtime_error("multi-row output coordinate is not finite");
    }
    verify_site_integral(placed_x - xl, site_width,
                         "multi-row cell output coordinate");
    for (int offset = 0; offset < cell.row_span; ++offset) {
      subtract_multi_row_interval(
          rows.at(static_cast<std::size_t>(best.row + offset)),
          placed_x, placed_right, xl, site_width);
    }

    const double displacement =
        std::max(std::abs(placed_x - cell.x1),
                 std::abs(placed_y - cell.y1)) /
        row_height;
    if (!std::isfinite(displacement)) {
      throw std::runtime_error(
          "multi-row normalized displacement is not finite");
    }
    displacement_sum += displacement;
    stats->multi_row_max_disp_h =
        std::max(stats->multi_row_max_disp_h, displacement);
  }
  stats->multi_row_cells = cells.size();
  if (!cells.empty()) {
    stats->multi_row_mean_disp_h = displacement_sum / cells.size();
  }
}

void verify_output_in_real_subrows(
    double out_x, double out_y, double width, int row_span,
    double xl, double yl, double xh, double yh, double site_width,
    double row_height, const std::vector<Row>& rows, int cell_id,
    const char* kind) {
  const double row_float = (out_y - yl) / row_height;
  const double out_right = out_x + width;
  const double out_top = out_y + row_span * row_height;
  if (!std::isfinite(out_x) || !std::isfinite(out_y) ||
      !std::isfinite(row_float) || !std::isfinite(out_right) ||
      !std::isfinite(out_top) || out_x < xl - 1.0e-7 ||
      out_right > xh + 1.0e-7 || out_y < yl - 1.0e-7 ||
      out_top > yh + 1.0e-7 ||
      std::abs(row_float - std::round(row_float)) > 1.0e-7) {
    throw std::runtime_error(std::string(kind) +
                             " output is non-finite, unaligned, or outside die");
  }
  verify_site_integral(out_x - xl, site_width,
                       std::string(kind) + " output coordinate");
  const double rounded_row = std::round(row_float);
  const int max_start = static_cast<int>(rows.size()) - row_span;
  if (max_start < 0 || rounded_row < 0 ||
      rounded_row > static_cast<double>(max_start)) {
    throw std::runtime_error(std::string(kind) +
                             " output start row is outside the die");
  }
  const int start_row = static_cast<int>(rounded_row);
  for (int offset = 0; offset < row_span; ++offset) {
    bool inside_real_subrow = false;
    for (const auto& subrow :
         rows.at(static_cast<std::size_t>(start_row + offset)).subrows) {
      if (out_x >= subrow.first - 1.0e-7 &&
          out_right <= subrow.second + 1.0e-7) {
        inside_real_subrow = true;
        break;
      }
    }
    if (!inside_real_subrow) {
      throw std::runtime_error(
          std::string(kind) +
          " output lies outside every real subrow at id " +
          std::to_string(cell_id));
    }
  }
}

}  // namespace

template <typename T>
AbacusRSStats abacusRSLegalizationCPU(
    const T* init_x, const T* init_y, const T* node_size_x,
    const T* node_size_y, const T* row_boxes_data, int num_row_box_values,
    T* x, T* y, double xl, double yl, double xh, double yh,
    double site_width, double row_height, int num_nodes,
    int num_movable_nodes) {
  if (!std::isfinite(xl) || !std::isfinite(yl) || !std::isfinite(xh) ||
      !std::isfinite(yh) || !std::isfinite(site_width) ||
      !std::isfinite(row_height) ||
      !(xh > xl && yh > yl && site_width > 0 && row_height > 0)) {
    throw std::runtime_error("invalid placement geometry");
  }
  if (num_movable_nodes < 0 || num_nodes < num_movable_nodes) {
    throw std::runtime_error("invalid movable or physical node count");
  }
  const char* verify_search_env =
      std::getenv("DREAMPLACE_ABACUS_RS_VERIFY_SEGMENT_SEARCH");
  const bool verify_segment_search =
      verify_search_env != nullptr && std::string(verify_search_env) != "0";

  std::vector<Cell> cells;
  std::vector<MultiRowCell> multi_row_cells;
  std::vector<double> obs_x;
  std::vector<double> obs_y;
  std::vector<double> obs_w;
  std::vector<double> obs_h;
  cells.reserve(num_movable_nodes);
  obs_x.reserve(num_nodes);
  obs_y.reserve(num_nodes);
  obs_w.reserve(num_nodes);
  obs_h.reserve(num_nodes);

  if (num_row_box_values <= 0 || num_row_box_values % 4 != 0) {
    throw std::runtime_error("invalid row box count");
  }
  std::vector<double> row_boxes;
  row_boxes.reserve(static_cast<std::size_t>(num_row_box_values));
  for (int i = 0; i < num_row_box_values; ++i) {
    const double value = static_cast<double>(row_boxes_data[i]);
    if (!std::isfinite(value)) {
      throw std::runtime_error("non-finite real subrow coordinate");
    }
    row_boxes.push_back(value);
  }

  AbacusRSStats stats;
  for (int id = 0; id < num_nodes; ++id) {
    const double px = static_cast<double>(init_x[id]);
    const double py = static_cast<double>(init_y[id]);
    const double current_x = static_cast<double>(x[id]);
    const double current_y = static_cast<double>(y[id]);
    const double width = static_cast<double>(node_size_x[id]);
    const double height = static_cast<double>(node_size_y[id]);
    if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(width) ||
        !std::isfinite(height) || !std::isfinite(current_x) ||
        !std::isfinite(current_y) || !(width > 0) || !(height > 0)) {
      throw std::runtime_error("invalid physical node position or size at id " +
                               std::to_string(id));
    }
    const bool movable_greedy_height =
        id < num_movable_nodes && height <= 5.0 * row_height + kTypeTol;
    const bool single_row =
        movable_greedy_height && std::abs(height - row_height) <= kTypeTol;
    if (single_row) {
      verify_site_integral(width, site_width, "cell width");
      cells.push_back({id, px, py, width});
    } else if (movable_greedy_height) {
      const double row_span_ratio = height / row_height;
      const double rounded_row_span = std::round(row_span_ratio);
      const bool integral_multi_rows =
          std::isfinite(row_span_ratio) && rounded_row_span >= 2.0 &&
          rounded_row_span <= 5.0 &&
          std::abs(row_span_ratio - rounded_row_span) <= kTypeTol;
      if (integral_multi_rows) {
        verify_site_integral(width, site_width, "cell width");
        const int row_span = static_cast<int>(rounded_row_span);
        multi_row_cells.push_back({id, px, py, width, row_span});
      } else {
        ++stats.non_integral_row_height_cells;
        obs_x.push_back(px);
        obs_y.push_back(py);
        obs_w.push_back(width);
        obs_h.push_back(height);
      }
    } else {
      obs_x.push_back(px);
      obs_y.push_back(py);
      obs_w.push_back(width);
      obs_h.push_back(height);
    }
  }

  std::sort(cells.begin(), cells.end(), [](const Cell& a, const Cell& b) {
    if (a.x1 != b.x1) return a.x1 < b.x1;
    return a.id < b.id;
  });
  std::sort(multi_row_cells.begin(), multi_row_cells.end(),
            [](const MultiRowCell& a, const MultiRowCell& b) {
              if (a.x1 != b.x1) return a.x1 < b.x1;
              return a.id < b.id;
            });

  auto rows = build_rows(xl, yl, xh, yh, site_width, row_height, row_boxes,
                         obs_x, obs_y, obs_w, obs_h);
  for (const Row& row : rows) {
    if (row.segments.size() >
        static_cast<std::size_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error("too many row segments for int segment ids");
    }
    double previous_xh = -std::numeric_limits<double>::infinity();
    for (const Segment& segment : row.segments) {
      if (segment.xl < previous_xh - kTol) {
        throw std::runtime_error("row segments are not x-ordered and disjoint");
      }
      verify_site_integral(segment.xl - xl, site_width, "segment left edge");
      verify_site_integral(segment.xh - xl, site_width, "segment right edge");
      previous_xh = segment.xh;
    }
  }

  if (!multi_row_cells.empty()) {
    place_multi_row_cells(multi_row_cells, rows, x, y, xl, yl, site_width,
                          row_height, &stats);
  }

  std::vector<int> next_member(static_cast<std::size_t>(num_movable_nodes), -1);
  std::uint64_t total_rows_tried = 0;
  std::uint64_t max_rows_tried = 0;
  std::uint64_t rows_expanded_beyond_kmax = 0;
  for (const Cell& cell : cells) {
    // Clamp the finite GP coordinate in floating point before deriving an
    // integer row.  The clamped difference is bounded by the finite die span.
    const double clamped_cell_y = clamp_value(cell.y1, yl, yh);
    const double row_float = (clamped_cell_y - yl) / row_height;
    if (!std::isfinite(row_float) || row_float < 0 ||
        row_float > static_cast<double>(rows.size())) {
      throw std::runtime_error("cell row ratio is outside the supported range");
    }
    // Split the monotone row coordinates around floor((y-yl)/row_height).
    // Merging the downward and upward cursors by the exact binary64 key
    // (abs(dy),row_id) generates the true global order without materializing or
    // sorting all rows.  In particular a half-row tie visits the smaller id.
    const double floored_row = std::floor(row_float);
    if (!std::isfinite(floored_row) || floored_row < 0 ||
        floored_row > static_cast<double>(rows.size())) {
      throw std::runtime_error("lower cell row is outside the supported range");
    }
    std::int64_t down = static_cast<std::int64_t>(std::min(
        floored_row, static_cast<double>(rows.size() - 1)));
    std::int64_t up = down + 1;

    Trial best;
    std::uint64_t tried = 0;
    int next_row_order = 0;
    bool stop = false;
    while (!stop &&
           (down >= 0 || up < static_cast<std::int64_t>(rows.size()))) {
        std::int64_t row_id_64 = -1;
        if (down < 0) {
          row_id_64 = up++;
        } else if (up >= static_cast<std::int64_t>(rows.size())) {
          row_id_64 = down--;
        } else {
          const double down_dy =
              yl + down * row_height - cell.y1;
          const double up_dy =
              yl + up * row_height - cell.y1;
          if (!std::isfinite(down_dy) || !std::isfinite(up_dy)) {
            throw std::runtime_error("row displacement is not finite");
          }
          const double down_abs_dy = std::abs(down_dy);
          const double up_abs_dy = std::abs(up_dy);
          if (down_abs_dy < up_abs_dy ||
              (down_abs_dy == up_abs_dy && down < up)) {
            row_id_64 = down--;
          } else {
            row_id_64 = up++;
          }
        }
        // row_id_64 was proved inside the int-sized row vector.
        const int row_id = static_cast<int>(row_id_64);
        const double dy = yl + row_id * row_height - cell.y1;
        const double vertical_cost = dy * dy;
        if (!std::isfinite(dy) || !std::isfinite(vertical_cost)) {
          throw std::runtime_error("vertical displacement cost overflowed");
        }
        // Rows are visited in the strict row_order=(|dy|, row_id) order.
        // Across rows we minimize (cost,row_order) exactly, so an equal
        // vertical lower bound cannot beat an already visited equal-cost row.
        const int row_order = next_row_order++;
        if (best.feasible && vertical_cost >= best.cost) {
          stop = true;
          break;
        }
        ++tried;
        Trial row_best;
        Row& candidate_row = rows[static_cast<std::size_t>(row_id)];
        auto& segments = candidate_row.segments;
        // K/A0/A2/b/C0 depend only on the committed row state and this cell.
        // Construct them lazily at the first capacity-feasible segment, then
        // at most once per (cell,row).  Only a and Btrial(best) are refreshed
        // when the row best changes.
        RowPruneEnvelope row_envelope;
        bool row_envelope_ready = false;
        const auto right_it = std::lower_bound(
            segments.begin(), segments.end(), cell.x1,
            [](const Segment& segment, double x) { return segment.xh < x; });
        int left = static_cast<int>(right_it - segments.begin()) - 1;
        int right = static_cast<int>(right_it - segments.begin());
        bool left_open = left >= 0;
        bool right_open = right < static_cast<int>(segments.size());
        double row_best_roundoff = std::numeric_limits<double>::infinity();
        double row_close_bound = std::numeric_limits<double>::infinity();
        FrontierValue left_frontier;
        FrontierValue right_frontier;
        // Capacity-infeasible segments cannot participate in either strict
        // ordering.  Filter each monotone cursor in a tight side-local loop,
        // before doing even the frontier subtraction.  The two-sided merge
        // below therefore only handles candidates full enumeration can use.
        const auto refresh_left_frontier = [&]() {
          while (left >= 0 && !segment_has_capacity(
                                  segments[static_cast<std::size_t>(left)],
                                  cell)) {
            --left;
            ++stats.infeasible_fast_skips;
          }
          left_open = left >= 0;
          if (left_open) {
            left_frontier = make_frontier_value(
                segments[static_cast<std::size_t>(left)], cell);
          }
        };
        const auto refresh_right_frontier = [&]() {
          while (right < static_cast<int>(segments.size()) &&
                 !segment_has_capacity(
                     segments[static_cast<std::size_t>(right)], cell)) {
            ++right;
            ++stats.infeasible_fast_skips;
          }
          right_open = right < static_cast<int>(segments.size());
          if (right_open) {
            right_frontier = make_frontier_value(
                segments[static_cast<std::size_t>(right)], cell);
          }
        };
        refresh_left_frontier();
        refresh_right_frontier();
        while (left_open || right_open) {
          bool take_left = false;
          if (!right_open) {
            take_left = true;
          } else if (left_open) {
            // Cache the frontier subtraction used for selection.  Its square
            // and lower bound are completed only after the capacity fast path.
            take_left = left_frontier.distance < right_frontier.distance ||
                        (left_frontier.distance == right_frontier.distance &&
                         left < right);
          }
          const int segment_id = take_left ? left : right;
          const Segment& segment =
              segments[static_cast<std::size_t>(segment_id)];
          FrontierValue& frontier =
              take_left ? left_frontier : right_frontier;

          const auto advance_selected_frontier = [&]() {
            if (take_left) {
              --left;
              refresh_left_frontier();
            } else {
              ++right;
              refresh_right_frontier();
            }
          };

          // Only the row-wide a+b*d^2 envelope may close a monotone side.  A
          // per-segment tolerance below can skip this candidate but has no
          // statement about segments farther along the same suffix.
          if (row_best.feasible && !row_envelope_ready) {
            row_envelope = make_row_prune_envelope(
                candidate_row, cell, vertical_cost);
            row_envelope_ready = true;
            row_close_bound = row_close_a(row_envelope, row_best.cost);
          }
          if (row_best.feasible && row_envelope_strictly_closes(
                  row_envelope, row_close_bound, frontier.distance)) {
            ++stats.side_closures;
            if (take_left) {
              left_open = false;
            } else {
              right_open = false;
            }
            continue;
          }
          complete_frontier_value(frontier, vertical_cost);

          // Count a feasible candidate that really reaches trial_insert while
          // either the row suffix proof or the per-candidate proof is disabled
          // by an unrepresentable/unsafe envelope.  This is an observable seam
          // for the required scan-not-stop degradation contract.
          bool degraded_trial = row_best.feasible && row_envelope_ready &&
                                !row_envelope.usable;
          if (row_best.feasible) {
            ++stats.segment_prune_checks;
            const double lower_error = lower_bound_roundoff_bound(
                cell, frontier, vertical_cost);
            const double tol_old = old_prune_tolerance(
                lower_error, row_best_roundoff);
            const bool old_would_prune = lower_bound_strictly_prunes(
                frontier.lower_bound, row_best.cost, tol_old);
            if (old_would_prune) {
              ++stats.old_prunes;
              const double tolerance = segment_prune_tolerance(
                  segment, cell, lower_error, row_best.cost,
                  row_best_roundoff);
              if (lower_bound_strictly_prunes(
                      frontier.lower_bound, row_best.cost, tolerance)) {
                ++stats.new_prunes;
                advance_selected_frontier();
                continue;
              }
              degraded_trial =
                  degraded_trial || !std::isfinite(tolerance);
            } else {
              // tol_full >= tol_old.  If the cheap old threshold cannot
              // prune, the candidate envelope cannot prune either.
              degraded_trial = degraded_trial ||
                               !std::isfinite(frontier.lower_bound) ||
                               !std::isfinite(lower_error) ||
                               !std::isfinite(tol_old);
            }
          }
          advance_selected_frontier();
          if (degraded_trial) ++stats.degraded_trials;
          Trial candidate = trial_insert(segment, cell, vertical_cost);
          candidate.row = row_id;
          candidate.segment = segment_id;
          if (segment_trial_better(candidate, row_best)) {
            row_best = candidate;
            row_best_roundoff = trial_roundoff_bound(row_best);
            if (row_envelope_ready) {
              row_close_bound = row_close_a(row_envelope, row_best.cost);
            }
          }
        }
        if (verify_segment_search) {
          Trial full_scan_best;
          for (std::size_t segment_id = 0;
               segment_id < segments.size(); ++segment_id) {
            Trial candidate = trial_insert(segments[segment_id], cell,
                                           vertical_cost);
            candidate.row = row_id;
            candidate.segment = static_cast<int>(segment_id);
            if (segment_trial_better(candidate, full_scan_best)) {
              full_scan_best = candidate;
            }
          }
          if (row_best.feasible != full_scan_best.feasible ||
              (row_best.feasible &&
               (row_best.segment != full_scan_best.segment ||
                row_best.cost != full_scan_best.cost))) {
            throw std::runtime_error(
                "optimized segment search differs from full enumeration");
          }
        }
        row_best.row_order = row_order;
        if (row_trial_better(row_best, best)) {
          best = row_best;
        }
        // kMaxRows caps the search only after a feasible row has been found.
        // When the first 64 rows are infeasible, continue through all rows
        // until the first feasible row and account for every extra row.
        if (tried >= static_cast<std::uint64_t>(kMaxRows) && best.feasible) {
          stop = true;
        }
    }
    if (!best.feasible) {
      throw std::runtime_error("no row segment can accommodate cell id " +
                               std::to_string(cell.id));
    }
    if (tried > static_cast<std::uint64_t>(kMaxRows)) {
      rows_expanded_beyond_kmax +=
          tried - static_cast<std::uint64_t>(kMaxRows);
    }
    Row& committed_row = rows[static_cast<std::size_t>(best.row)];
    Segment& committed_segment =
        committed_row.segments[static_cast<std::size_t>(best.segment)];
    commit_trial(committed_segment, best, cell, next_member);
    update_row_envelope_after_commit(committed_row, committed_segment);
    total_rows_tried += tried;
    max_rows_tried = std::max(max_rows_tried, tried);
  }

  std::size_t assigned = 0;
  std::vector<unsigned char> output_assigned(
      static_cast<std::size_t>(num_movable_nodes), 0);
  for (std::size_t row_id = 0; row_id < rows.size(); ++row_id) {
    const double row_y = yl + row_id * row_height;
    for (Segment& segment : rows[row_id].segments) {
      double previous_end = segment.xl;
      for (Cluster& cluster : segment.clusters) {
        double snapped = segment.xl +
            std::floor(cluster.x / site_width + kSnapTol) * site_width;
        snapped = std::max(snapped, previous_end);
        if (snapped + cluster.width > segment.xh + 1.0e-7) {
          throw std::runtime_error("site snapping pushed a cluster beyond its segment");
        }
        double cursor = snapped;
        int member = cluster.head;
        while (member >= 0) {
          if (member >= num_movable_nodes || output_assigned[member]) {
            throw std::runtime_error("corrupt cluster membership chain");
          }
          x[member] = static_cast<T>(cursor);
          y[member] = static_cast<T>(row_y);
          output_assigned[member] = 1;
          cursor += static_cast<double>(node_size_x[member]);
          ++assigned;
          if (member == cluster.tail) break;
          member = next_member.at(static_cast<std::size_t>(member));
        }
        if (member != cluster.tail ||
            std::abs(cursor - (snapped + cluster.width)) > 1.0e-6) {
          throw std::runtime_error("incomplete cluster membership chain");
        }
        previous_end = cursor;
      }
    }
  }
  if (assigned != cells.size()) {
    throw std::runtime_error("not every handled cell received an output coordinate");
  }

  // This explicit postcondition uses the original subrow boxes, not the
  // rectangular die or the obstacle-trimmed segments, so it also guards any
  // future placement-path change from returning coordinates in a row gap.
  for (const Cell& cell : cells) {
    const double out_x = static_cast<double>(x[cell.id]);
    const double out_y = static_cast<double>(y[cell.id]);
    const double row_float = (out_y - yl) / row_height;
    if (!std::isfinite(out_x) || !std::isfinite(out_y) ||
        !std::isfinite(row_float) || row_float < 0 ||
        row_float > static_cast<double>(rows.size() - 1) ||
        std::abs(row_float - std::round(row_float)) > 1.0e-7) {
      throw std::runtime_error("handled cell output is non-finite or row-unaligned");
    }
    const double rounded_row = std::round(row_float);
    // rounded_row is finite and proved inside the row-vector/index range.
    const int row_id = static_cast<int>(rounded_row);
    const double out_right = out_x + cell.width;
    if (!std::isfinite(out_right)) {
      throw std::runtime_error("handled cell right endpoint overflowed");
    }
    bool inside_real_subrow = false;
    if (row_id >= 0 && row_id < static_cast<int>(rows.size())) {
      for (const auto& subrow : rows[static_cast<std::size_t>(row_id)].subrows) {
        if (out_x >= subrow.first - 1.0e-7 &&
            out_right <= subrow.second + 1.0e-7) {
          inside_real_subrow = true;
          break;
        }
      }
    }
    if (!inside_real_subrow) {
      throw std::runtime_error(
          "handled cell output lies outside every real subrow at id " +
          std::to_string(cell.id));
    }
  }
  for (const MultiRowCell& cell : multi_row_cells) {
    const double out_x = static_cast<double>(x[cell.id]);
    const double out_y = static_cast<double>(y[cell.id]);
    verify_output_in_real_subrows(
        out_x, out_y, cell.width, cell.row_span, xl, yl, xh, yh,
        site_width, row_height, rows, cell.id, "multi-row cell");
  }

  stats.handled_cells = cells.size();
  double displacement_sum = 0;
  for (const Cell& cell : cells) {
    const double displacement =
        std::max(std::abs(static_cast<double>(x[cell.id]) - cell.x1),
                 std::abs(static_cast<double>(y[cell.id]) - cell.y1)) /
        row_height;
    if (!std::isfinite(displacement)) {
      throw std::runtime_error("normalized displacement is not finite");
    }
    displacement_sum += displacement;
    stats.max_disp_h = std::max(stats.max_disp_h, displacement);
    if (displacement > kTol) ++stats.moved_cells;
  }
  if (!cells.empty()) {
    stats.mean_disp_h = displacement_sum / cells.size();
    stats.rows_tried_mean = static_cast<double>(total_rows_tried) / cells.size();
  }
  stats.rows_tried_max = max_rows_tried;
  stats.rows_expanded_beyond_kmax = rows_expanded_beyond_kmax;
  return stats;
}

std::vector<at::Tensor> abacus_rs_legalization_forward(
    at::Tensor init_pos, at::Tensor pos, at::Tensor node_size_x,
    at::Tensor node_size_y, at::Tensor node_weights,
    at::Tensor flat_region_boxes, at::Tensor flat_region_boxes_start,
    at::Tensor node2fence_region_map, at::Tensor row_boxes, double xl,
    double yl, double xh, double yh, double site_width, double row_height,
    int num_bins_x, int num_bins_y, int num_movable_nodes,
    int num_terminal_NIs, int num_filler_nodes) {
  const auto check_flat_cpu_contiguous = [](const at::Tensor& tensor,
                                             const char* name) {
    if (!tensor.device().is_cpu() || tensor.dim() != 1 ||
        !tensor.is_contiguous()) {
      throw std::runtime_error(std::string(name) +
                               " must be a contiguous one-dimensional CPU tensor");
    }
  };
  check_flat_cpu_contiguous(init_pos, "init_pos");
  check_flat_cpu_contiguous(pos, "pos");
  check_flat_cpu_contiguous(node_size_x, "node_size_x");
  check_flat_cpu_contiguous(node_size_y, "node_size_y");
  check_flat_cpu_contiguous(node_weights, "node_weights");
  check_flat_cpu_contiguous(flat_region_boxes, "flat_region_boxes");
  check_flat_cpu_contiguous(flat_region_boxes_start,
                            "flat_region_boxes_start");
  check_flat_cpu_contiguous(node2fence_region_map,
                            "node2fence_region_map");
  check_flat_cpu_contiguous(row_boxes, "row_boxes");
  if (init_pos.numel() % 2 != 0 || pos.numel() % 2 != 0) {
    throw std::runtime_error("position tensor length must be even");
  }
  if (init_pos.numel() != pos.numel()) {
    throw std::runtime_error("init_pos and pos lengths differ");
  }
  if (pos.scalar_type() != at::kFloat && pos.scalar_type() != at::kDouble) {
    throw std::runtime_error("positions must have float32 or float64 dtype");
  }
  if (init_pos.scalar_type() != pos.scalar_type() ||
      node_size_x.scalar_type() != pos.scalar_type() ||
      node_size_y.scalar_type() != pos.scalar_type() ||
      node_weights.scalar_type() != pos.scalar_type() ||
      flat_region_boxes.scalar_type() != pos.scalar_type() ||
      row_boxes.scalar_type() != pos.scalar_type()) {
    throw std::runtime_error("floating-point tensor dtypes must match pos");
  }
  const auto is_integer_map = [](const at::Tensor& tensor) {
    return tensor.scalar_type() == at::kInt ||
           tensor.scalar_type() == at::kLong;
  };
  if (!is_integer_map(flat_region_boxes_start) ||
      !is_integer_map(node2fence_region_map)) {
    throw std::runtime_error("map tensors must have int32 or int64 dtype");
  }

  const std::int64_t total_nodes_64 = init_pos.numel() / 2;
  if (total_nodes_64 > std::numeric_limits<int>::max()) {
    throw std::runtime_error("too many nodes for AbacusRS");
  }
  const int total_nodes = static_cast<int>(total_nodes_64);
  if (node_size_x.numel() < total_nodes ||
      node_size_y.numel() < total_nodes ||
      node_weights.numel() < total_nodes) {
    throw std::runtime_error("geometry tensor is shorter than total_nodes");
  }
  if (flat_region_boxes.numel() % 4 != 0 ||
      flat_region_boxes_start.numel() < 1) {
    throw std::runtime_error("invalid fence-region map lengths");
  }
  if (node2fence_region_map.numel() != 0 &&
      node2fence_region_map.numel() < num_movable_nodes) {
    throw std::runtime_error("node2fence_region_map is shorter than movable count");
  }
  if (num_movable_nodes < 0 || num_terminal_NIs < 0 ||
      num_filler_nodes < 0 ||
      total_nodes - num_terminal_NIs - num_filler_nodes < num_movable_nodes) {
    throw std::runtime_error("inconsistent node counts");
  }
  if (flat_region_boxes_start.numel() > 1 || flat_region_boxes.numel() > 0) {
    throw std::runtime_error("fence regions are unsupported");
  }

  if (!std::isfinite(xl) || !std::isfinite(yl) || !std::isfinite(xh) ||
      !std::isfinite(yh) || !std::isfinite(site_width) ||
      !std::isfinite(row_height) || !(xh > xl) || !(yh > yl) ||
      !(site_width > 0) || !(row_height > 0)) {
    throw std::runtime_error("die/site/row scalars must be finite and positive");
  }
  const double row_count = (yh - yl) / row_height;
  if (!std::isfinite(row_count) || row_count < 1 ||
      row_count > std::numeric_limits<int>::max() ||
      std::abs(row_count - std::round(row_count)) > 1.0e-7) {
    throw std::runtime_error("row count cannot be represented safely as int");
  }
  if (row_boxes.numel() <= 0 ||
      row_boxes.numel() > std::numeric_limits<int>::max() ||
      row_boxes.numel() % 4 != 0 ||
      !at::isfinite(row_boxes).all().item<bool>()) {
    throw std::runtime_error("row_boxes must be finite [xl,yl,xh,yh] boxes");
  }

  auto pos_copy = pos.clone();
  AbacusRSStats stats;
  const int physical_nodes = total_nodes - num_filler_nodes - num_terminal_NIs;
  const auto physical_finite = [physical_nodes, total_nodes](
                                   const at::Tensor& packed) {
    return at::isfinite(packed.slice(0, 0, physical_nodes)).all().item<bool>() &&
           at::isfinite(packed.slice(0, total_nodes,
                                      total_nodes + physical_nodes))
               .all()
               .item<bool>();
  };
  if (!physical_finite(init_pos) || !physical_finite(pos) ||
      !at::isfinite(node_size_x.slice(0, 0, physical_nodes))
           .all()
           .item<bool>() ||
      !at::isfinite(node_size_y.slice(0, 0, physical_nodes))
           .all()
           .item<bool>() ||
      !(node_size_x.slice(0, 0, physical_nodes) > 0).all().item<bool>() ||
      !(node_size_y.slice(0, 0, physical_nodes) > 0).all().item<bool>()) {
    throw std::runtime_error(
        "physical positions must be finite and physical sizes strictly positive");
  }
  DREAMPLACE_DISPATCH_FLOATING_TYPES(pos, "abacusRSLegalizationCPU", [&] {
    stats = abacusRSLegalizationCPU<scalar_t>(
        DREAMPLACE_TENSOR_DATA_PTR(init_pos, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(init_pos, scalar_t) + total_nodes,
        DREAMPLACE_TENSOR_DATA_PTR(node_size_x, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(node_size_y, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(row_boxes, scalar_t),
        static_cast<int>(row_boxes.numel()),
        DREAMPLACE_TENSOR_DATA_PTR(pos_copy, scalar_t),
        DREAMPLACE_TENSOR_DATA_PTR(pos_copy, scalar_t) + total_nodes,
        xl, yl, xh, yh, site_width, row_height, physical_nodes,
        num_movable_nodes);
  });

  auto stats_tensor = torch::tensor(
      {static_cast<double>(stats.moved_cells), stats.max_disp_h,
       stats.mean_disp_h, stats.rows_tried_mean,
       static_cast<double>(stats.rows_tried_max),
       static_cast<double>(stats.handled_cells),
       static_cast<double>(stats.rows_expanded_beyond_kmax),
       static_cast<double>(stats.segment_prune_checks),
       static_cast<double>(stats.old_prunes),
       static_cast<double>(stats.new_prunes),
       static_cast<double>(stats.side_closures),
       static_cast<double>(stats.degraded_trials),
       static_cast<double>(stats.infeasible_fast_skips),
       static_cast<double>(stats.multi_row_cells),
       stats.multi_row_max_disp_h, stats.multi_row_mean_disp_h,
       static_cast<double>(stats.non_integral_row_height_cells)},
      torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU));
  return {pos_copy, stats_tensor};
}

// Narrow test seams for the numerical guard and the exact trial-increment
// recurrence.  They reuse production helpers; no legalization path branches
// on test state.
double abacus_rs_test_roundoff_guard(double value, double new_cost,
                                     double old_cost, std::size_t members,
                                     double span) {
  return clamp_nonnegative(value, new_cost, old_cost, members, span,
                           "test cluster displacement increment");
}

double abacus_rs_test_roundoff_bound(double new_cost, double old_cost,
                                     std::size_t members, double span) {
  return recurrence_roundoff_bound(new_cost, old_cost, members, span);
}

bool abacus_rs_test_strict_prune(double lower_bound, double best_cost,
                                 double tolerance) {
  return lower_bound_strictly_prunes(lower_bound, best_cost, tolerance);
}

at::Tensor abacus_rs_test_single_segment_trial_costs(
    at::Tensor desired_x, at::Tensor widths, double segment_xl,
    double segment_xh) {
  if (!desired_x.device().is_cpu() || !widths.device().is_cpu() ||
      desired_x.dim() != 1 || widths.dim() != 1 ||
      !desired_x.is_contiguous() || !widths.is_contiguous() ||
      desired_x.scalar_type() != at::kDouble ||
      widths.scalar_type() != at::kDouble ||
      desired_x.numel() != widths.numel() || desired_x.numel() < 1 ||
      desired_x.numel() > std::numeric_limits<int>::max() ||
      !std::isfinite(segment_xl) || !std::isfinite(segment_xh) ||
      !(segment_xh > segment_xl)) {
    throw std::runtime_error("invalid test trial-cost inputs");
  }
  const auto count = static_cast<int>(desired_x.numel());
  const auto* x_data = desired_x.data_ptr<double>();
  const auto* width_data = widths.data_ptr<double>();
  std::vector<Cell> cells;
  cells.reserve(static_cast<std::size_t>(count));
  for (int id = 0; id < count; ++id) {
    if (!std::isfinite(x_data[id]) || !std::isfinite(width_data[id]) ||
        !(width_data[id] > 0)) {
      throw std::runtime_error("invalid test cell");
    }
    cells.push_back({id, x_data[id], 0.0, width_data[id]});
  }
  std::sort(cells.begin(), cells.end(), [](const Cell& a, const Cell& b) {
    if (a.x1 != b.x1) return a.x1 < b.x1;
    return a.id < b.id;
  });
  Segment segment{segment_xl, segment_xh, 0.0, {}};
  std::vector<int> next_member(static_cast<std::size_t>(count), -1);
  std::vector<double> costs;
  costs.reserve(cells.size());
  for (const Cell& cell : cells) {
    Trial trial = trial_insert(segment, cell, 0.0);
    if (!trial.feasible) {
      throw std::runtime_error("test segment cannot accommodate cell");
    }
    costs.push_back(trial.cost);
    commit_trial(segment, trial, cell, next_member);
  }
  return torch::tensor(costs, torch::TensorOptions().dtype(torch::kFloat64));
}

at::Tensor abacus_rs_test_single_segment_aggregate_trace(
    at::Tensor desired_x, at::Tensor widths, double segment_xl,
    double segment_xh) {
  if (!desired_x.device().is_cpu() || !widths.device().is_cpu() ||
      desired_x.dim() != 1 || widths.dim() != 1 ||
      !desired_x.is_contiguous() || !widths.is_contiguous() ||
      desired_x.scalar_type() != at::kDouble ||
      widths.scalar_type() != at::kDouble ||
      desired_x.numel() != widths.numel() || desired_x.numel() < 1 ||
      desired_x.numel() > std::numeric_limits<int>::max() ||
      !std::isfinite(segment_xl) || !std::isfinite(segment_xh) ||
      !(segment_xh > segment_xl)) {
    throw std::runtime_error("invalid test aggregate-trace inputs");
  }
  const auto count = static_cast<int>(desired_x.numel());
  const auto* x_data = desired_x.data_ptr<double>();
  const auto* width_data = widths.data_ptr<double>();
  std::vector<Cell> cells;
  cells.reserve(static_cast<std::size_t>(count));
  for (int id = 0; id < count; ++id) {
    if (!std::isfinite(x_data[id]) || !std::isfinite(width_data[id]) ||
        !(width_data[id] > 0)) {
      throw std::runtime_error("invalid test aggregate-trace cell");
    }
    cells.push_back({id, x_data[id], 0.0, width_data[id]});
  }
  std::sort(cells.begin(), cells.end(), [](const Cell& a, const Cell& b) {
    if (a.x1 != b.x1) return a.x1 < b.x1;
    return a.id < b.id;
  });
  Segment segment{segment_xl, segment_xh, 0.0, {}};
  std::vector<int> next_member(static_cast<std::size_t>(count), -1);
  std::vector<double> trace;
  trace.reserve(static_cast<std::size_t>(count) * 4);
  for (const Cell& cell : cells) {
    Trial trial = trial_insert(segment, cell, 0.0);
    if (!trial.feasible) {
      throw std::runtime_error("test aggregate segment cannot accommodate cell");
    }
    const double remove_count = static_cast<double>(trial.remove_count);
    commit_trial(segment, trial, cell, next_member);
    CompensatedSum recomputed;
    for (const Cluster& cluster : segment.clusters) {
      recomputed.add(cluster_cost(cluster));
    }
    trace.push_back(remove_count);
    trace.push_back(static_cast<double>(segment.clusters.size()));
    trace.push_back(segment.cluster_cost_upper);
    trace.push_back(recomputed.value());
  }
  return torch::tensor(trace, torch::TensorOptions().dtype(torch::kFloat64))
      .reshape({count, 4});
}

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &DREAMPLACE_NAMESPACE::abacus_rs_legalization_forward,
        "Cross-row Abacus legalization forward (CPU)");
  m.def("_test_roundoff_guard",
        &DREAMPLACE_NAMESPACE::abacus_rs_test_roundoff_guard,
        "Test-only roundoff guard seam");
  m.def("_test_roundoff_bound",
        &DREAMPLACE_NAMESPACE::abacus_rs_test_roundoff_bound,
        "Test-only recurrence roundoff-bound seam");
  m.def("_test_strict_prune",
        &DREAMPLACE_NAMESPACE::abacus_rs_test_strict_prune,
        "Test-only outward-rounded strict-pruning seam");
  m.def("_test_single_segment_trial_costs",
        &DREAMPLACE_NAMESPACE::abacus_rs_test_single_segment_trial_costs,
        "Test-only single-segment trial-cost seam");
  m.def("_test_single_segment_aggregate_trace",
        &DREAMPLACE_NAMESPACE::abacus_rs_test_single_segment_aggregate_trace,
        "Test-only single-segment aggregate trace seam");
}
