/**
 * @file   abacus_rs_legalize.cpp
 * @brief  Deterministic CPU-only cross-row Abacus legalization
 */
#include <algorithm>
#include <cmath>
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
constexpr long double kCompareTol = 1.0e-9L;
constexpr int kMaxRows = 64;

struct Cell {
  int id = -1;
  double x1 = 0;
  double y1 = 0;
  double width = 0;
};

struct Cluster {
  long double x = 0;
  long double e = 0;
  long double q = 0;
  long double s2 = 0;
  long double width = 0;
  int head = -1;
  int tail = -1;
};

struct Segment {
  double xl = 0;
  double xh = 0;
  double used_width = 0;
  std::vector<Cluster> clusters;
};

struct Row {
  std::vector<std::pair<double, double>> subrows;
  std::vector<Segment> segments;
};

struct Trial {
  bool feasible = false;
  long double cost = std::numeric_limits<long double>::infinity();
  Cluster cluster;
  std::size_t remove_count = 0;
  int row = -1;
  int segment = -1;
};

struct AbacusRSStats {
  std::uint64_t moved_cells = 0;
  double max_disp_h = 0;
  double mean_disp_h = 0;
  double rows_tried_mean = 0;
  std::uint64_t rows_tried_max = 0;
  std::uint64_t handled_cells = 0;
  std::uint64_t rows_expanded_beyond_kmax = 0;
};

long double clamp_value(long double value, long double lower,
                        long double upper) {
  return std::max(lower, std::min(value, upper));
}

long double clamp_nonnegative(long double value, long double scale,
                              std::size_t operation_count,
                              const char* what) {
  // For n floating-point operations, gamma_n = n*eps/(1-n*eps) bounds
  // accumulated relative roundoff.  All cluster moments are long double;
  // eight gamma_n covers the multiply/add/subtract expression and the
  // propagated input moments.  max(1, scale) supplies the corresponding
  // absolute floor near zero rather than an empirical coordinate tolerance.
  const long double eps = std::numeric_limits<long double>::epsilon();
  const long double n_eps =
      static_cast<long double>(std::max<std::size_t>(operation_count, 1)) * eps;
  if (n_eps >= 0.5L) {
    throw std::runtime_error("roundoff bound is not representable");
  }
  const long double gamma_n = n_eps / (1.0L - n_eps);
  const long double tolerance =
      8.0L * gamma_n * std::max(1.0L, scale);
  if (value < -tolerance) {
    throw std::runtime_error(std::string(what) + " is unexpectedly negative");
  }
  return std::max(0.0L, value);
}

long double cluster_cost(const Cluster& cluster) {
  const long double ex2 = cluster.e * cluster.x * cluster.x;
  const long double two_xq = 2.0L * cluster.x * cluster.q;
  const long double result = ex2 - two_xq + cluster.s2;
  return clamp_nonnegative(result, std::abs(ex2) + std::abs(two_xq) +
                           std::abs(cluster.s2), 8, "cluster cost");
}

struct CompensatedSum {
  long double sum = 0;
  long double correction = 0;

  void add(long double value) {
    const long double next = sum + value;
    if (std::abs(sum) >= std::abs(value)) {
      correction += (sum - next) + value;
    } else {
      correction += (value - next) + sum;
    }
    sum = next;
  }

  long double value() const { return sum + correction; }
};

Cluster merge_clusters(const Cluster& previous, const Cluster& current,
                       const Segment& segment) {
  Cluster result;
  result.e = previous.e + current.e;
  result.q = previous.q + current.q - current.e * previous.width;
  result.s2 = previous.s2 + current.s2 - 2.0L * previous.width * current.q +
              previous.width * previous.width * current.e;
  result.width = previous.width + current.width;
  result.x = clamp_value(result.q / result.e, 0.0L,
                         static_cast<long double>(segment.xh - segment.xl) -
                             result.width);
  result.head = previous.head;
  result.tail = current.tail;
  return result;
}

Trial trial_insert(const Segment& segment, const Cell& cell,
                   long double vertical_cost) {
  Trial trial;
  if (segment.xh - segment.xl - segment.used_width + kTol < cell.width) return trial;

  Cluster current;
  const long double local_x1 =
      static_cast<long double>(cell.x1) - segment.xl;
  current.e = 1.0L;
  current.q = local_x1;
  current.s2 = local_x1 * local_x1;
  current.width = cell.width;
  current.x = clamp_value(
      local_x1, 0.0L,
      static_cast<long double>(segment.xh - segment.xl - cell.width));
  current.head = current.tail = cell.id;

  CompensatedSum old_cost_sum;
  std::size_t remove_count = 0;
  for (std::size_t offset = 0; offset < segment.clusters.size(); ++offset) {
    const Cluster& previous = segment.clusters[segment.clusters.size() - 1 - offset];
    if (previous.x + previous.width <= current.x + kTol) break;
    old_cost_sum.add(cluster_cost(previous));
    current = merge_clusters(previous, current, segment);
    ++remove_count;
  }

  trial.feasible = true;
  trial.cluster = current;
  trial.remove_count = remove_count;
  const long double old_cost = old_cost_sum.value();
  const long double new_cost = cluster_cost(current);
  const long double delta = clamp_nonnegative(
      new_cost - old_cost, std::abs(new_cost) + std::abs(old_cost),
      16 + 8 * remove_count,
      "cluster displacement increment");
  trial.cost = delta + vertical_cost;
  return trial;
}

void commit_trial(Segment& segment, const Trial& trial, const Cell& cell,
                  std::vector<int>& next_member) {
  Cluster committed = trial.cluster;
  const std::size_t start = segment.clusters.size() - trial.remove_count;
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
  segment.used_width += cell.width;
}

std::vector<Row> build_rows(double xl, double yl, double xh, double yh,
                            double site_width, double row_height,
                            const std::vector<double>& row_boxes,
                            const std::vector<double>& obs_x,
                            const std::vector<double>& obs_y,
                            const std::vector<double>& obs_w,
                            const std::vector<double>& obs_h) {
  const double row_count_float = (yh - yl) / row_height;
  if (std::abs(row_count_float - std::round(row_count_float)) > 1.0e-7) {
    throw std::runtime_error("die height is not an integer number of rows");
  }
  if (!std::isfinite(row_count_float) || row_count_float < 1 ||
      row_count_float > std::numeric_limits<int>::max()) {
    throw std::runtime_error("computed row count is outside the supported range");
  }
  const int row_count = static_cast<int>(std::llround(row_count_float));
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
    const double row_float = (ryl - yl) / row_height;
    if (std::abs(row_float - std::round(row_float)) > 1.0e-7 ||
        std::abs((ryh - ryl) - row_height) > 1.0e-7) {
      throw std::runtime_error("real subrow is not aligned to one placement row");
    }
    const long long row_ll = std::llround(row_float);
    if (row_ll < 0 || row_ll >= row_count ||
        rxl < xl - kTol || rxh > xh + kTol) {
      throw std::runtime_error("real subrow lies outside the placement die");
    }
    const double left_ratio = (rxl - xl) / site_width;
    const double right_ratio = (rxh - xl) / site_width;
    if (std::abs(left_ratio - std::round(left_ratio)) > 1.0e-7 ||
        std::abs(right_ratio - std::round(right_ratio)) > 1.0e-7) {
      throw std::runtime_error("real subrow edge is not site aligned");
    }
    rows[static_cast<std::size_t>(row_ll)].subrows.push_back({rxl, rxh});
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
    if (oy1 <= yl || oy0 >= yh) continue;
    int first = static_cast<int>(std::floor((oy0 - yl) / row_height));
    int last = static_cast<int>(std::ceil((oy1 - yl) / row_height) - 1);
    first = std::max(0, first);
    last = std::min(row_count - 1, last);

    double left = xl + std::floor((obs_x[i] - xl) / site_width) * site_width;
    double right = xl + std::ceil((obs_x[i] + obs_w[i] - xl) / site_width) * site_width;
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
  }
  return rows;
}

void verify_site_integral(double value, double unit, const std::string& what) {
  const double ratio = value / unit;
  if (std::abs(ratio - std::round(ratio)) > 1.0e-7) {
    throw std::runtime_error(what + " is not an integer multiple of site width");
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

  std::vector<Cell> cells;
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
    const bool greedy_handled =
        id < num_movable_nodes && height <= 5.0 * row_height + kTypeTol;
    const bool single_row = std::abs(height - row_height) <= kTypeTol;
    if (greedy_handled && single_row) {
      verify_site_integral(width, site_width, "cell width");
      cells.push_back({id, px, py, width});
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

  auto rows = build_rows(xl, yl, xh, yh, site_width, row_height, row_boxes,
                         obs_x, obs_y, obs_w, obs_h);
  for (const Row& row : rows) {
    for (const Segment& segment : row.segments) {
      verify_site_integral(segment.xl - xl, site_width, "segment left edge");
      verify_site_integral(segment.xh - xl, site_width, "segment right edge");
    }
  }

  std::vector<int> next_member(static_cast<std::size_t>(num_movable_nodes), -1);
  std::uint64_t total_rows_tried = 0;
  std::uint64_t max_rows_tried = 0;
  std::uint64_t rows_expanded_beyond_kmax = 0;
  for (const Cell& cell : cells) {
    const long double row_float =
        (static_cast<long double>(cell.y1) - yl) / row_height;
    int r0 = 0;
    if (row_float >= static_cast<long double>(rows.size() - 1)) {
      r0 = static_cast<int>(rows.size()) - 1;
    } else if (row_float > 0) {
      r0 = static_cast<int>(std::llround(row_float));
    }

    Trial best;
    std::uint64_t tried = 0;
    bool stop = false;
    for (int distance = 0; distance < static_cast<int>(rows.size()) && !stop;
         ++distance) {
      int candidates[2] = {r0 - distance, r0 + distance};
      const int candidate_count = distance == 0 ? 1 : 2;
      if (candidate_count == 2) {
        const long double dy0 = std::abs(
            static_cast<long double>(yl) + candidates[0] * row_height - cell.y1);
        const long double dy1 = std::abs(
            static_cast<long double>(yl) + candidates[1] * row_height - cell.y1);
        if (dy1 < dy0 || (dy1 == dy0 && candidates[1] < candidates[0])) {
          std::swap(candidates[0], candidates[1]);
        }
      }
      for (int ci = 0; ci < candidate_count; ++ci) {
        const int row_id = candidates[ci];
        if (row_id < 0 || row_id >= static_cast<int>(rows.size())) continue;
        const long double dy =
            static_cast<long double>(yl) + row_id * row_height - cell.y1;
        const long double vertical_cost = dy * dy;
        if (best.feasible && vertical_cost >= best.cost - kCompareTol) {
          stop = true;
          break;
        }
        ++tried;
        Trial row_best;
        for (std::size_t segment_id = 0;
             segment_id < rows[row_id].segments.size(); ++segment_id) {
          Trial candidate = trial_insert(rows[row_id].segments[segment_id],
                                         cell, vertical_cost);
          candidate.row = row_id;
          candidate.segment = static_cast<int>(segment_id);
          if (candidate.feasible &&
              (!row_best.feasible ||
               candidate.cost < row_best.cost - kCompareTol ||
               (std::abs(candidate.cost - row_best.cost) <= kCompareTol &&
                candidate.segment < row_best.segment))) {
            row_best = candidate;
          }
        }
        if (row_best.feasible &&
            (!best.feasible || row_best.cost < best.cost - kCompareTol)) {
          best = row_best;
        }
        // kMaxRows caps the search only after a feasible row has been found.
        // When the first 64 rows are infeasible, continue through all rows
        // until the first feasible row and account for every extra row.
        if (tried >= static_cast<std::uint64_t>(kMaxRows) && best.feasible) {
          stop = true;
          break;
        }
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
    commit_trial(rows[best.row].segments[best.segment], best, cell, next_member);
    total_rows_tried += tried;
    max_rows_tried = std::max(max_rows_tried, tried);
  }

  std::size_t assigned = 0;
  std::vector<unsigned char> output_assigned(
      static_cast<std::size_t>(num_movable_nodes), 0);
  for (std::size_t row_id = 0; row_id < rows.size(); ++row_id) {
    const double row_y = yl + row_id * row_height;
    for (Segment& segment : rows[row_id].segments) {
      long double previous_end = segment.xl;
      for (Cluster& cluster : segment.clusters) {
        long double snapped = segment.xl +
            std::floor(cluster.x / site_width + kCompareTol) * site_width;
        snapped = std::max(snapped, previous_end);
        if (snapped + cluster.width > segment.xh + 1.0e-7L) {
          throw std::runtime_error("site snapping pushed a cluster beyond its segment");
        }
        long double cursor = snapped;
        int member = cluster.head;
        while (member >= 0) {
          if (member >= num_movable_nodes || output_assigned[member]) {
            throw std::runtime_error("corrupt cluster membership chain");
          }
          x[member] = static_cast<T>(cursor);
          y[member] = static_cast<T>(row_y);
          output_assigned[member] = 1;
          cursor += static_cast<long double>(node_size_x[member]);
          ++assigned;
          if (member == cluster.tail) break;
          member = next_member.at(static_cast<std::size_t>(member));
        }
        if (member != cluster.tail ||
            std::abs(cursor - (snapped + cluster.width)) > 1.0e-6L) {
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
        std::abs(row_float - std::round(row_float)) > 1.0e-7) {
      throw std::runtime_error("handled cell output is non-finite or row-unaligned");
    }
    const long long row_id = std::llround(row_float);
    bool inside_real_subrow = false;
    if (row_id >= 0 && row_id < static_cast<long long>(rows.size())) {
      for (const auto& subrow : rows[static_cast<std::size_t>(row_id)].subrows) {
        if (out_x >= subrow.first - 1.0e-7 &&
            out_x + cell.width <= subrow.second + 1.0e-7) {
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

  AbacusRSStats stats;
  stats.handled_cells = cells.size();
  double displacement_sum = 0;
  for (const Cell& cell : cells) {
    const double displacement =
        std::max(std::abs(static_cast<double>(x[cell.id]) - cell.x1),
                 std::abs(static_cast<double>(y[cell.id]) - cell.y1)) /
        row_height;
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
       static_cast<double>(stats.rows_expanded_beyond_kmax)},
      torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU));
  return {pos_copy, stats_tensor};
}

DREAMPLACE_END_NAMESPACE

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &DREAMPLACE_NAMESPACE::abacus_rs_legalization_forward,
        "Cross-row Abacus legalization forward (CPU)");
}
