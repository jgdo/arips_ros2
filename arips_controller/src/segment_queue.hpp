#pragma once

#include "fitted_tracker.hpp"
#include <deque>

namespace arips_controller
{
struct Arc
{
  int32_t id;
  Velocity velocity;
  FittedTracker cursor;
  double start = 0, end = 1;

  double duration() const {return (end - start) * arc_time;}
};

struct Cut
{
  size_t count;
  double fraction;
  double distance;
};

// The queue starts at the synchronized odometry/progress sample. Nominal
// duration encodes wheel travel, not time spent accelerating or braking.
struct SegmentQueue
{
  // Both the firmware and Stage count the executing arc in this limit.
  static constexpr size_t capacity = 50;
  std::deque<Arc> arcs;

  double remaining() const
  {
    double duration = 0;
    for (const auto & a : arcs) {
      duration += a.duration();
    }
    return duration;
  }

  // For a pause, integrate acceleration before converting elapsed time to
  // wheel-distance fraction. At replans use nominal times conservatively:
  // acceleration can only move the chosen boundary farther into the future.
  std::optional<Cut> cut(
    double age, double width, double lead_time, std::optional<double> pause_speed = {}) const
  {
    double time = age + lead_time, distance = 0;
    size_t count = 0;
    for (const auto & a : arcs) {
      ++count;
      const double speed = peak(a.velocity, width);
      const double length = speed * a.duration();
      if (pause_speed && speed > 0) {
        const double initial = std::min(*pause_speed, speed);
        const double ramp = (speed - initial) / wheel_acceleration;
        const double ramp_length = (speed + initial) * ramp / 2;
        const double t = std::min(time, ramp);
        const double travel = t * (initial + wheel_acceleration * t / 2) + (time - t) * speed;
        if (travel <= length + 1e-10) {
          return Cut{count, std::min(a.end, a.start + travel / (speed * arc_time)),
            distance + std::min(travel, length)};
        }
        if (length < ramp_length) {
          *pause_speed = std::sqrt(initial * initial + 2 * wheel_acceleration * length);
          time -= (*pause_speed - initial) / wheel_acceleration;
        } else {
          *pause_speed = speed;
          time -= ramp + (length - ramp_length) / speed;
        }
      } else {
        if (time <= a.duration() + 1e-8) {
          return Cut{count, a.end, distance + length};
        }
        time -= a.duration();
      }
      distance += length;
    }
    return {};
  }

  // Reserve enough distance to stop before the new profile. Its first
  // command may reverse a wheel, so do not depend on braking credit.
  std::optional<Cut> recoveryCut(double age, double width, double lead_time,
    double speed, double latency) const
  {
    auto candidate = cut(age, width, lead_time);
    while (candidate && candidate->count < arcs.size()) {
      if (feasible(*candidate, speed, width, age + latency)) {return candidate;}
      const auto & next = arcs[candidate->count++];
      candidate->distance += peak(next.velocity, width) * next.duration();
      candidate->fraction = next.end;
    }
    return {};
  }

  // Keep the planned final approach (including any heading correction)
  // when a late shift leaves too little travel for a smooth return. This
  // never completes the goal. The measured pose is checked after retirement.
  bool finishApproach(Pose projected, Pose goal, const Limits & limits) const
  {
    if (arcs.empty() || !arcs.back().cursor.done() ||
      fit::distance(projected, goal) > limits.goal_xy ||
      std::abs(angle(projected.yaw - goal.yaw)) > limits.yaw) {return false;}
    double travel = 0;
    for (const auto & a : arcs) {travel += std::abs(a.velocity.v) * a.duration();}
    return travel <= limits.goal_xy;
  }

  bool arrived(const FittedTracker & tracker, Pose pose, Pose goal, const Limits & limits) const
  {
    return arcs.empty() && tracker.done() && fit::distance(pose, goal) <= limits.goal_xy + 1e-9 &&
           std::abs(angle(goal.yaw - pose.yaw)) <= limits.yaw;
  }

  // Mirror the Stage drive junction constraint for the first new arc.
  // A wheel reversal forces a stop at the boundary. Otherwise the change
  // in normalized wheel rates may limit entry speed even on long arcs.
  double brakingCredit(Cut cut, double width, Velocity next) const
  {
    const auto previous = arcs.at(cut.count - 1).velocity;
    const double a = peak(previous, width), b = peak(next, width);
    if (!a || !b) {return 0;}
    double change = 0, normalized = 0;
    for (double offset : {-width / 2, width / 2}) {
      const double before = previous.v + offset * previous.w;
      const double after = next.v + offset * next.w;
      if (before * after < 0) {return 0;}
      change = std::max(change, std::abs(before - after));
      normalized = std::max(normalized, std::abs(before / a - after / b));
    }
    const double length = b * arc_time;
    double entry = std::sqrt(2 * wheel_acceleration * length);
    constexpr double jump = .010, tick = .001;
    if (entry >= b && change <= jump) {
      entry = a;
    } else {
      entry = std::min({entry, a, b});
      if (normalized > 0) {
        entry = std::min(entry, (jump - wheel_acceleration * tick) / normalized);
      }
    }
    return std::min(length, entry * entry / (2 * wheel_acceleration));
  }

  // The drive replans as soon as the first replacement arrives. Later
  // messages in the same batch cannot supply its braking distance.
  bool feasible(Cut cut, double speed, double width, double delay, double extra = 0) const
  {
    double cruise = speed;
    for (size_t i = 0; i < cut.count; ++i) {
      cruise = std::max(cruise, peak(arcs[i].velocity, width));
    }
    const double receipt = std::min(cruise, speed + wheel_acceleration * delay);
    const double travel = std::min(cruise * delay,
      speed * delay + wheel_acceleration * delay * delay / 2);
    return cut.distance > travel &&
      cut.distance + extra >= travel + receipt * receipt / (2 * wheel_acceleration);
  }

  template<class Collision>
  bool sweep(Pose & pose, Collision & collision, size_t count) const
  {
    if (collision(pose)) {
      return false;
    }
    for (size_t i = 0; i < count; ++i) {
      const auto & a = arcs[i];
      for (double t = a.duration(); t > 1e-10; t -= 0.01) {
        pose = predict(pose, a.velocity, std::min(t, 0.01));
        if (collision(pose)) {
          return false;
        }
      }
    }
    return true;
  }
};
}  // namespace arips_controller
