#pragma once

#include "reference_path.hpp"
#include <deque>

namespace arips_controller
{
// Highest linear and rotational speed at this distance to the nearest obstacle.
inline Velocity obstacleLimit(double distance, const TrackingParams & p)
{
  const double t = std::clamp((distance - p.near_obstacle_distance) /
    (p.clear_obstacle_distance - p.near_obstacle_distance), 0., 1.);
  const double v = std::lerp(std::min(p.near_obstacle_speed, p.max_vel), p.max_vel, t);
  return {v, p.max_rot_vel * v / p.max_vel};
}

// Steers along a fixed reference. Copies share the geometry, so a copy can
// simulate the closed loop ahead of the robot.
class PathTracker
{
public:
  enum class Phase {Drive, Pivot, Done, Failed};

  struct Output
  {
    Velocity cmd{};
    Phase phase = Phase::Drive;
    double lateral = 0, heading = 0, remaining = 0;
  };

private:
  std::shared_ptr<const ReferencePath> path_;
  TrackingParams params_;
  size_t leg_ = 0;
  double s_ = 0;
  bool located_ = false, finishing_ = false, aligning_ = false, ending_ = false;
  bool pivoting_ = false;
  double pivot_turn_ = 0;
  Pose offset_{}, sidestep_{};
  Velocity last_{}, limit_{INFINITY, INFINITY};

public:
  PathTracker() = default;
  // The last command keeps a moving robot continuous when a goal is replaced.
  PathTracker(std::shared_ptr<const ReferencePath> path, const TrackingParams & params,
    Velocity last = {})
  : path_(std::move(path)), params_(params), last_(last) {}

  const TrackingParams & params() const {return params_;}
  const ReferencePath & path() const {return *path_;}
  Velocity last() const {return last_;}
  Pose offset() const {return offset_;}
  // Drive beside the reference by this much, in map coordinates. Used where
  // the map and with it the reference do not quite match the real obstacles.
  void setSidestep(Pose shift) {sidestep_ = shift;}
  Pose sidestep() const {return sidestep_;}
  // Highest linear and rotational speed, for example close to obstacles.
  void setLimit(Velocity limit) {limit_ = limit;}
  double progress() const {return s_;}
  size_t leg() const {return leg_;}

  double remaining() const
  {
    double left = 0;
    for (size_t i = leg_; i < path_->legs.size(); ++i) {
      left += path_->legs[i].length - (i == leg_ ? s_ : 0);
    }
    return left;
  }

  // Visit the rest of the route as visit(pose, travel) until it returns false.
  // Legs are sampled every 2 cm and turns in place about every 3 degrees.
  template<typename Visit>
  void ahead(Visit visit) const
  {
    double travel = 0;
    for (size_t i = leg_; i < path_->legs.size(); ++i) {
      const auto & leg = path_->legs[i];
      if (leg.direction) {
        const double from = i == leg_ ? s_ : 0;
        for (double s = from; s < leg.length; s += .02) {
          if (!visit(leg.pose(s), travel + s - from)) {return;}
        }
        travel += leg.length - from;
      } else if (i != leg_) {
        // How far the current turn has come is not known here.
        const int n = std::max(1, int(std::ceil(std::abs(leg.turn) / .05)));
        for (int j = 0; j < n; ++j) {
          const double yaw = leg.end.yaw - leg.turn * (n - j) / n;
          if (!visit(Pose{leg.end.x, leg.end.y, angle(yaw)}, travel)) {return;}
        }
      }
      if (!visit(leg.end, travel)) {return;}
    }
  }

  // Localization moved the robot from one map pose to another without any
  // motion. Hide the step from the steering and let it fade in.
  void correct(Pose before, Pose after)
  {
    offset_.x += before.x - after.x;
    offset_.y += before.y - after.y;
    offset_.yaw = angle(offset_.yaw + before.yaw - after.yaw);
    const double size = std::hypot(offset_.x, offset_.y);
    if (size > params_.max_correction) {
      offset_.x *= params_.max_correction / size;
      offset_.y *= params_.max_correction / size;
    }
    offset_.yaw = std::clamp(offset_.yaw, -.2, .2);
  }

  double deviation(Pose raw)
  {
    if (leg_ >= path_->legs.size()) {return fit::distance(raw, path_->goal);}
    const auto & leg = path_->legs[leg_];
    if (!leg.direction) {return fit::distance(raw, leg.end);}
    return fit::distance(raw, leg.pose(project(leg, raw)));
  }

  // raw: map pose expected when this command takes effect. speed_cap limits
  // the faster wheel. rest: the wheels have stopped.
  Output step(Pose raw, double dt, double speed_cap, bool rest)
  {
    const double fade = std::exp(-dt / params_.correction_time);
    offset_ = {std::lerp(-sidestep_.x, offset_.x, fade), std::lerp(-sidestep_.y, offset_.y, fade),
      offset_.yaw * fade};
    const Pose pose{raw.x + offset_.x, raw.y + offset_.y, raw.yaw + offset_.yaw};
    if (speed_cap <= 0) {return stop(dt);}
    for (size_t guard = 0; guard < path_->legs.size() + 2; ++guard) {
      if (leg_ >= path_->legs.size()) {return finish(raw, dt, speed_cap, rest);}
      const auto & leg = path_->legs[leg_];
      Output out;
      if (leg.direction) {
        if (!drive(leg, pose, dt, speed_cap, rest, out)) {return out;}
      } else if (leg.final) {
        // finish() measures the turn that is actually left.
      } else if (!turn(leg.end.yaw, leg.turn, pose, dt, speed_cap, rest, params_.max_rot_vel, out)) {
        return out;
      }
      ++leg_;
      s_ = 0;
      located_ = finishing_ = aligning_ = pivoting_ = false;
    }
    return stop(dt);
  }

  // Ramp down without losing the position along the path.
  Output stop(double dt)
  {
    Output out;
    out.phase = pivoting_ ? Phase::Pivot : Phase::Drive;
    out.remaining = remaining();
    out.cmd = last_ = ramp({}, dt, params_.brake_acceleration);
    return out;
  }

private:
  double project(const ref::Leg & leg, Pose pose) const
  {
    // A window along the path keeps loops and reversals in order.
    const double lo = std::max(0., s_ - (located_ ? .10 : 0.));
    const double hi = std::min(leg.length, s_ + (located_ ? .20 : .50));
    double best = s_, distance = INFINITY;
    for (size_t i = leg.index(lo); i < leg.pieces.size() && leg.pieces[i].s <= hi; ++i) {
      const auto & p = leg.pieces[i];
      const Pose a = p.start, b = p.motion.at(a);
      const double dx = b.x - a.x, dy = b.y - a.y, n = dx * dx + dy * dy;
      if (!n) {continue;}
      const double t = std::clamp(((pose.x - a.x) * dx + (pose.y - a.y) * dy) / n, 0., 1.);
      const double d = std::hypot(a.x + t * dx - pose.x, a.y + t * dy - pose.y);
      if (d < distance - 1e-9) {
        distance = d;
        best = p.s + t * std::abs(p.motion.travel);
      }
    }
    return std::clamp(best, lo, hi);
  }

  Velocity ramp(Velocity target, double dt, double acceleration) const
  {
    const double dv = target.v - last_.v, dw = target.w - last_.w;
    const double change = ref::wheelPeak(dv, dw, params_.wheel_distance);
    const double u = change > acceleration * dt ? acceleration * dt / change : 1;
    return {last_.v + u * dv, last_.w + u * dw};
  }

  // True once the leg is complete and the wheels have stopped.
  bool drive(const ref::Leg & leg, Pose pose, double dt, double speed_cap, bool rest, Output & out)
  {
    s_ = project(leg, pose);
    located_ = true;
    const Pose on = leg.pose(s_);
    const double flip = leg.direction < 0 ? fit::pi : 0;
    const double course = on.yaw + flip;
    out.lateral = (pose.y - on.y) * std::cos(course) - (pose.x - on.x) * std::sin(course);
    out.heading = angle(pose.yaw - on.yaw);
    out.remaining = remaining();
    const double end_course = leg.end.yaw + flip;
    // Signed distance to the end. Only the last centimetres use the tangent.
    double left = leg.length - s_;
    if (left < .02) {
      left = (leg.end.x - pose.x) * std::cos(end_course) +
        (leg.end.y - pose.y) * std::sin(end_course);
    }
    // While aligning, finishing_ belongs to the turn and not to this leg.
    if (!aligning_ && left < .001) {finishing_ = true;}
    if (!aligning_ && finishing_) {
      out.cmd = last_ = ramp({}, dt, params_.brake_acceleration);
      return rest && !last_.v && !last_.w;
    }
    // Large heading errors only occur at a standstill, for example after a
    // pause. Turn first, a rolling correction would leave the path.
    if (aligning_ || (rest && std::abs(out.heading) > params_.align_angle)) {
      aligning_ = true;
      if (!turn(on.yaw, 0, pose, dt, speed_cap, rest, params_.max_rot_vel, out)) {return false;}
      aligning_ = pivoting_ = false;
    }
    const double k = leg.curvature(s_);
    const double lateral = std::clamp(out.lateral, -params_.max_lateral_error,
      params_.max_lateral_error);
    // Steering sideways over the last centimetres would spoil the heading.
    const double fade = std::clamp(left / params_.feedback_fade_distance, 0., 1.);
    const double gain = 1 / params_.convergence_distance;
    const double feedback = std::clamp(-gain * gain * fade * lateral -
      2 * gain * std::sin(out.heading), -params_.max_feedback_curvature,
      params_.max_feedback_curvature);
    const double curvature = k * std::max(0., std::cos(out.heading)) /
      std::max(.5, 1 - k * lateral) + feedback;
    double v = std::min(leg.speed(s_), std::max(left, 0.) / dt);
    // The profile reaches zero only at the end. Keep moving until there.
    v = std::max(v, std::min(.01, left / dt));
    const double size = std::abs(curvature);
    v = std::min({v, limit_.v, speed_cap / (1 + size * params_.wheel_distance / 2)});
    if (size > 0) {
      v = std::min({v, std::min(params_.max_rot_vel, limit_.w) / size,
        std::sqrt(params_.max_centrifugal_accel / size)});
    }
    out.cmd = last_ = ramp({leg.direction * v, v * curvature}, dt,
      v < std::abs(last_.v) ? params_.brake_acceleration : params_.wheel_acceleration);
    return false;
  }

  bool turn(double target, double planned, Pose pose, double dt, double speed_cap, bool rest,
    double rate, Output & out)
  {
    if (!pivoting_) {
      pivoting_ = true;
      finishing_ = false;
      pivot_turn_ = planned;
    }
    double left = angle(target - pose.yaw);
    // Keep the planned direction of a half turn.
    if (std::abs(left) > 2 && left * pivot_turn_ < 0) {left += std::copysign(2 * fit::pi, pivot_turn_);}
    out.phase = Phase::Pivot;
    out.heading = -left;
    out.remaining = remaining();
    if (std::abs(left) < params_.pivot_tolerance) {finishing_ = true;}
    double w = 0;
    if (!finishing_) {
      w = std::min({rate, limit_.w, std::sqrt(2 * params_.rot_acceleration * std::abs(left)),
          std::abs(left) / dt, 2 * speed_cap / params_.wheel_distance});
      pivot_turn_ = left;
    }
    out.cmd = last_ = ramp({0, std::copysign(w, left)}, dt,
      w < std::abs(last_.w) ? params_.brake_acceleration : params_.wheel_acceleration);
    if (finishing_ && rest && !last_.v && !last_.w) {
      finishing_ = false;
      return true;
    }
    return false;
  }

  // Accept the position at rest and correct only the heading. Judge the
  // measured pose, not the one with a localization shift still fading in.
  Output finish(Pose raw, double dt, double speed_cap, bool rest)
  {
    Output out;
    const double left = angle(path_->goal.yaw - raw.yaw);
    out.heading = -left;
    out.remaining = 0;
    if (!ending_ && !rest) {
      out.cmd = last_ = ramp({}, dt, params_.brake_acceleration);
      return out;
    }
    ending_ = true;
    if (pivoting_ || std::abs(left) > params_.goal_yaw_tolerance) {
      if (!turn(path_->goal.yaw, 0, raw, dt, speed_cap, rest, params_.goal_approach_rot_vel, out)) {
        return out;
      }
      pivoting_ = false;
      if (std::abs(left) > params_.goal_yaw_tolerance) {return out;}
    }
    if (!rest) {return out;}
    out.phase = fit::distance(raw, path_->goal) <= params_.goal_xy_tolerance ?
      Phase::Done : Phase::Failed;
    return out;
  }
};

// A command of another publisher ends the goal. A stop right after the start
// may still belong to the action before it.
inline bool isTakeover(Velocity cmd, double goal_age)
{
  return cmd.v || cmd.w || goal_age > .5;
}

// Commands act after a delay. Replay the ones not yet visible in the pose.
class CommandHistory
{
  struct Entry {double time; Velocity cmd;};
  std::deque<Entry> entries_;

public:
  void add(double time, Velocity cmd)
  {
    entries_.push_back({time, cmd});
    while (entries_.size() > 2 && entries_[1].time < time - 1.) {entries_.pop_front();}
  }
  void clear() {entries_.clear();}

  // Motion commanded in [from, to], as seen by the wheels after the delay.
  Pose predict(Pose pose, double from, double to) const
  {
    for (size_t i = 0; i < entries_.size(); ++i) {
      const double a = std::max(from, entries_[i].time);
      const double b = i + 1 < entries_.size() ? std::min(to, entries_[i + 1].time) : to;
      if (b > a) {pose = arips_controller::predict(pose, entries_[i].cmd, b - a);}
    }
    return pose;
  }
};

// Ratio of real to encoder distance, measured on nearly straight stretches.
class WheelScale
{
  double scale_ = 1;
  std::optional<Pose> wheel_, fused_;
  size_t samples_ = 0;

public:
  static constexpr double low = .9, high = 1.2;
  explicit WheelScale(double initial = 1) : scale_(std::clamp(initial, low, high)) {}
  double value() const {return scale_;}
  size_t samples() const {return samples_;}
  void reset() {wheel_.reset(); fused_.reset();}

  // Both poses belong to the same instant and frames without jumps.
  void update(Pose wheel, Pose fused)
  {
    if (!wheel_) {
      wheel_ = wheel;
      fused_ = fused;
      return;
    }
    const auto forward = [](Pose a, Pose b) {
        const double yaw = a.yaw + angle(b.yaw - a.yaw) / 2;
        return (b.x - a.x) * std::cos(yaw) + (b.y - a.y) * std::sin(yaw);
      };
    const double turned = std::abs(angle(wheel.yaw - wheel_->yaw));
    const double travel = forward(*wheel_, wheel);
    if (turned > .15) {
      reset();
      return;
    }
    if (std::abs(travel) < .10) {return;}
    const double ratio = forward(*fused_, fused) / travel;
    if (ratio > .8 && ratio < 1.35) {
      scale_ = std::clamp(scale_ + .1 * (ratio - scale_), low, high);
      ++samples_;
    }
    reset();
  }
};
}  // namespace arips_controller
