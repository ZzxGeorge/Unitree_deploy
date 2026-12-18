#pragma once
#include <algorithm>
#include <cmath>

// Explicit PD torque and a unilateral speed guard. This does not reproduce
// PhysX ImplicitActuator's integration or hard joint velocity constraints.
inline double climb_limited_torque(double torque,double velocity,double effort_limit,double velocity_limit) {
    torque=std::clamp(torque,-effort_limit,effort_limit);
    if (std::abs(velocity)>=velocity_limit && torque*velocity>0.) return 0.;
    return torque;
}
