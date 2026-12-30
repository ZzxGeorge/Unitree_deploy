#include "isaaclab/devices/keyboard/velocity_keys.h"
#include <stdexcept>

int main() {
    const auto legacy = YAML::Load(R"(
        ranges: {lin_vel_x: [-0.5, 1.0], lin_vel_y: [-0.3, 0.3], ang_vel_z: [-1.5, 1.5]}
    )");
    const auto stage4 = YAML::Load(R"(
        ranges: {lin_vel_x: [-0.7, 1.2], lin_vel_y: [-0.7, 0.7], ang_vel_z: [-1.57, 1.57]}
        keyboard: {w: 0.8, s: -0.4, a: 0.2, d: -0.2, q: 0.5, e: -0.5}
    )");
    g1keys::Snapshot window, controller;
    auto expect = [&](float vx, float vy, float wz) {
        window.sent_ms += 20;
        controller.receive(window, window.sent_ms);
        if (g1keys::velocity(controller.active(window.sent_ms), stage4) != std::vector<float>{vx, vy, wz})
            throw std::runtime_error("Unexpected multi-key command");
    };
    window.change(g1keys::bit('W'), true);
    window.change(g1keys::bit('E'), true);
    for (int i = 0; i < 25; ++i) expect(.8f, 0, -.5f); // heartbeat, no key repeat
    window.change(g1keys::E, false);
    expect(.8f, 0, 0);
    window.change(g1keys::E, true);
    window.change(g1keys::W, false);
    expect(0, 0, -.5f);
    window.change(g1keys::E, false);
    expect(0, 0, 0);
    window.change(g1keys::W | g1keys::A | g1keys::Q, true);
    expect(.8f, .2f, .5f);
    if (g1keys::velocity(window.held, legacy) != std::vector<float>{1.f, .3f, 1.5f})
        throw std::runtime_error("Legacy limits changed");
    window.change(g1keys::S | g1keys::D | g1keys::E, true);
    expect(0, 0, 0); // unequal W/S speeds must cancel
    window.change(g1keys::W | g1keys::A | g1keys::Q, false);
    expect(-.4f, -.2f, -.5f);
    if (!controller.active(window.sent_ms + 149) || controller.active(window.sent_ms + 150))
        throw std::runtime_error("Lost heartbeat did not release controls at 150 ms");
    const auto stale = window;
    window.clear(); // same clear path as focus loss, Backspace and window close
    expect(0, 0, 0);
    controller.receive(stale, window.sent_ms);
    if (controller.active(window.sent_ms)) throw std::runtime_error("Replayed a pre-reset key");
    auto high = YAML::Clone(stage4);
    high["keyboard"]["w"] = 2.0;
    if (g1keys::velocity(g1keys::bit('w'), high)[0] != 1.2f)
        throw std::runtime_error("Configured keyboard speed exceeded training range");
}
