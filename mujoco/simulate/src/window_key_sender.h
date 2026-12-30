#pragma once

#include "isaaclab/devices/keyboard/window_keys.h"
#include <atomic>
#include <cstdio>
#include <mutex>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

// Send immediately on GLFW events and periodically while held or idle. The
// heartbeat does not depend on simulation speed, depth delivery or key repeat.
class WindowKeySender {
 public:
  WindowKeySender() {
    if (fd_ < 0) {
      std::perror("Cannot send MuJoCo keys to 127.0.0.1:15152");
      return;
    }
    heartbeat_ = std::thread([this] {
      while (running_) {
        {
          std::lock_guard<std::mutex> lock(mutex_);
          send_locked();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    });
  }

  ~WindowKeySender() {
    running_ = false;
    if (heartbeat_.joinable()) heartbeat_.join();
    clear();
    if (fd_ >= 0) ::close(fd_);
  }

  void change(std::uint32_t key, bool down) {
    std::lock_guard<std::mutex> lock(mutex_);
    state_.change(key, down);
    send_locked();
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    state_.clear();
    send_locked();
  }

 private:
  void send_locked() {
    if (fd_ < 0) return;
    state_.sent_ms = g1keys::now_ms();
    ::sendto(fd_, &state_, sizeof(state_), 0, reinterpret_cast<const sockaddr*>(&dest_), sizeof(dest_));
  }

  const int fd_ = ::socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  const sockaddr_in dest_ = g1keys::endpoint();
  std::mutex mutex_;
  g1keys::Snapshot state_;
  std::atomic_bool running_{true};
  std::thread heartbeat_;
};
