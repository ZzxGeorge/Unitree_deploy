#pragma once

#include "window_keys.h"
#include <array>
#include <atomic>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <string>
#include <sys/select.h>
#include <sys/socket.h>
#include <vector>
#include <termios.h>
#include <unistd.h>
#include <thread>


/**
 * @brief Maintain a keyboard reading thread.
 * And get the latest key value.
 */
class Keyboard
{
public:
  explicit Keyboard(bool local_sim = false)
  {
    if (local_sim) {
      const auto address = g1keys::endpoint();
      _window_fd = ::socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
      if (_window_fd < 0 ||
          ::bind(_window_fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) < 0) {
        std::perror("Cannot receive MuJoCo keys on 127.0.0.1:15152, using terminal/gamepad");
        if (_window_fd >= 0) ::close(_window_fd);
        _window_fd = -1;
      }
    }
    tcgetattr( fileno( stdin ), &_oldSettings );
    _newSettings = _oldSettings;
    _oldSettings.c_lflag |= ( ICANON |  ECHO);
    _newSettings.c_lflag &= (~ICANON & ~ECHO);

    _startKey();
  }

  ~Keyboard()
  {
    _pauseKey();
    if (_window_fd >= 0) ::close(_window_fd);
  }

  void update()
  {
    std::lock_guard<std::mutex> lock(_key_mutex);
    // Called by the FSM at 1 kHz, independent of the terminal's read timeout.
    // A paused/late controller must never replay a queue of old key presses.
    if (_window_fd >= 0) {
      g1keys::Snapshot packet;
      for (int i = 0; i < 64; ++i) {
        const auto size = ::recv(_window_fd, &packet, sizeof(packet), MSG_TRUNC);
        if (size < 0) break;
        if (size == sizeof(packet)) _window.receive(packet, g1keys::now_ms());
      }
    }
    if(_key != _last_key)
    {
      on_pressed = _key != "";
      on_released = _key == "";
    }
    else
    {
      on_pressed = false;
      on_released = false;
    }
    
    _last_key = _key;
  }

  std::uint32_t velocity_keys() const
  {
    std::lock_guard<std::mutex> lock(_key_mutex);
    const auto held = _window.active(g1keys::now_ms());
    if (held) return held;
    return _key.size() == 1 ? g1keys::bit(_key[0]) : 0;
  }

  // Keep terminal I/O out of the policy thread. Report after rate limiting.
  void remember_velocity(const std::vector<float>& command)
  {
    if (_window_fd < 0) return;
    std::lock_guard<std::mutex> lock(_key_mutex);
    const std::array<float, 3> next{command[0], command[1], command[2]};
    if (next != _command) {
      _command = next;
      _changed = true;
    }
  }

  void print_velocity()
  {
    std::array<float, 3> command;
    {
      std::lock_guard<std::mutex> lock(_key_mutex);
      if (!_changed) return;
      command = _command;
      _changed = false;
    }
    std::printf("Policy command vx=%+.2f vy=%+.2f wz=%+.2f\n", command[0], command[1], command[2]);
  }

  /**
   * @brief Get the current key value
   * 
   * @return std::string 
   */
  std::string key() const
  {
    std::lock_guard<std::mutex> lock(_key_mutex);
    return _key;
  };

  bool is_pressed(const std::string& key) const
  {
    std::lock_guard<std::mutex> lock(_key_mutex);
    return on_pressed && _last_key == key;
  }

  /**
   * @brief Get the String object from keyboard 
   * 
   * @param slogan Used to prompt the user for input
   * @return std::string 
   */
  std::string getString(std::string slogan)
  {
    // Stop reading keyboard value
    _pauseKey();

    std::string stringtemp;
    std::cout << slogan << std::endl;// prompt
    std::getline(std::cin, stringtemp);

    // Restart reading keyboard value
    _startKey();

    return stringtemp;
  }

  /**
   * flags; available after update()
   */
  bool on_pressed = false;
  bool on_released = false;

  private:
  int _window_fd = -1;
  g1keys::Snapshot _window;
  std::array<float, 3> _command{};
  bool _changed = false;
  std::atomic_bool _running{false};
  std::thread _readThread;

  // Bound every read, including the bytes following ESC, so pausing the
  // reader for a prompt or shutting it down never waits for another key.
  bool _byte(char& c)
  {
    fd_set readers;
    FD_ZERO(&readers);
    FD_SET(STDIN_FILENO, &readers);
    timeval timeout{0, 80000};
    if (select(STDIN_FILENO + 1, &readers, nullptr, nullptr, &timeout) <= 0) return false;
    const auto n = ::read(STDIN_FILENO, &c, 1);
    if (n == 0) _running = false;
    return n == 1;
  }

  void _read()
  {
    std::string key;
    char c;
    if (_byte(c)) {
      if (c != '\033') {
        key = c;
      } else if (_byte(c) && c == '[' && _byte(c)) {
        switch (c) {
          case 'A': key = "up"; break;
          case 'B': key = "down"; break;
          case 'C': key = "right"; break;
          case 'D': key = "left"; break;
        }
      }
    }
    std::lock_guard<std::mutex> lock(_key_mutex);
    _key = key;
  }

  /**
   * @brief Restore keyboard default settings.
   */
  void _pauseKey()
  {
    _running = false;
    if (_readThread.joinable()) _readThread.join();
    tcsetattr( fileno( stdin ), TCSANOW, &_oldSettings );
  }

  /**
   * @brief Disable canonical mode and echoing of input characters.
   */
  void _startKey()
  {
    tcsetattr( fileno( stdin ), TCSANOW, &_newSettings );
    _running = true;
    _readThread = std::thread([this] {
      while (_running) _read();
    });
  }

  std::string _key, _last_key;
  mutable std::mutex _key_mutex;
  
  termios _oldSettings{}, _newSettings{};
};
