#pragma once

#include <cstdio>
#include <iostream>
#include <mutex>
#include <string>
#include <sys/select.h>
#include <vector>
#include <deque>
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
  Keyboard()
  {
    tcgetattr( fileno( stdin ), &_oldSettings );
    _newSettings = _oldSettings;
    _oldSettings.c_lflag |= ( ICANON |  ECHO);
    _newSettings.c_lflag &= (~ICANON & ~ECHO);

    _startKey();

    _thread_running  = true;
    _readThread = std::thread([this] {
      while (_running) {
        _read();
      }
    });
  }

  ~Keyboard()
  {
    _thread_running = false;
    _pauseKey();
  }

  void update()
  {
    std::lock_guard<std::mutex> lock(_key_mutex);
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
    _running = false;
    _pauseKey();

    std::string stringtemp;
    std::cout << slogan << std::endl;// prompt
    std::getline(std::cin, stringtemp);

    // Restart reading keyboard value
    _startKey();
    _running = true;

    return stringtemp;
  }

  /**
   * flags; available after update()
   */
  bool on_pressed = false;
  bool on_released = false;

  private:
  bool _thread_running = false;
  bool _running = false;
  std::thread _readThread;

  void _read()
  {
    if(_running)
    {
      std::string key;
      FD_ZERO(&_fd_set);
      FD_SET( fileno(stdin), &_fd_set);

      _tv.tv_sec = 0;
      _tv.tv_usec = 80000;

      if(select(fileno(stdin)+1, &_fd_set, NULL, NULL, &_tv))
      {
        // Read the key value into _c
        char c = '\0';
        int res = read( fileno(stdin), &c, 1 );

        // Parser the key value
        if(res == 1 && c != '\033') {
          // This is a normal key
          key = c;
        }else if(res == 1){
          // This is a special key
          int m = read(fileno(stdin), &c, 1);
          if(m == 1 && c == '[')
          {
            m = read(fileno(stdin), &c, 1);
            switch (c)
            {
            case 'A': key = "up";    break;
            case 'B': key = "down";  break;
            case 'C': key = "right"; break;
            case 'D': key = "left";  break;
            default:  break;
            }
          }
        }
      }
      std::lock_guard<std::mutex> lock(_key_mutex);
      _key = key;
      // std::cout << "key: "<< key() << std::endl;
    }
  }

  /**
   * @brief Restore keyboard default settings.
   */
  void _pauseKey()
  {
    tcsetattr( fileno( stdin ), TCSANOW, &_oldSettings );
    _running = false;
  }

  /**
   * @brief Disable canonical mode and echoing of input characters.
   */
  void _startKey()
  {
    tcsetattr( fileno( stdin ), TCSANOW, &_newSettings );
    _running = true;
  }

  fd_set _fd_set;
  std::string _key, _last_key;
  mutable std::mutex _key_mutex;
  
  termios _oldSettings, _newSettings;
  timeval _tv;
};
