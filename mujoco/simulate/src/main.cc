// Copyright 2021 DeepMind Technologies Limited
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// !!! hack code: make glfw_adapter.window_ public
#define private public
#include "glfw_adapter.h"
#undef private

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <thread>

#include <mujoco/mujoco.h>
#include "simulate.h"
#include "array_safety.h"
#include "unitree_sdk2_bridge.h"
#include "climb_depth_publisher.h"
#include "climb_model_validation.h"
#include "window_key_sender.h"
#include "param.h"

#define MUJOCO_PLUGIN_DIR "mujoco_plugin"
#define NUM_MOTOR_IDL_GO 20

extern "C"
{
#if defined(_WIN32) || defined(__CYGWIN__)
#include <windows.h>
#else
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#include <sys/errno.h>
#include <unistd.h>
#endif
}

class ElasticBand
{
public:
  ElasticBand(){};
  void Advance(std::vector<double> x, std::vector<double> dx)
  {
    std::vector<double> delta_x = {0.0, 0.0, 0.0};
    delta_x[0] = point_[0] - x[0];
    delta_x[1] = point_[1] - x[1];
    delta_x[2] = point_[2] - x[2];
    double distance = sqrt(delta_x[0] * delta_x[0] + delta_x[1] * delta_x[1] + delta_x[2] * delta_x[2]);

    std::vector<double> direction = {0.0, 0.0, 0.0};
    direction[0] = delta_x[0] / distance;
    direction[1] = delta_x[1] / distance;
    direction[2] = delta_x[2] / distance;

    double v = dx[0] * direction[0] + dx[1] * direction[1] + dx[2] * direction[2];

    f_[0] = (stiffness_ * (distance - length_) - damping_ * v) * direction[0];
    f_[1] = (stiffness_ * (distance - length_) - damping_ * v) * direction[1];
    f_[2] = (stiffness_ * (distance - length_) - damping_ * v) * direction[2];
  }


  double stiffness_ = 200;
  double damping_ = 100;
  std::vector<double> point_ = {0, 0, 3};
  double length_ = 0.0;
  bool enable_ = true;
  std::vector<double> f_ = {0, 0, 0};
};
inline ElasticBand elastic_band;
std::atomic<bool> reset_robot_requested{false};
static std::unique_ptr<WindowKeySender> window_keys;


namespace
{
  namespace mj = ::mujoco;
  namespace mju = ::mujoco::sample_util;

  // constants
  const double syncMisalign = 0.1;       // maximum mis-alignment before re-sync (simulation seconds)
  const double simRefreshFraction = 0.7; // fraction of refresh available for simulation
  const int kErrorLength = 1024;         // load error string length

  // model and data
  mjModel *m = nullptr;
  mjData *d = nullptr;

  // control noise variables
  mjtNum *ctrlnoise = nullptr;

  using Seconds = std::chrono::duration<double>;

  //---------------------------------------- plugin handling -----------------------------------------

  // return the path to the directory containing the current executable
  // used to determine the location of auto-loaded plugin libraries
  std::string getExecutableDir()
  {
#if defined(_WIN32) || defined(__CYGWIN__)
    constexpr char kPathSep = '\\';
    std::string realpath = [&]() -> std::string
    {
      std::unique_ptr<char[]> realpath(nullptr);
      DWORD buf_size = 128;
      bool success = false;
      while (!success)
      {
        realpath.reset(new (std::nothrow) char[buf_size]);
        if (!realpath)
        {
          std::cerr << "cannot allocate memory to store executable path\n";
          return "";
        }

        DWORD written = GetModuleFileNameA(nullptr, realpath.get(), buf_size);
        if (written < buf_size)
        {
          success = true;
        }
        else if (written == buf_size)
        {
          // realpath is too small, grow and retry
          buf_size *= 2;
        }
        else
        {
          std::cerr << "failed to retrieve executable path: " << GetLastError() << "\n";
          return "";
        }
      }
      return realpath.get();
    }();
#else
    constexpr char kPathSep = '/';
#if defined(__APPLE__)
    std::unique_ptr<char[]> buf(nullptr);
    {
      std::uint32_t buf_size = 0;
      _NSGetExecutablePath(nullptr, &buf_size);
      buf.reset(new char[buf_size]);
      if (!buf)
      {
        std::cerr << "cannot allocate memory to store executable path\n";
        return "";
      }
      if (_NSGetExecutablePath(buf.get(), &buf_size))
      {
        std::cerr << "unexpected error from _NSGetExecutablePath\n";
      }
    }
    const char *path = buf.get();
#else
    const char *path = "/proc/self/exe";
#endif
    std::string realpath = [&]() -> std::string
    {
      std::unique_ptr<char[]> realpath(nullptr);
      std::uint32_t buf_size = 128;
      bool success = false;
      while (!success)
      {
        realpath.reset(new (std::nothrow) char[buf_size]);
        if (!realpath)
        {
          std::cerr << "cannot allocate memory to store executable path\n";
          return "";
        }

        std::size_t written = readlink(path, realpath.get(), buf_size);
        if (written < buf_size)
        {
          realpath.get()[written] = '\0';
          success = true;
        }
        else if (written == -1)
        {
          if (errno == EINVAL)
          {
            // path is already not a symlink, just use it
            return path;
          }

          std::cerr << "error while resolving executable path: " << strerror(errno) << '\n';
          return "";
        }
        else
        {
          // realpath is too small, grow and retry
          buf_size *= 2;
        }
      }
      return realpath.get();
    }();
#endif

    if (realpath.empty())
    {
      return "";
    }

    for (std::size_t i = realpath.size() - 1; i > 0; --i)
    {
      if (realpath.c_str()[i] == kPathSep)
      {
        return realpath.substr(0, i);
      }
    }

    // don't scan through the entire file system's root
    return "";
  }

  // scan for libraries in the plugin directory to load additional plugins
  void scanPluginLibraries()
  {
    // check and print plugins that are linked directly into the executable
    int nplugin = mjp_pluginCount();
    if (nplugin)
    {
      std::printf("Built-in plugins:\n");
      for (int i = 0; i < nplugin; ++i)
      {
        std::printf("    %s\n", mjp_getPluginAtSlot(i)->name);
      }
    }

    // define platform-specific strings
#if defined(_WIN32) || defined(__CYGWIN__)
    const std::string sep = "\\";
#else
    const std::string sep = "/";
#endif

    // try to open the ${EXECDIR}/plugin directory
    // ${EXECDIR} is the directory containing the simulate binary itself
    const std::string executable_dir = getExecutableDir();
    if (executable_dir.empty())
    {
      return;
    }

    const std::string plugin_dir = getExecutableDir() + sep + MUJOCO_PLUGIN_DIR;
    mj_loadAllPluginLibraries(
        plugin_dir.c_str(), +[](const char *filename, int first, int count)
                            {
        std::printf("Plugins registered by library '%s':\n", filename);
        for (int i = first; i < first + count; ++i) {
          std::printf("    %s\n", mjp_getPluginAtSlot(i)->name);
        } });
  }

  //------------------------------------------- simulation -------------------------------------------

  void PrepareClimbCamera(mjModel* model)
  {
    const auto& cfg=param::config;
    if (!cfg.depth_deploy.IsMap()) return;
    validate_climb_model(model, cfg.depth_deploy);
    if (cfg.obs_noise.empty()) return;
    const int id=mj_name2id(model,mjOBJ_CAMERA,"climb_depth");
    if (id<0) throw std::runtime_error("Missing climb_depth camera");
    climb::MountOffset offset;
    if (cfg.depth_seed)
      offset=climb::randomize_mount(model,id,cfg.sensor_settings["mount"],*cfg.noise_seed);
    const auto* xyz=model->cam_pos+3*id;
    const auto* q=model->cam_quat+4*id;
    std::cout << "Observation noise=" << cfg.obs_noise << " seed=" << *cfg.noise_seed
              << " | camera delta_xyz_m=" << offset.xyz[0] << "," << offset.xyz[1] << "," << offset.xyz[2]
              << " delta_rpy_deg=" << offset.rpy_deg[0] << "," << offset.rpy_deg[1] << "," << offset.rpy_deg[2]
              << " | torso xyz_m=" << xyz[0] << "," << xyz[1] << "," << xyz[2]
              << " quat_wxyz=" << q[0] << "," << q[1] << "," << q[2] << "," << q[3] << std::endl;
    if (cfg.depth_seed)
      std::cout << "Depth DR 30 Hz, 0.3-3 m, taps [12,6,2,0] at 50 Hz\n"
                << cfg.sensor_settings["depth"] << "\nMount limits\n" << cfg.sensor_settings["mount"] << std::endl;
    if (cfg.obs_noise=="full" || cfg.obs_noise=="proprio")
      std::cout << "Proprio half-ranges\n" << cfg.sensor_settings["proprio"] << std::endl;
  }

  mjModel *LoadModel(const char *file, mj::Simulate &sim)
  {
    // this copy is needed so that the mju::strlen call below compiles
    char filename[mj::Simulate::kMaxFilenameLength];
    mju::strcpy_arr(filename, file);

    // make sure filename is not empty
    if (!filename[0])
    {
      return nullptr;
    }

    // load and compile
    char loadError[kErrorLength] = "";
    mjModel *mnew = 0;
    if (mju::strlen_arr(filename) > 4 &&
        !std::strncmp(filename + mju::strlen_arr(filename) - 4, ".mjb",
                      mju::sizeof_arr(filename) - mju::strlen_arr(filename) + 4))
    {
      mnew = mj_loadModel(filename, nullptr);
      if (!mnew)
      {
        mju::strcpy_arr(loadError, "could not load binary model");
      }
    }
    else
    {
      mnew = mj_loadXML(filename, nullptr, loadError, kErrorLength);
      // remove trailing newline character from loadError
      if (loadError[0])
      {
        int error_length = mju::strlen_arr(loadError);
        if (loadError[error_length - 1] == '\n')
        {
          loadError[error_length - 1] = '\0';
        }
      }
    }

    mju::strcpy_arr(sim.load_error, loadError);

    if (!mnew)
    {
      std::printf("%s\n", loadError);
      return nullptr;
    }

    // compiler warning: print and pause
    if (loadError[0])
    {
      // mj_forward() below will print the warning message
      std::printf("Model compiled, but simulation warning (paused):\n  %s\n", loadError);
      sim.run = 0;
    }

    PrepareClimbCamera(mnew);
    return mnew;
  }

  void ResetRobot(mjModel* model, mjData* data)
  {
    if (window_keys) window_keys->clear();
    const int home = (param::config.robot == "g1" ||
                      mj_name2id(model, mjOBJ_CAMERA, "climb_depth") >= 0)
        ? mj_name2id(model, mjOBJ_KEY, "home") : -1;
    if (home >= 0)
      mj_resetDataKeyframe(model, data, home);
    else
      mj_resetData(model, data);
    mj_forward(model, data);
  }

  std::unique_ptr<ClimbDepthPublisher> MakeDepthPublisher(const mjModel* model, bool check_only=false)
  {
    if (!model) return nullptr;
    if (param::config.robot_scene.filename()=="scene_climb_v2.xml" && !param::config.depth_deploy.IsMap())
      throw std::runtime_error("scene_climb_v2.xml requires --depth-config <policy>/params/deploy.yaml");
    if (param::config.robot_scene.filename().string().find("scene_climb_stage4a")==0 && !param::config.stage4a)
      throw std::runtime_error("Stage 4A scenes require the Stage 4A --depth-config <policy>/params/deploy.yaml");
    if (mj_name2id(model, mjOBJ_CAMERA, "climb_depth") < 0) {
      if (param::config.require_depth || param::config.depth_deploy.IsMap())
        throw std::runtime_error("--require-depth or --depth-config requires a scene with a climb_depth camera");
      return nullptr;
    }
    YAML::Node settings;
    if (param::config.depth_deploy.IsMap()) {
      const auto camera=param::config.depth_deploy["depth_camera"];
      settings=param::config.noise_seed && param::config.depth_seed
          ? climb::randomized_camera(camera,param::config.sensor_settings["depth"]) : camera;
      if (!settings.IsMap() || settings["projection"].as<std::string>("")!="training_proxy_remap")
        throw std::runtime_error("--depth-config requires depth_camera.projection=training_proxy_remap");
    }
    const auto seed=param::config.depth_seed;
    const bool train=param::config.depth_mode=="train";
    auto publisher=std::make_unique<ClimbDepthPublisher>(model,"127.0.0.1",15151,settings,
        param::config.depth_delay_ms*.001,check_only,seed,train,!param::config.obs_noise.empty());
    if (!check_only)
      std::cout << "Publishing climb depth to 127.0.0.1:15151" << std::endl;
    std::cout << "Depth mode = " << param::config.depth_mode << " | noise=" << (seed?"on":"off") << std::endl;
    if (train) {
      const auto dr=settings["depth_dr"];
      std::cout << "Depth train: seed=" << *seed << " phase_ms=" << 1000*publisher->phase()
                << " base_delay_ms=" << 1000*publisher->base_delay()
                << " jitter_ms=+/-" << 1000*settings["delay_jitter_s"].as<double>()
                << " frame_drop=" << settings["frame_drop_prob"]
                << " noise_std_m=" << settings["noise_std_m"]
                << " pixel_drop=" << settings["dropout_prob"] << std::endl;
      if (dr && dr["enabled"].as<bool>())
        std::cout << "Depth train: far_noise_std_m=" << dr["far_noise_std_m"]
                  << " edge_drop=" << dr["edge_dropout_prob"] << " patch_drop=" << dr["patch_dropout_prob"]
                  << " blur=" << dr["blur_prob"] << " OOD=" << dr["ood_frame_prob"] << std::endl;
    } else if (seed) {
      std::cout << "Depth validation delay = " << param::config.depth_delay_ms
                << " ms; no jitter, no frame drops; seed=" << *seed
                << " noise_std_m=" << settings["noise_std_m"]
                << " pixel_drop=" << settings["dropout_prob"] << std::endl;
    } else {
      std::cout << "Depth validation delay = " << param::config.depth_delay_ms
                << " ms; no image noise, no jitter, no frame drops" << std::endl;
    }
    return publisher;
  }

  void CheckScene(const std::filesystem::path& path)
  {
    char error[kErrorLength]{};
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model(
        path.extension()==".mjb" ? mj_loadModel(path.c_str(), nullptr)
                                : mj_loadXML(path.c_str(), nullptr, error, sizeof(error)),
        &mj_deleteModel);
    if (!model)
      throw std::runtime_error("Unable to load " + path.string() + ": " + error);
    if (error[0])
      std::cerr << "MuJoCo compiler warning: " << error << '\n';
    PrepareClimbCamera(model.get());
    std::unique_ptr<mjData, decltype(&mj_deleteData)> data(mj_makeData(model.get()), &mj_deleteData);
    if (!data)
      throw std::runtime_error("Unable to allocate MuJoCo data");
    ResetRobot(model.get(),data.get());
    auto depth=MakeDepthPublisher(model.get(),true);
    if (depth) {
      // Exercise the runtime delivery path without creating a UDP socket.
      if (!depth->maybe_publish(data.get())) throw std::runtime_error("Missing reset image");
      const auto& frame=depth->pixels();
      if (param::config.depth_seed) {
        const auto start=data->time;
        int delivered=1;
        for (int i=1; i*model->opt.timestep<=1.+1e-9; ++i) {
          data->time=start+i*model->opt.timestep;
          if (depth->maybe_publish(data.get())) ++delivered;
          if (!std::all_of(frame.begin(),frame.end(),[](float z){return z>=.3f && z<=3.f;}))
            throw std::runtime_error("Randomized depth out of range");
        }
        std::cout << "Depth check: " << param::config.depth_mode
                  << " 48x32, static pose for 1 s including reset, captures="
                  << depth->captures() << " dropped=" << depth->drops() << " delivered=" << delivered << '\n';
      } else {
        const auto valid=std::count_if(frame.begin(),frame.end(),[](float z) {
          return std::isfinite(z) && z>=.3f && z<=3.f;
        });
        std::cout << "Depth check: 48x32, " << valid << "/" << frame.size()
                  << " pixels in [0.3, 3.0] m at reset\n";
      }
    }
    std::cout << "Scene check passed: " << path.string() << ", motors=" << model->nu
              << ", timestep=" << model->opt.timestep << " s (no GUI, DDS or UDP)\n";
  }

  // simulate in background thread (while rendering in main thread)
  void PhysicsLoop(mj::Simulate &sim)
  {
    // cpu-sim syncronization point
    std::chrono::time_point<mj::Simulate::Clock> syncCPU;
    mjtNum syncSim = 0;
    mj::Simulate::Clock::time_point last_depth_overrun_log;
    auto depth_publisher = MakeDepthPublisher(m);
    const bool sim_clock_control = param::config.depth_deploy.IsMap() &&
        param::config.depth_deploy["sim2sim"] &&
        param::config.depth_deploy["sim2sim"]["use_sim_time"].as<bool>(false);
    bool preview_pending = depth_publisher && depth_publisher->maybe_publish(d);
    const auto refresh_preview = [&] {
      if (depth_publisher && depth_publisher->poll_preview()) preview_pending=true;
      if (!depth_publisher || !preview_pending || sim.newimagerequest.load()!=0) return;
      // Show the controller-confirmed frame when available.
      sim.user_images_new_.clear();
      sim.user_images_new_.emplace_back(mjrRect{350,20,288,192},depth_publisher->preview());
      sim.newimagerequest.store(1);
      preview_pending = false;
      if (sim.newtextrequest.load() == 0) {
        sim.user_texts_new_.clear();
        const std::string title = param::config.depth_deploy.IsMap()
            ? "Policy depth 48 x 32 | 30 Hz | proxy remap" : "Policy depth 48 x 32 | 25 Hz";
        const auto label=param::config.obs_noise.empty()
            ? param::config.depth_mode + (param::config.depth_seed?" | noise on":" | noise off")
            : "obs-noise " + param::config.obs_noise + (depth_publisher->has_policy_preview()?" | ONNX":" | delivered");
        sim.user_texts_new_.emplace_back(mjFONT_NORMAL, mjGRID_TOPRIGHT, title + " | " + label,
            "0.3 m white / 3.0 m or invalid black");
        sim.newtextrequest.store(1);
      }
    };
    // Log the solver's actual coefficient once per platform/body pair. The
    // material value alone does not reflect MuJoCo's contact mixing rules.
    std::set<std::pair<int,int>> reported_contacts;
    const auto step = [&] {
      mj_step(m, d);
      if (param::config.stage4a) {
        for (int i=0; i<d->ncon; ++i) {
          const auto& contact=d->contact[i];
          if (contact.efc_address<0 || contact.geom[0]<0 || contact.geom[1]<0) continue;
          const int side=m->geom_bodyid[contact.geom[0]]==0 ? 0 : 1;
          const int box=contact.geom[side], body=m->geom_bodyid[contact.geom[1-side]];
          if (m->geom_bodyid[box]!=0 || m->geom_group[box]!=2 || m->geom_type[box]!=mjGEOM_BOX ||
              !reported_contacts.emplace(box,body).second) continue;
          const char* name=mj_id2name(m,mjOBJ_GEOM,box);
          const char* link=mj_id2name(m,mjOBJ_BODY,body);
          std::cout << "Course contact: " << (name?name:"box") << " / " << (link?link:"link")
                    << " configured_mu=" << m->geom_friction[3*box]
                    << " friction[0]=" << contact.friction[0] << std::endl;
        }
      }
      if (depth_publisher) {
        // Refresh q/dq/IMU at the post-step timestamp. This is a physics
        // update; depth rays are still generated only on capture deadlines.
        mj_forward(m, d);
        if (depth_publisher->maybe_publish(d)) preview_pending=true;
        refresh_preview();
      }
    };

    // ChannelFactory::Instance()->Init(0);
    // UnitreeDds ud(d);

    // run until asked to exit
    while (!sim.exitrequest.load())
    {
      // SDK2 retains the initial model/data pointers throughout the run.
      if (param::config.stage4a) {
        const bool drop=sim.droploadrequest.exchange(false);
        const int reload=sim.uiloadrequest.exchange(0);
        if (drop || reload) std::cerr << "Restart Stage 4A to load a new course. R resets this one.\n";
      }
      if (!param::config.stage4a && sim.droploadrequest.load())
      {
        sim.LoadMessage(sim.dropfilename);
        mjModel *mnew = LoadModel(sim.dropfilename, sim);
        sim.droploadrequest.store(false);

        mjData *dnew = nullptr;
        if (mnew)
          dnew = mj_makeData(mnew);
        if (dnew)
        {
          ResetRobot(mnew, dnew);
          sim.Load(mnew, dnew, sim.dropfilename);
          depth_publisher.reset();

          mj_deleteData(d);
          mj_deleteModel(m);

          m = mnew;
          d = dnew;
          depth_publisher = MakeDepthPublisher(m);
          preview_pending = depth_publisher && depth_publisher->maybe_publish(d);

          // allocate ctrlnoise
          free(ctrlnoise);
          ctrlnoise = (mjtNum *)malloc(sizeof(mjtNum) * m->nu);
          mju_zero(ctrlnoise, m->nu);
        }
        else
        {
          sim.LoadMessageClear();
        }
      }

      if (!param::config.stage4a && sim.uiloadrequest.load())
      {
        sim.uiloadrequest.fetch_sub(1);
        sim.LoadMessage(sim.filename);
        mjModel *mnew = LoadModel(sim.filename, sim);
        mjData *dnew = nullptr;
        if (mnew)
          dnew = mj_makeData(mnew);
        if (dnew)
        {
          ResetRobot(mnew, dnew);
          sim.Load(mnew, dnew, sim.filename);
          depth_publisher.reset();

          mj_deleteData(d);
          mj_deleteModel(m);

          m = mnew;
          d = dnew;
          depth_publisher = MakeDepthPublisher(m);
          preview_pending = depth_publisher && depth_publisher->maybe_publish(d);

          // allocate ctrlnoise
          free(ctrlnoise);
          ctrlnoise = static_cast<mjtNum *>(malloc(sizeof(mjtNum) * m->nu));
          mju_zero(ctrlnoise, m->nu);
        }
        else
        {
          sim.LoadMessageClear();
        }
      }

      // sleep for 1 ms or yield, to let main thread run
      //  yield results in busy wait - which has better timing but kills battery life
      if (sim.run && sim.busywait)
      {
        std::this_thread::yield();
      }
      else
      {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }

      {
        // lock the sim mutex
        const std::unique_lock<std::recursive_mutex> lock(sim.mtx);
        if (m && d && reset_robot_requested.exchange(false)) {
          ResetRobot(m, d);
          reported_contacts.clear();
          if (depth_publisher) {
            depth_publisher->reset();
            preview_pending=depth_publisher->maybe_publish(d);
            if (param::config.depth_mode=="train")
              std::cout << "Depth train: reset base_delay_ms=" << 1000*depth_publisher->base_delay() << std::endl;
          }
        }
        refresh_preview();

        // run only if model is present
        if (m)
        {
          // running
          if (sim.run)
          {
            bool stepped = false;

            // record cpu time at start of iteration
            const auto startCPU = mj::Simulate::Clock::now();

            // elapsed CPU and simulation time since last sync
            const auto elapsedCPU = startCPU - syncCPU;
            double elapsedSim = d->time - syncSim;

            // inject noise
            if (sim.ctrl_noise_std)
            {
              // convert rate and scale to discrete time (Ornstein–Uhlenbeck)
              mjtNum rate = mju_exp(-m->opt.timestep / mju_max(sim.ctrl_noise_rate, mjMINVAL));
              mjtNum scale = sim.ctrl_noise_std * mju_sqrt(1 - rate * rate);

              for (int i = 0; i < m->nu; i++)
              {
                // update noise
                ctrlnoise[i] = rate * ctrlnoise[i] + scale * mju_standardNormal(nullptr);

                // apply noise
                d->ctrl[i] = ctrlnoise[i];
              }
            }

            // requested slow-down factor
            double slowdown = 100 / sim.percentRealTime[sim.real_time_index];

            // misalignment condition: distance from target sim time is bigger than syncmisalign
            bool misaligned =
                mju_abs(Seconds(elapsedCPU).count() / slowdown - elapsedSim) > syncMisalign;
            // Depth/SDK control uses simulation timestamps. After a host stall,
            // discard wall-clock lag rather than burst through several control
            // slots while holding the mutex needed by the SDK bridge.
            const double depth_lag = Seconds(elapsedCPU).count() / slowdown - elapsedSim;
            const bool depth_overrun = sim_clock_control && depth_publisher &&
                depth_lag > 2 * m->opt.timestep;

            // out-of-sync (for any reason): reset sync times, step
            if (elapsedSim < 0 || elapsedCPU.count() < 0 || syncCPU.time_since_epoch().count() == 0 ||
                misaligned || sim.speed_changed || depth_overrun)
            {
              if (depth_overrun && syncCPU.time_since_epoch().count() != 0 &&
                  !sim.speed_changed && startCPU - last_depth_overrun_log > Seconds(1)) {
                std::cerr << "Climb simulation pacing: host lag " << depth_lag * 1000
                          << " ms; resynchronizing without catch-up burst" << std::endl;
                last_depth_overrun_log = startCPU;
              }
              // re-sync
              syncCPU = startCPU;
              syncSim = d->time;
              sim.speed_changed = false;

              // run single step, let next iteration deal with timing
              step();
              stepped = true;
            }

            // in-sync: step until ahead of cpu
            else
            {
              bool measured = false;
              mjtNum prevSim = d->time;

              double refreshTime = simRefreshFraction / sim.refresh_rate;

              // step while sim lags behind cpu and within refreshTime
              while (Seconds((d->time - syncSim) * slowdown) < mj::Simulate::Clock::now() - syncCPU &&
                     mj::Simulate::Clock::now() - startCPU < Seconds(refreshTime))
              {
                // measure slowdown before first step
                if (!measured && elapsedSim)
                {
                  sim.measured_slowdown =
                      std::chrono::duration<double>(elapsedCPU).count() / elapsedSim;
                  measured = true;
                }

                // elastic band on base link
                if (!depth_publisher && param::config.enable_elastic_band == 1)
                {
                  if (elastic_band.enable_)
                  {
                    std::vector<double> x = {d->qpos[0], d->qpos[1], d->qpos[2]};
                    std::vector<double> dx = {d->qvel[0], d->qvel[1], d->qvel[2]};

                    elastic_band.Advance(x, dx);

                    d->xfrc_applied[param::config.band_attached_link] = elastic_band.f_[0];
                    d->xfrc_applied[param::config.band_attached_link + 1] = elastic_band.f_[1];
                    d->xfrc_applied[param::config.band_attached_link + 2] = elastic_band.f_[2];
                  }
                }

                // call mj_step
                step();
                stepped = true;
                // Release sim.mtx between depth-scene physics steps so the
                // bridge can update PD and publish q/dq/IMU plus its timestamp.
                if (sim_clock_control && depth_publisher) break;

                // break if reset
                if (d->time < prevSim)
                {
                  break;
                }
              }
            }

            // save current state to history buffer
            if (stepped)
            {
              sim.AddToHistory();
            }
          }

          // paused
          else
          {
            // run mj_forward, to update rendering and joint sliders
            mj_forward(m, d);
            sim.speed_changed = true;
          }
        }
      } // release std::lock_guard<std::mutex>
    }
  }
} // namespace

//-------------------------------------- physics_thread --------------------------------------------

void PhysicsThread(mj::Simulate *sim, const char *filename)
{
  // request loadmodel if file given (otherwise drag-and-drop)
  if (filename != nullptr)
  {
    sim->LoadMessage(filename);
    m = LoadModel(filename, *sim);
    mjData* initial_data = m ? mj_makeData(m) : nullptr;
    if (initial_data)
    {
      ResetRobot(m, initial_data);
      sim->Load(m, initial_data, filename);
      {
        const std::lock_guard<std::recursive_mutex> lock(sim->mtx);
        d = initial_data;
        if (param::config.stage4a && !param::config.free_camera) {
          sim->cam.type = mjCAMERA_TRACKING;
          sim->cam.fixedcamid = -1;
          sim->cam.trackbodyid = mj_name2id(m, mjOBJ_BODY, "pelvis");
          sim->cam.distance = 3.8;
          sim->cam.azimuth = 25.;
          sim->cam.elevation = -20.;
        }
      }

      // allocate ctrlnoise
      free(ctrlnoise);
      ctrlnoise = static_cast<mjtNum *>(malloc(sizeof(mjtNum) * m->nu));
      mju_zero(ctrlnoise, m->nu);
    }
    else
    {
      sim->LoadMessageClear();
    }
  }

  if (!sim->exitrequest.load()) PhysicsLoop(*sim);
}

void UnitreeSdk2BridgeThread(mj::Simulate *sim)
{
  // Wait for mujoco data
  while (!sim->exitrequest.load())
  {
    {
      const std::lock_guard<std::recursive_mutex> lock(sim->mtx);
      if (d) break;
    }
    usleep(500000);
  }
  if (sim->exitrequest.load()) return;
  std::cout << "Mujoco data is prepared" << std::endl;

  unitree::robot::ChannelFactory::Instance()->Init(param::config.domain_id, param::config.interface);


  int body_id = mj_name2id(m, mjOBJ_BODY, "torso_link");
  if (body_id < 0) {
    body_id = mj_name2id(m, mjOBJ_BODY, "base_link");
  }
  param::config.band_attached_link = 6 * body_id;
  
  std::unique_ptr<UnitreeSDK2BridgeBase> interface = nullptr;
  if (m->nu > NUM_MOTOR_IDL_GO) {
    interface = std::make_unique<G1Bridge>(m, d);
  } else {
    interface = std::make_unique<Go2Bridge>(m, d);
  }
  interface->set_physics_mutex(&sim->mtx);
  interface->start();

  while (!sim->exitrequest.load())
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  interface->stop();
}
//------------------------------------------ main --------------------------------------------------

// machinery for replacing command line error by a macOS dialog box when running under Rosetta
#if defined(__APPLE__) && defined(__AVX__)
extern void DisplayErrorDialogBox(const char *title, const char *msg);
static const char *rosetta_error_msg = nullptr;
__attribute__((used, visibility("default"))) extern "C" void _mj_rosettaError(const char *msg)
{
  rosetta_error_msg = msg;
}
#endif

// Preserve the adapter's shortcuts outside the G1 controls.
static GLFWkeyfun adapter_key_cb = nullptr;
static GLFWwindowfocusfun adapter_focus_cb = nullptr;
static GLFWwindowclosefun adapter_close_cb = nullptr;

void user_focus_cb(GLFWwindow* window, int focused) {
  if (!focused && window_keys) window_keys->clear();
  if (adapter_focus_cb) adapter_focus_cb(window, focused);
}

void user_close_cb(GLFWwindow* window) {
  if (window_keys) window_keys->clear();
  if (adapter_close_cb) adapter_close_cb(window);
}

void user_key_cb(GLFWwindow* window, int key, int scancode, int act, int mods) {
  // Reset once per R press. Keep Space with MuJoCo and suppress its native
  // Backspace reset, which would bypass the keyboard and depth history reset.
  if (key == GLFW_KEY_BACKSPACE) return;
  if (key == GLFW_KEY_R && !(mods & (GLFW_MOD_CONTROL | GLFW_MOD_ALT | GLFW_MOD_SUPER))) {
    if (act == GLFW_PRESS) {
      if (window_keys) window_keys->clear();
      reset_robot_requested.store(true);
    }
    return;
  }
  if (window_keys && g1keys::bit(key)) {
    // Always release, even if a shortcut modifier was pressed after the key.
    if (act == GLFW_RELEASE) window_keys->change(g1keys::bit(key), false);
    if (mods & (GLFW_MOD_CONTROL | GLFW_MOD_ALT | GLFW_MOD_SUPER)) {
      if (adapter_key_cb) adapter_key_cb(window, key, scancode, act, mods);
    } else if (act == GLFW_PRESS) {
      // GLFW_REPEAT cannot re-arm a held key after reset or focus loss.
      window_keys->change(g1keys::bit(key), true);
    }
    return;
  }
  if (act==GLFW_PRESS)
  {
    if(param::config.enable_elastic_band == 1) {
      if (key==GLFW_KEY_9) {
        elastic_band.enable_ = !elastic_band.enable_;
        return;
      } else if (key==GLFW_KEY_7 || key==GLFW_KEY_UP) {
        elastic_band.length_ -= 0.1;
        return;
      } else if (key==GLFW_KEY_8 || key==GLFW_KEY_DOWN) {
        elastic_band.length_ += 0.1;
        return;
      }
    }
  }
  if (adapter_key_cb) adapter_key_cb(window, key, scancode, act, mods);
}

// run event loop
int main(int argc, char **argv)
{

  // display an error if running on macOS under Rosetta 2
#if defined(__APPLE__) && defined(__AVX__)
  if (rosetta_error_msg)
  {
    DisplayErrorDialogBox("Rosetta 2 is not supported", rosetta_error_msg);
    std::exit(1);
  }
#endif

  // print version, check compatibility
  std::printf("MuJoCo version %s\n", mj_versionString());
  if (mjVERSION_HEADER != mj_version())
  {
    mju_error("Headers and library have different versions");
  }

  // scan for libraries in the plugin directory to load additional plugins
  scanPluginLibraries();

  mjvCamera cam;
  mjv_defaultCamera(&cam);

  mjvOption opt;
  mjv_defaultOption(&opt);

  mjvPerturb pert;
  mjv_defaultPerturb(&pert);

  // Load simulation configuration
  try {
    const auto proj_dir = std::filesystem::path(getExecutableDir()).parent_path();
    param::config.load_from_yaml(proj_dir / "config.yaml");
    const auto options=param::helper(argc, argv);
    auto& scene = param::config.robot_scene;
    if (scene.is_relative())
      scene = proj_dir.parent_path() / "scenes" / param::config.robot / scene;
    if (options.count("check")) {
      CheckScene(scene);
      return 0;
    }
  } catch (const std::exception& e) {
    std::cerr << "Simulation configuration error: " << e.what() << '\n';
    return 1;
  }

  // simulate object encapsulates the UI
  auto sim = std::make_unique<mj::Simulate>(
    std::make_unique<mj::GlfwAdapter>(),
    &cam, &opt, &pert, /* is_passive = */ false);

  if (param::config.robot == "g1" && param::config.interface == "lo" && param::config.domain_id == 0)
    window_keys = std::make_unique<WindowKeySender>();

  std::thread unitree_thread(UnitreeSdk2BridgeThread, sim.get());

  // start physics thread
  std::atomic_bool physics_done{false};
  int physics_status = 0;
  std::thread physicsthreadhandle([&] {
    try {
      PhysicsThread(sim.get(), param::config.robot_scene.c_str());
    } catch (const std::exception& e) {
      std::cerr << "Simulation error: " << e.what() << '\n';
      physics_status = 1;
      sim->exitrequest.store(1);
    }
    physics_done.store(true);
  });
  // start simulation UI loop (blocking call)
  auto* window = static_cast<mj::GlfwAdapter*>(sim->platform_ui.get())->window_;
  adapter_key_cb = glfwSetKeyCallback(window, user_key_cb);
  adapter_focus_cb = glfwSetWindowFocusCallback(window, user_focus_cb);
  adapter_close_cb = glfwSetWindowCloseCallback(window, user_close_cb);
  sim->RenderLoop();
  if (window_keys) window_keys->clear();
  // A window closed during an XML load can leave Simulate::Load waiting
  // for a render acknowledgement that will never come. Cover late loads too.
  while (!physics_done.load()) {
    sim->LoadMessageClear();
    sim->cond_loadrequest.notify_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  physicsthreadhandle.join();
  unitree_thread.join();
  window_keys.reset();

  // No SDK callback can access the physics data after both workers stopped.
  free(ctrlnoise);
  mj_deleteData(d);
  mj_deleteModel(m);
  return physics_status;
}
