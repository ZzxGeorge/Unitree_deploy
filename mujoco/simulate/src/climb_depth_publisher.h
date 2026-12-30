#pragma once

#include "climb_camera_geometry.h"
#include "climb_depth_randomization.h"
#include "climb_depth_wire.h"
#include <mujoco/mujoco.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

class ClimbDepthPublisher {
public:
    // No settings retains the legacy direct projection / 25 Hz stream.
    ClimbDepthPublisher(const mjModel* model, const std::string& host="127.0.0.1",
                        int port=15151, YAML::Node settings=YAML::Node(), double delay_s=0.,
                        bool check_only=false, std::optional<uint32_t> noise_seed=std::nullopt,
                        bool randomize_timing=true, bool policy_preview=false)
        : model_(model), delay_s_(delay_s), policy_preview_(policy_preview) {
        camera_ = mj_name2id(model, mjOBJ_CAMERA, "climb_depth");
        if (camera_ < 0) throw std::runtime_error("Scene has no climb_depth camera");
        if (!std::isfinite(delay_s_) || (delay_s_ != 0. && delay_s_ != .02))
            throw std::runtime_error("Depth validation delay must be 0 or 0.02 s");
        const bool proxy = settings && settings["projection"] &&
            settings["projection"].as<std::string>() == "training_proxy_remap";
        if (proxy) {
            rays_ = climb::training_proxy_rays(settings);
            period_ = settings["capture_period_s"].as<double>();
            const double physics_dt = settings["physics_dt"].as<double>();
            if (!std::isfinite(period_) || !std::isfinite(physics_dt) ||
                std::abs(period_ - 1./30.) > 1e-9 ||
                std::abs(model_->opt.timestep - physics_dt) > 1e-9)
                throw std::runtime_error("v2 requires 30 Hz capture and the configured physics step");
            const double focal = settings["proxy_focal_px"].as<double>();
            const double actual_fx = 48.*model_->cam_intrinsic[4*camera_]/model_->cam_sensorsize[2*camera_];
            const double actual_fy = 32.*model_->cam_intrinsic[4*camera_+1]/model_->cam_sensorsize[2*camera_+1];
            if (!std::isfinite(actual_fx) || !std::isfinite(actual_fy) ||
                std::abs(actual_fx-focal)>1e-4 || std::abs(actual_fy-focal)>1e-4 ||
                model_->cam_resolution[2*camera_]!=settings["render_width"].as<int>() ||
                model_->cam_resolution[2*camera_+1]!=settings["render_height"].as<int>())
                throw std::runtime_error("Scene camera differs from the training render proxy");
        } else {
            prepare_legacy_rays();
        }
        if (noise_seed) {
            if (!proxy || (randomize_timing && delay_s_ != 0.))
                throw std::invalid_argument("Noisy depth requires proxy settings; only play permits fixed delay");
            // A noisy play run draws only from the image RNG. The independent
            // train clock, including its first random phase, is never created.
            noise_.emplace(settings, *noise_seed);
            if (randomize_timing) timing_.emplace(settings, *noise_seed, period_);
        }
        const uint16_t endian = 1;
        if (*reinterpret_cast<const unsigned char*>(&endian) != 1)
            throw std::runtime_error("Depth protocol requires little endian");
        if (port<=0 || port>65535 || inet_pton(AF_INET,host.c_str(),&endpoint_.sin_addr)!=1)
            throw std::runtime_error("Invalid depth publisher endpoint");
        if (check_only) return;
        endpoint_.sin_family = AF_INET;
        endpoint_.sin_port = htons(port);
        socket_ = ::socket(AF_INET,SOCK_DGRAM,0);
        if (socket_<0) throw std::runtime_error("Cannot create depth publisher socket");
        session_ = static_cast<uint64_t>(std::chrono::system_clock::now().time_since_epoch().count());
    }
    ~ClimbDepthPublisher() { if (socket_>=0) ::close(socket_); }
    ClimbDepthPublisher(const ClimbDepthPublisher&)=delete;
    ClimbDepthPublisher& operator=(const ClimbDepthPublisher&)=delete;

    bool capture_due(const mjData* data) const {
        return !initialized_ || data->time+1e-9<last_time_ || data->time+1e-9>=next_capture_;
    }
    void reset() {
        ++session_;
        sequence_=dropped_=0;
        initialized_=false;
        pending_.clear();
        sent_.clear();
        confirmed_.reset();
        pixels_.fill(0.f);
        if (timing_) timing_->reset();
    }
    bool maybe_publish(const mjData* data) {
        if (initialized_ && data->time+1e-9<last_time_) reset();
        const bool first = !initialized_;
        if (first) {
            origin_=data->time;
            next_index_=1;
            next_capture_=origin_+period_-phase();
            initialized_=true;
        }
        if (first || data->time+1e-9>=next_capture_) {
            // Randomize after proxy remapping, exactly once per new capture.
            // Reset images use the same noise but always arrive immediately.
            auto pixels=capture(data);
            if (noise_) noise_->apply(pixels);
            std::optional<double> delay = first ? 0. : delay_s_;
            if (timing_ && !first) delay=timing_->next_delay();
            const auto sequence=sequence_++;
            if (delay) pending_.push_back({data->time+*delay,data->time,sequence,std::move(pixels)});
            else ++dropped_;
            if (!first) {
                ++next_index_;
                next_capture_=origin_+next_index_*period_-phase();
                if (data->time+1e-9>=next_capture_)
                    throw std::runtime_error("Physics skipped a depth capture deadline");
            }
        }
        last_time_=data->time;
        // Queue is in capture order. A newer frame may arrive first under
        // jitter. Retire every older capture so it cannot rewind the stream.
        const auto newest=std::find_if(pending_.rbegin(),pending_.rend(),
            [&](const Pending& frame){ return frame.ready<=data->time+1e-9; });
        if (newest==pending_.rend()) return false;
        if (socket_>=0) {
            send_frame(*newest);
            if (policy_preview_) {
                sent_.push_back(*newest);
                if (sent_.size()>16) sent_.pop_front();
            }
        }
        pixels_=newest->pixels;
        pending_.erase(pending_.begin(),newest.base());
        return true;
    }
    // Controller and simulator run asynchronously. Display the last frame
    // actually used by ONNX. Before activation or after exit, show live delivery.
    bool poll_preview() {
        if (!policy_preview_ || socket_<0) return false;
        const auto before=confirmed_;
        climb::wire::UsedFrame ack{};
        while (::recv(socket_,&ack,sizeof(ack),MSG_DONTWAIT)==sizeof(ack)) {
            if (ack.session!=session_ || (confirmed_ && ack.sequence<*confirmed_)) continue;
            const auto it=std::find_if(sent_.rbegin(),sent_.rend(),
                [&](const Pending& f){ return f.sequence==ack.sequence; });
            if (it==sent_.rend()) continue;
            last_ack_time_=last_time_;
            confirmed_=ack.sequence;
            used_pixels_=it->pixels;
        }
        if (last_time_-last_ack_time_>.2) confirmed_.reset();
        return before!=confirmed_;
    }
    bool has_policy_preview() const { return confirmed_.has_value(); }
    const auto& preview_pixels() const { return confirmed_ ? used_pixels_ : pixels_; }
    std::unique_ptr<unsigned char[]> preview() const {
        constexpr int scale=6, width=48*scale, height=32*scale;
        auto rgb=std::make_unique<unsigned char[]>(width*height*3);
        const auto& shown=preview_pixels();
        for (int y=0;y<height;++y) for (int x=0;x<width;++x) {
            const float z=shown[(31-y/scale)*48+x/scale];
            const bool valid=std::isfinite(z) && z>=.3f && z<=3.f;
            const auto gray=static_cast<unsigned char>(valid ? (3.f-z)/2.7f*255.f : 0.f);
            for (int c=0;c<3;++c) rgb[(y*width+x)*3+c]=gray;
        }
        return rgb;
    }
    const auto& rays() const { return rays_; }
    const auto& pixels() const { return pixels_; }
    double phase() const { return timing_ ? timing_->phase() : 0.; }
    double base_delay() const { return timing_ ? timing_->base() : delay_s_; }
    uint64_t captures() const { return sequence_; }
    uint64_t drops() const { return dropped_; }
private:
    struct Pending {
        double ready, captured;
        uint64_t sequence;
        climb::DepthPixels pixels;
    };
    void send_frame(const Pending& frame) const {
        std::array<char,climb::wire::timed_header+1536*4> packet;
        const auto header=policy_preview_ ? climb::wire::timed_header : climb::wire::header;
        std::memcpy(packet.data(),policy_preview_ ? climb::wire::timed : climb::wire::legacy,4);
        write(packet.data()+4,uint16_t(48));
        write(packet.data()+6,uint16_t(32));
        write(packet.data()+8,frame.sequence);
        write(packet.data()+16,frame.captured);
        write(packet.data()+24,session_);
        if (policy_preview_) write(packet.data()+climb::wire::header,last_time_);
        const auto bytes=frame.pixels.size()*sizeof(float);
        std::memcpy(packet.data()+header,frame.pixels.data(),bytes);
        const auto sent=::sendto(socket_,packet.data(),header+bytes,MSG_DONTWAIT,
            reinterpret_cast<const sockaddr*>(&endpoint_),sizeof(endpoint_));
        if (sent!=static_cast<ssize_t>(header+bytes))
            throw std::runtime_error("Failed to send climb depth frame");
    }
    void prepare_legacy_rays() {
        if (model_->cam_resolution[2*camera_]!=48 || model_->cam_resolution[2*camera_+1]!=32 ||
            model_->cam_sensorsize[2*camera_]<=0 || model_->cam_sensorsize[2*camera_+1]<=0)
            throw std::runtime_error("Climb camera requires a calibrated 48x32 sensor");
        const double fx=48.*model_->cam_intrinsic[4*camera_]/model_->cam_sensorsize[2*camera_];
        const double fy=32.*model_->cam_intrinsic[4*camera_+1]/model_->cam_sensorsize[2*camera_+1];
        if (!std::isfinite(fx) || !std::isfinite(fy) || fx<=0 || fy<=0)
            throw std::runtime_error("Invalid climb camera focal length");
        for (int y=0;y<32;++y) for (int x=0;x<48;++x) {
            auto& ray=rays_[y*48+x];
            const double rx=(x+.5-24.)/fx, ry=-(y+.5-16.)/fy;
            ray.optical_cosine=1./std::sqrt(rx*rx+ry*ry+1.);
            ray.direction={rx*ray.optical_cosine,ry*ray.optical_cosine,-ray.optical_cosine};
        }
    }
    std::array<float,1536> capture(const mjData* data) const {
        std::array<float,1536> pixels{};
        const mjtNum* position=data->cam_xpos+3*camera_;
        const mjtNum* rotation=data->cam_xmat+9*camera_;
        // Group 1 includes the robot itself, 2 includes floor and platforms.
        // Exclude the invisible collision proxies in group 3.
        const mjtByte groups[6]={0,1,1,0,0,0};
        for (int i=0;i<1536;++i) {
            const auto& ray=rays_[i];
            if (!ray.valid) continue; // grid_sample zero padding.
            mjtNum direction[3];
            for (int row=0;row<3;++row)
                direction[row]=rotation[3*row]*ray.direction[0]+
                    rotation[3*row+1]*ray.direction[1]+rotation[3*row+2]*ray.direction[2];
            const mjtNum distance=ray_distance(&mj_ray,data,position,direction,groups);
            pixels[i]=distance>=0 ? static_cast<float>(distance*ray.optical_cosine) : 0.f;
        }
        return pixels;
    }
    template<class Ray> mjtNum ray_distance(Ray ray,const mjData* data,const mjtNum* p,
                                            const mjtNum* direction,const mjtByte* groups) const {
        int geom=-1;
        if constexpr (std::is_invocable_v<Ray,const mjModel*,const mjData*,const mjtNum*,
                                           const mjtNum*,const mjtByte*,mjtBool,int,int*,mjtNum*>)
            return ray(model_,data,p,direction,groups,1,-1,&geom,nullptr);
        else
            return ray(model_,data,p,direction,groups,1,-1,&geom);
    }
    template<class T> static void write(char* p,T value) { std::memcpy(p,&value,sizeof(value)); }
    const mjModel* model_;
    int camera_=-1,socket_=-1;
    sockaddr_in endpoint_{};
    uint64_t sequence_=0,session_=0,next_index_=1,dropped_=0;
    bool initialized_=false;
    double last_time_=0.,origin_=0.,next_capture_=0.,period_=.04,delay_s_=0.;
    std::array<climb::ProxyRay,1536> rays_{};
    std::array<float,1536> pixels_{};
    std::optional<climb::DepthRandomizer> noise_;
    std::optional<climb::DepthDeliveryRandomizer> timing_;
    std::deque<Pending> pending_;
    bool policy_preview_;
    std::deque<Pending> sent_;
    std::optional<uint64_t> confirmed_;
    double last_ack_time_=0.;
    climb::DepthPixels used_pixels_{};
};
