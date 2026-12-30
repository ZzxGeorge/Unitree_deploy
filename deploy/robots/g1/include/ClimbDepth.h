#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <string>
#include <unordered_map>
#include <vector>
#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>
#include "cnpy.h"
#include "climb_depth_wire.h"
#include "isaaclab/algorithms/algorithms.h"

namespace climb {
constexpr std::size_t kWidth=48, kHeight=32, kPixels=kWidth*kHeight;
constexpr std::size_t kHistory=4, kFeature=64, kHeader=wire::header, kPacket=kHeader+4*kPixels;

inline float normalize_depth(float z, float near, float far) {
    return std::isfinite(z) && z>=near && z<=far ? (z-near)/(far-near) : 1.f;
}

struct DepthFrame {
    std::vector<float> pixels;
    uint64_t sequence=0, session=0;
    double simulation_time=0;
    std::chrono::steady_clock::time_point received{};
    double delivered=0;
    uint16_t preview_port=0;  // network byte order, loopback only
};

class DepthReceiver {
public:
    DepthReceiver(const std::string& address,int port,float near,float far)
        : near_(near),far_(far) {
        if (port<0 || port>65535 || !std::isfinite(near) || !std::isfinite(far) || !(0<near && near<far))
            throw std::runtime_error("Invalid climb depth settings");
        socket_=::socket(AF_INET,SOCK_DGRAM,0);
        if (socket_<0) throw std::runtime_error("Cannot create climb depth UDP socket");
        sockaddr_in endpoint{}; endpoint.sin_family=AF_INET; endpoint.sin_port=htons(port);
        if (::inet_pton(AF_INET,address.c_str(),&endpoint.sin_addr)!=1 ||
            ::bind(socket_,reinterpret_cast<sockaddr*>(&endpoint),sizeof(endpoint))<0) {
            ::close(socket_);
            throw std::runtime_error("Cannot bind climb depth UDP endpoint "+address+":"+std::to_string(port));
        }
        socklen_t size=sizeof(endpoint);
        if (::getsockname(socket_,reinterpret_cast<sockaddr*>(&endpoint),&size)<0 ||
            ::fcntl(socket_,F_SETFL,O_NONBLOCK)<0) {
            ::close(socket_);
            throw std::runtime_error("Cannot configure climb depth socket");
        }
        port_=ntohs(endpoint.sin_port);
        thread_=std::thread([this]{receive();});
    }
    ~DepthReceiver() {
        running_=false;
        if (thread_.joinable()) thread_.join();
        if (socket_>=0) ::close(socket_);
    }
    int port() const { return port_; }
    DepthFrame latest() const { std::lock_guard<std::mutex> lock(mutex_); return frame_; }
    DepthFrame latest_at(double simulation_time) const {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto it=frames_.rbegin();it!=frames_.rend();++it)
            if (it->delivered<=simulation_time+1e-9) return *it;
        return {};
    }
    void confirm(const DepthFrame& frame) const {
        if (!frame.preview_port) return;
        sockaddr_in dest{};
        dest.sin_family=AF_INET;
        dest.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
        dest.sin_port=frame.preview_port;
        const wire::UsedFrame ack{frame.session,frame.sequence};
        // Preview is best-effort. It never blocks control or changes the policy input.
        ::sendto(socket_,&ack,sizeof(ack),MSG_DONTWAIT,reinterpret_cast<const sockaddr*>(&dest),sizeof(dest));
    }
    bool fresh(double timeout) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return !frame_.pixels.empty() &&
            std::chrono::duration<double>(std::chrono::steady_clock::now()-frame_.received).count()<=timeout;
    }
private:
    template<class T> static T read(const char* p) { T value;std::memcpy(&value,p,sizeof(value));return value; }
    void receive() {
        constexpr std::size_t timed_size=wire::timed_header+4*kPixels;
        std::array<char,timed_size+1> packet{};
        while (running_) {
            sockaddr_in from{};
            socklen_t addrlen=sizeof(from);
            const auto size=::recvfrom(socket_,packet.data(),packet.size(),0,
                                       reinterpret_cast<sockaddr*>(&from),&addrlen);
            if (size<0) {std::this_thread::sleep_for(std::chrono::milliseconds(1));continue;}
            const bool timed=size==timed_size && std::memcmp(packet.data(),wire::timed,4)==0;
            if ((!timed && (size!=kPacket || std::memcmp(packet.data(),wire::legacy,4)!=0)) ||
                read<uint16_t>(packet.data()+4)!=kWidth || read<uint16_t>(packet.data()+6)!=kHeight) continue;
            DepthFrame next;
            next.sequence=read<uint64_t>(packet.data()+8);
            next.simulation_time=read<double>(packet.data()+16);
            next.session=read<uint64_t>(packet.data()+24);
            if (!std::isfinite(next.simulation_time) || next.simulation_time<0) continue;
            next.delivered=timed ? read<double>(packet.data()+kHeader) : next.simulation_time;
            if (!std::isfinite(next.delivered) || next.delivered<next.simulation_time) continue;
            if (timed && from.sin_addr.s_addr==htonl(INADDR_LOOPBACK)) next.preview_port=from.sin_port;
            next.received=std::chrono::steady_clock::now();
            next.pixels.resize(kPixels);
            const auto header=timed ? wire::timed_header : kHeader;
            for (std::size_t i=0;i<kPixels;++i)
                next.pixels[i]=normalize_depth(read<float>(packet.data()+header+4*i),near_,far_);
            std::lock_guard<std::mutex> lock(mutex_);
            // Publisher sessions are monotonic epoch counters. Delayed packets from
            // a retired session cannot reintroduce the previous episode.
            if (!frame_.pixels.empty() &&
                (next.session<frame_.session || (next.session==frame_.session &&
                    (next.sequence<=frame_.sequence || next.simulation_time<frame_.simulation_time)))) continue;
            if (next.session!=frame_.session) frames_.clear();
            frame_=std::move(next);
            frames_.push_back(frame_);
            if (frames_.size()>64) frames_.pop_front();
        }
    }
    int socket_=-1,port_=0;
    float near_,far_;
    std::atomic<bool> running_{true};
    std::thread thread_;
    mutable std::mutex mutex_;
    DepthFrame frame_;
    std::deque<DepthFrame> frames_;
};

// The simulator clock selects exactly one delivered depth frame per policy step.
// Backends own only their history layout and inference, not the clock or UDP thread.
class DepthPolicyBase : public isaaclab::Algorithms {
public:
    DepthPolicyBase(DepthReceiver& receiver, double timeout) : receiver_(receiver), timeout_(timeout) {}
    virtual std::size_t proprio_dim() const = 0;
    virtual std::size_t observation_dim() const = 0;
    virtual void hold_control_steps(std::size_t count) = 0;
    void use_frame(DepthFrame frame) { control_frame_=std::move(frame); }
    void reset_history() {
        control_frame_=DepthFrame{};
        session_=0;
        clear_frames();
    }
protected:
    virtual void clear_frames() = 0;
    DepthFrame take_frame() {
        auto frame=control_frame_.pixels.empty() ? receiver_.latest() : std::move(control_frame_);
        control_frame_=DepthFrame{};
        if (frame.pixels.size()!=kPixels ||
            std::chrono::duration<double>(std::chrono::steady_clock::now()-frame.received).count()>timeout_)
            throw std::runtime_error("Depth image unavailable or stale");
        if (session_ && session_!=frame.session) clear_frames();
        session_=frame.session;
        return frame;
    }
    DepthReceiver& receiver_;
private:
    double timeout_;
    uint64_t session_=0;
    DepthFrame control_frame_;
};

class DepthPolicy : public DepthPolicyBase {
public:
    DepthPolicy(const std::filesystem::path& exported,DepthReceiver& receiver,double timeout,
                std::size_t configured_proprio=0)
        : DepthPolicyBase(receiver,timeout),cnn_((exported/"0-depth.onnx").string(),1),
          actor_((exported/"actor.onnx").string(),1) {
        cnn_.require_interface({1,4,32,48},{1,64});
        const auto& input=actor_.single_input_shape();
        if (input.size()!=2 || input[0]!=1 || (input[1]!=160 && input[1]!=544))
            throw std::runtime_error("Depth actor requires [1,160] single-frame or [1,544] Hist5 input");
        proprio_dim_=static_cast<std::size_t>(input[1])-kFeature;
        observation_dim_=proprio_dim_+kHistory*kPixels;
        if (configured_proprio && configured_proprio!=proprio_dim_)
            throw std::runtime_error("Configured proprio dimension differs from actual actor ONNX");
        actor_.require_interface({1,static_cast<int64_t>(proprio_dim_+kFeature)},{1,29});
        auto npz=cnpy::npz_load((exported/"policy_normalizer.npz").string());
        for (const auto& name:{"mean","std","eps","normalize_mask"})
            if (!npz.count(name)) throw std::runtime_error(std::string("Missing normalizer field: ")+name);
        const auto& mean=npz.at("mean");
        const auto& stddev=npz.at("std");
        const auto& mask=npz.at("normalize_mask");
        if (mean.shape!=std::vector<std::size_t>{1,observation_dim_} ||
            stddev.shape!=mean.shape || mask.shape!=std::vector<std::size_t>{observation_dim_} ||
            mean.dtype!="<f4" || stddev.dtype!="<f4" || mask.dtype!="|b1" ||
            mean.fortran_order || stddev.fortran_order)
            throw std::runtime_error("Normalizer shape, float32/bool dtype or array layout mismatch");
        mean_=mean.as_vec<float>();
        std_=stddev.as_vec<float>();
        const auto& eps=npz.at("eps");
        if (eps.num_vals!=1 || (eps.dtype!="<f4" && eps.dtype!="<f8"))
            throw std::runtime_error("Invalid normalizer epsilon dtype or shape");
        eps_=eps.word_size==8 ? static_cast<float>(*eps.data<double>()) : *eps.data<float>();
        if (!std::isfinite(eps_) || eps_<0 || (proprio_dim_==96 && std::abs(eps_-.01f)>1e-7f))
            throw std::runtime_error("Invalid normalizer epsilon; v2 expects 0.01");
        for (std::size_t i=0;i<observation_dim_;++i) {
            if (mask.data<unsigned char>()[i]!=static_cast<unsigned char>(i<proprio_dim_) ||
                !std::isfinite(mean_[i]) || !std::isfinite(std_[i]) || std_[i]<0 || std_[i]+eps_<=0)
                throw std::runtime_error("Normalizer mask or values differ from policy contract");
        }
    }
    std::size_t proprio_dim() const override { return proprio_dim_; }
    std::size_t observation_dim() const override { return observation_dim_; }
    // During a bounded scheduling overrun the previous action was held. Repeat
    // the last observed image for those control slots; do not invent old states
    // or run several actor calls on the same current observation.
    void hold_control_steps(std::size_t count) override {
        if (history_.empty()) return;
        const auto held=history_.back();
        for(std::size_t i=0;i<std::min(count,kHistory);++i) {
            history_.pop_front();history_.push_back(held);
        }
    }
    std::vector<float> act(std::unordered_map<std::string,std::vector<float>> obs) override {
        auto proprio=obs.at("proprio");
        if (proprio.size()!=proprio_dim_) throw std::runtime_error("Depth proprio observation width mismatch");
        auto frame=take_frame();
        if (history_.empty()) history_.assign(kHistory,frame.pixels);
        else {history_.pop_front();history_.push_back(frame.pixels);}
        std::vector<float> depth;depth.reserve(kHistory*kPixels);
        for (const auto& image:history_) depth.insert(depth.end(),image.begin(),image.end());
        for (std::size_t i=0;i<proprio_dim_;++i) {
            if (!std::isfinite(proprio[i])) throw std::runtime_error("Non-finite depth proprioception");
            proprio[i]=(proprio[i]-mean_[i])/(std_[i]+eps_);
        }
        const auto feature=cnn_.act({{"input",depth}});
        if (!std::all_of(feature.begin(),feature.end(),[](float v){return std::isfinite(v);}))
            throw std::runtime_error("Non-finite CNN feature");
        proprio.insert(proprio.end(),feature.begin(),feature.end());
        auto result=actor_.act({{"input",proprio}});
        if (!std::all_of(result.begin(),result.end(),[](float v){return std::isfinite(v);}))
            throw std::runtime_error("Non-finite depth action");
        std::lock_guard<std::mutex> lock(act_mtx_);
        action=result;
        return result;
    }
private:
    void clear_frames() override { history_.clear(); }
    isaaclab::OrtRunner cnn_,actor_;
    std::size_t proprio_dim_=0,observation_dim_=0;
    float eps_=0;
    std::vector<float> mean_,std_;
    std::deque<std::vector<float>> history_;
};
}
