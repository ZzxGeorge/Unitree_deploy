#include "simulate/src/climb_depth_publisher.h"
#include <vector>

namespace {
void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

void check_images(const YAML::Node& camera) {
    auto cfg = YAML::Clone(camera);
    cfg["noise_std_m"] = 0;
    cfg["dropout_prob"] = 0;
    auto dr = cfg["depth_dr"];
    dr["far_noise_std_m"] = 0;
    dr["edge_dropout_prob"] = 1;
    dr["patch_dropout_prob"] = 0;
    dr["blur_prob"] = 0;
    dr["ood_frame_prob"] = 0;
    climb::DepthPixels z;
    z.fill(2.f);
    z[0]=1.f;
    z[4]=0.f;
    z[5]=NAN;
    z[6]=INFINITY;
    z[7]=.1f;
    z[8]=3.5f;
    climb::DepthRandomizer(cfg, 0).apply(z);
    require(z[0]==1 && z[1]==3 && z[2]==3 && z[3]==2 && z[48]==2,
            "only the far side within two horizontal pixels should drop");
    for (int i=4; i<=8; ++i) require(z[i]==3, "invalid Z must map to far");

    dr["edge_dropout_prob"] = 0;
    dr["blur_prob"] = 1;
    z.fill(0.f); z[0]=1.f; z[1]=2.f;
    climb::DepthRandomizer(cfg, 0).apply(z);
    const float a=std::exp(-.5f);
    require(std::abs(z[0]-(1+2*a)/(1+a))<1e-6 && z[2]==3 && z[48]==3,
            "blur must exclude padding and holes, and leave holes missing");

    dr["patch_dropout_prob"]=1;
    climb::DepthRandomizer(cfg, 0).apply(z);
    require(std::all_of(z.begin(),z.end(),[](float v){return v==3;}), "patch dropout");
    dr["ood_frame_prob"]=1;
    climb::DepthRandomizer(cfg, 0).apply(z);
    require(std::count_if(z.begin(),z.end(),[](float v){return v>.3f && v<3;})>1300,
            "OOD should replace a capture even when all its pixels were missing");

    auto bad=YAML::Clone(camera);
    bad["depth_dr"]["blur_prob"]=1.1;
    bool rejected=false;
    try { climb::DepthRandomizer invalid(bad,0); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected, "invalid probability accepted");
}

template<typename T> T read_value(const char* p) {
    T v;
    std::memcpy(&v,p,sizeof(v));
    return v;
}

void check_stream(const mjModel* model, mjData* data, const YAML::Node& camera) {
    const int fd=::socket(AF_INET,SOCK_DGRAM,0);
    sockaddr_in addr{};
    addr.sin_family=AF_INET;
    addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    socklen_t size=sizeof(addr);
    require(::bind(fd,reinterpret_cast<sockaddr*>(&addr),size)==0, "loopback bind");
    require(::getsockname(fd,reinterpret_cast<sockaddr*>(&addr),&size)==0, "loopback port");
    auto cfg=YAML::Clone(camera);
    cfg["frame_drop_prob"]=.25;  // exercise sequence gaps in a short run
    ClimbDepthPublisher live(model,"127.0.0.1",ntohs(addr.sin_port),cfg,0,false,42);
    ClimbDepthPublisher check(model,"127.0.0.1",15151,cfg,0,true,42);
    std::array<char,32+1536*4> packet{};
    const double phase=live.phase();
    uint64_t session=0;
    for (int episode=0; episode<2; ++episode) {
        const double base=live.base_delay();
        require(base>=0 && base<=.040 && live.phase()==phase, "delay baseline / clock phase");
        uint64_t last=0;
        for (int i=0;i<=200;++i) {
            data->time=i*.005;
            const auto before=live.pixels();
            const bool delivered=live.maybe_publish(data);
            require(check.maybe_publish(data)==delivered && check.pixels()==live.pixels(),
                    "seeded preflight and UDP path diverged");
            const auto n=::recv(fd,packet.data(),packet.size(),MSG_DONTWAIT);
            if (!delivered) {
                require(i>0 && n<0 && live.pixels()==before, "held frame changed or reset delayed");
                continue;
            }
            require(n==static_cast<ssize_t>(packet.size()) && std::memcmp(packet.data(),"G1DP",4)==0,
                    "invalid depth datagram");
            const auto seq=read_value<uint64_t>(&packet[8]);
            const auto stamp=read_value<double>(&packet[16]);
            const auto current=read_value<uint64_t>(&packet[24]);
            if (i==0) {
                require(current>session && seq==0 && stamp==0, "missing fresh immediate reset frame");
                session=current;
            } else {
                const double due=seq/30.-phase;
                require(current==session && seq>last, "stale session or capture");
                require(stamp>=due-1e-9 && stamp<due+.005+1e-9, "phase or absolute deadline");
                require(data->time-stamp>=base-.005-1e-9 && data->time-stamp<=base+.010+1e-9,
                        "jitter plus 5ms delivery quantization");
            }
            last=seq;
            require(std::memcmp(&packet[32],live.pixels().data(),1536*4)==0, "UDP / preview mismatch");
            require(std::all_of(live.pixels().begin(),live.pixels().end(),[](float z){return z>=.3f && z<=3;}),
                    "non-metric train frame");
            require(before!=live.pixels(), "new capture should have fresh noise on a static scene");
        }
        require(live.captures()==31 && live.drops()>0 && last>15, "capture clock / dropped frames");
        live.reset();
        check.reset();
        require(live.base_delay()!=base, "reset did not resample base delay");
    }
    ::close(fd);

    cfg["frame_drop_prob"]=1;
    ClimbDepthPublisher loss(model,"127.0.0.1",15151,cfg,0,true,0);
    for (int i=0; i<=30; ++i) {
        data->time=i*.005;
        require(loss.maybe_publish(data)==(i==0), "forced drop must spare only the reset frame");
    }
    require(loss.drops()==loss.captures()-1, "drop accounting");

    // Reset while a delayed capture is pending. Its original deadline of
    // 75 ms must not cause delivery 40 ms into the new session.
    cfg["frame_drop_prob"]=0;
    cfg["delay_range_s"]=YAML::Load("[0.04, 0.04]");
    cfg["delay_jitter_s"]=0;
    cfg["randomize_capture_phase"]=false;
    ClimbDepthPublisher delayed(model,"127.0.0.1",15151,cfg,0,true,0);
    for (int i=0; i<=22; ++i) {
        data->time=i*.005;
        if (i==7) {
            require(!delayed.maybe_publish(data) && delayed.captures()==2, "expected pending capture");
            delayed.reset();
        }
        require(delayed.maybe_publish(data)==(i==0 || i==7 || i==22),
                "reset must discard pending captures and restart delivery clock");
    }
}
void check_stage4a_stream(const mjModel* model, mjData* data, const YAML::Node& camera) {
    require(!camera["depth_dr"] || !camera["depth_dr"]["enabled"].as<bool>(), "unexpected PPO noise");
    const double delay=camera["play_delay_s"].as<double>();
    require(delay==.02, "Stage 4A play delay");
    ClimbDepthPublisher clean(model,"127.0.0.1",15151,camera,0,true);
    ClimbDepthPublisher play(model,"127.0.0.1",15151,camera,delay,true);
    ClimbDepthPublisher noisy(model,"127.0.0.1",15151,camera,delay,true,7,false);
    ClimbDepthPublisher repeat(model,"127.0.0.1",15151,camera,delay,true,7,false);
    ClimbDepthPublisher train(model,"127.0.0.1",15151,camera,0,true,7);
    require(noisy.base_delay()==delay && noisy.phase()==0, "noise changed timing");
    for (int i=0; i<=40; ++i) {
        data->time=i*.005;
        const auto before=noisy.pixels();
        const bool delivered=play.maybe_publish(data);
        require(noisy.maybe_publish(data)==delivered && repeat.maybe_publish(data)==delivered,
                "pixel noise changed delivery schedule");
        require(noisy.pixels()==repeat.pixels(), "non-reproducible noise");
        require(clean.maybe_publish(data)==(i==0 || i==7 || i==14 || i==20 || i==27 || i==34 || i==40),
                "incorrect clean capture time");
        require(delivered==(i==0 || i==11 || i==18 || i==24 || i==31 || i==38),
                "play must add exactly 20ms except on reset");
        if (delivered) {
            require(play.pixels()==clean.pixels(), "clean and play differ on static pose");
            require(noisy.pixels()!=before && noisy.pixels()!=play.pixels(), "missing fresh capture noise");
        } else require(noisy.pixels()==before, "held image was reprocessed");
        train.maybe_publish(data);
        if (i==0) require(noisy.pixels()==train.pixels(), "timing RNG affected pixel noise");
    }
    require(noisy.captures()==7 && noisy.drops()==0, "play unexpectedly dropped frames");
}

void check_mount(mjModel* model, mjData* data, const YAML::Node& camera, const YAML::Node& profile) {
    const auto strong=climb::randomized_camera(camera,profile["depth"]);
    require(!camera["depth_dr"] && strong["depth_dr"]["enabled"].as<bool>(),
            "the simulation profile must not mutate the deployed camera");
    check_images(strong);
    const int id=mj_name2id(model,mjOBJ_CAMERA,"climb_depth");
    const int home=mj_name2id(model,mjOBJ_KEY,"home");
    require(id>=0 && home>=0,"missing home or camera");
    mj_resetDataKeyframe(model,data,home);
    mj_forward(model,data);
    const auto before=std::vector<mjtNum>(data->cam_xpos+3*id,data->cam_xpos+3*id+3);
    const auto delta=climb::randomize_mount(model,id,profile["mount"],7);
    mj_forward(model,data);
    const auto installed=std::vector<mjtNum>(data->cam_xpos+3*id,data->cam_xpos+3*id+3);
    require(before!=installed,"mount delta did not affect the ray origin");
    for (int i=0;i<3;++i) {
        require(std::abs(delta.xyz[i])<=profile["mount"]["xyz_m"][i].as<double>(), "xyz limits");
        require(std::abs(delta.rpy_deg[i])<=profile["mount"]["rpy_deg"][i].as<double>(), "rpy limits");
    }
    const auto attitude=std::vector<mjtNum>(data->cam_xmat+9*id,data->cam_xmat+9*id+9);
    mj_resetDataKeyframe(model,data,home);
    mj_forward(model,data);
    require(std::equal(installed.begin(),installed.end(),data->cam_xpos+3*id) &&
            std::equal(attitude.begin(),attitude.end(),data->cam_xmat+9*id),
            "reset changed the installed camera");
    check_stream(model,data,strong);
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool stage4a=argc>=4 && std::string(argv[1])=="--stage4a";
        if (stage4a) { ++argv; --argc; }
        require(argc==3 || (stage4a && argc==4),"expected [--stage4a] deploy.yaml scene.xml [noise.yaml]");
        const auto camera=YAML::LoadFile(argv[1])["depth_camera"];
        if (!stage4a) check_images(camera);
        char error[2048]{};
        std::unique_ptr<mjModel,decltype(&mj_deleteModel)> model(
            mj_loadXML(argv[2],nullptr,error,sizeof(error)),&mj_deleteModel);
        require(model!=nullptr,error);
        std::unique_ptr<mjData,decltype(&mj_deleteData)> data(mj_makeData(model.get()),&mj_deleteData);
        mj_resetDataKeyframe(model.get(),data.get(),mj_name2id(model.get(),mjOBJ_KEY,"home"));
        mj_forward(model.get(),data.get());
        if (stage4a) {
            check_stage4a_stream(model.get(),data.get(),camera);
            if (argc==4) check_mount(model.get(),data.get(),camera,YAML::LoadFile(argv[3]));
            std::cout<<"PASS Stage 4A clean/play/train, noise toggle, static pose and held frames\n";
            return 0;
        }
        check_stream(model.get(),data.get(),camera);
        std::cout<<"PASS depth corruption, timing, seed, UDP preview and reset\n";
    } catch(const std::exception& e) {
        std::cerr<<"FAIL "<<e.what()<<'\n';
        return 1;
    }
}
