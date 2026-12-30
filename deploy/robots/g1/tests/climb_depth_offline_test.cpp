#include "State_Climb.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include "simulate/src/climb_depth_publisher.h"
#include "simulate/src/climb_model_validation.h"
#include "simulate/src/climb_joint_limits.h"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <cstdlib>
#include <spdlog/sinks/ostream_sink.h>

std::unique_ptr<LowCmd_t> FSMState::lowcmd;
std::shared_ptr<LowState_t> FSMState::lowstate;
std::shared_ptr<Keyboard> FSMState::keyboard;

void require(bool condition,const std::string& message) {
    if(!condition) throw std::runtime_error(message);
}
void near(double a,double b,double tolerance,const std::string& message) {
    require(std::isfinite(a) && std::abs(a-b)<=tolerance,message);
}
template<class T> T read(const char* p) {T v;std::memcpy(&v,p,sizeof(v));return v;}
template<class T> void write(char* p,T v) {std::memcpy(p,&v,sizeof(v));}
void send_frame(int port,uint64_t seq,uint64_t session,double time,const std::vector<float>& raw) {
    std::array<char,climb::kPacket> packet{};
    std::memcpy(packet.data(),"G1DP",4);
    write(packet.data()+4,uint16_t(48));write(packet.data()+6,uint16_t(32));
    write(packet.data()+8,seq);write(packet.data()+16,time);write(packet.data()+24,session);
    std::memcpy(packet.data()+32,raw.data(),raw.size()*4);
    int fd=::socket(AF_INET,SOCK_DGRAM,0);
    sockaddr_in addr{};addr.sin_family=AF_INET;
    addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);addr.sin_port=htons(port);
    require(::sendto(fd,packet.data(),packet.size(),0,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))
            ==static_cast<ssize_t>(packet.size()),"send depth");
    ::close(fd);
}
void await_frame(climb::DepthReceiver& receiver,uint64_t seq,uint64_t session) {
    for(int i=0;i<500;++i) {
        const auto frame=receiver.latest();
        if(frame.sequence==seq && frame.session==session && !frame.pixels.empty()) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::runtime_error("Timed out waiting for test frame");
}
void check_policy(const std::filesystem::path& g1,const std::string& version,const cnpy::npz_t* golden) {
    const auto folder=g1/"config/policy/climb"/version;
    auto cfg=YAML::LoadFile((folder/"params/deploy.yaml").string());
    cfg["commands"]["base_velocity"]["fixed_command"]=std::vector<float>{.4f,-.2f,.3f};
    auto state=std::make_shared<LowState_t>();
    const auto ids=cfg["joint_ids_map"].as<std::vector<int>>();
    const auto defaults=cfg["default_joint_pos"].as<std::vector<float>>();
    for(int i=0;i<29;++i) {
        state->msg_.motor_state()[ids[i]].q()=defaults[i]+.01f*(i+1);
        state->msg_.motor_state()[ids[i]].dq()=.02f*(i+1);
    }
    state->msg_.imu_state().quaternion()={float(std::cos(.2)),0.f,float(std::sin(.2)),0.f};
    state->msg_.imu_state().gyroscope()={.1f,-.2f,.3f};
    auto robot=std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(state,nullptr);
    isaaclab::ManagerBasedRLEnv env(cfg,robot);
    climb::DepthReceiver receiver("127.0.0.1",0,.3f,3.f);
    std::vector<float> raw(climb::kPixels,1.65f);
    if(golden) raw=golden->at("remapped_raw").as_vec<float>();
    send_frame(receiver.port(),1,100,0.,raw);await_frame(receiver,1,100);
    env.alg=std::make_unique<climb::DepthPolicy>(folder/"exported",receiver,.5,
        cfg["policy_contract"] ? cfg["policy_contract"]["proprio_dim"].as<std::size_t>() : 0);
    auto* policy=static_cast<climb::DepthPolicy*>(env.alg.get());
    env.reset();
    const auto obs=env.observation_manager->compute().at("proprio");
    require(obs.size()==policy->proprio_dim(),"observation/ONNX dimension");
    const bool single_frame=policy->proprio_dim()==96;
    if(single_frame) {
        require(obs.size()==96 && policy->observation_dim()==6240,"single-frame dimensions");
        const std::vector<double> first={.4,-.2,.3,std::sin(.4),0,-std::cos(.4),.1,-.2,.3};
        for(int i=0;i<9;++i) near(obs[i],first[i],1e-6,"command/unit gravity/pelvis gyro");
        for(int i=0;i<29;++i) {
            near(obs[9+i],.01*(i+1),1e-6,"policy q-default");
            near(obs[38+i],.02*(i+1),1e-6,"raw joint velocity");
            near(obs[67+i],0,1e-8,"reset last action");
        }
        if(golden) {
            auto expected=golden->at("normalized_depth").as_vec<float>();
            const auto frame=receiver.latest();
            for(size_t i=0;i<expected.size();++i) near(frame.pixels[i],expected[i],2e-7,"training preprocessing");
        }
    } else require(policy->proprio_dim()==480,"legacy Hist5 dimensions");
    const auto first=policy->act({{"proprio",obs}});
    policy->reset_history();
    const auto second=policy->act({{"proprio",obs}});
    for(int i=0;i<29;++i) near(first[i],second[i],1e-7,"deterministic inference");
    if(golden && golden->count("actor_output")) {
        const auto expected=golden->at("actor_output").as_vec<float>();
        for(int i=0;i<29;++i) near(first[i],expected[i],2e-4,"Python reference action");
    }
    if(golden && golden->count("history_actions")) {
        policy->reset_history();
        const auto values=golden->at("history_values").as_vec<float>();
        const auto expected=golden->at("history_actions").as_vec<float>();
        for(size_t step=0;step<values.size();++step) {
            auto frame=receiver.latest();
            frame.pixels.assign(climb::kPixels,values[step]);
            policy->use_frame(std::move(frame));
            auto action=policy->act({{"proprio",obs}});
            for(int i=0;i<29;++i) near(action[i],expected[step*29+i],2e-4,"control-step depth history");
        }
    }
    // Two missed control slots must repeat the last image, rather than
    // compressing the depth history to only the timestamps that ran inference.
    auto controlled_frame=receiver.latest();
    policy->reset_history();
    controlled_frame.pixels.assign(climb::kPixels,0.f);policy->use_frame(controlled_frame);
    policy->act({{"proprio",obs}});
    controlled_frame.pixels.assign(climb::kPixels,1.f);policy->use_frame(controlled_frame);
    policy->act({{"proprio",obs}});
    policy->hold_control_steps(2);
    controlled_frame.pixels.assign(climb::kPixels,.5f);policy->use_frame(controlled_frame);
    const auto held_action=policy->act({{"proprio",obs}});
    policy->reset_history();
    controlled_frame.pixels.assign(climb::kPixels,1.f);policy->use_frame(controlled_frame);
    policy->act({{"proprio",obs}});
    controlled_frame.pixels.assign(climb::kPixels,.5f);policy->use_frame(controlled_frame);
    const auto expected_held=policy->act({{"proprio",obs}});
    for(int i=0;i<29;++i) near(held_action[i],expected_held[i],1e-6,"held control slots preserve depth history");
    std::vector<float> previous(29);
    for(int i=0;i<29;++i) previous[i]=.03f*(i+1);
    env.action_manager->process_action(previous);
    const auto target=env.action_manager->processed_actions();
    for(int i=0;i<29;++i) near(target[i],defaults[i]+previous[i]*cfg["actions"]["JointPositionAction"]["scale"][i].as<float>(),
                              1e-6,"target offset and scale");
    if(single_frame) {
        const auto next=env.observation_manager->compute().at("proprio");
        for(int i=0;i<29;++i) near(next[67+i],previous[i],1e-6,"raw last_action");
    }
    env.reset();
    const auto reset=env.observation_manager->compute().at("proprio");
    for(size_t i=reset.size()-29;i<reset.size();++i) near(reset[i],0,1e-8,"reset action history");
    send_frame(receiver.port(),3,100,.1,raw);await_frame(receiver,3,100);
    send_frame(receiver.port(),2,100,.05,raw);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    require(receiver.latest().sequence==3,"late sequence replaced new frame");
    send_frame(receiver.port(),0,101,0.,raw);await_frame(receiver,0,101);
    send_frame(receiver.port(),99,100,9.,raw);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    require(receiver.latest().session==101,"retired session restored");
    policy->reset_history();
    require(policy->act({{"proprio",obs}}).size()==29,"reset inference");
    std::cout<<"PASS "<<folder.filename().string()<<" ONNX, normalization, proprio, actions and reset"
             <<" (proprio="<<policy->proprio_dim()<<", normalizer="<<policy->observation_dim()
             <<", actor_input="<<policy->proprio_dim()+climb::kFeature<<")\n";
}
void check_optical_z(const YAML::Node& cfg) {
    std::ofstream xml("/tmp/climb_v2_plane_test.xml");
    const double focal=cfg["depth_camera"]["proxy_focal_px"].as<double>();
    xml<<std::setprecision(17)
       <<"<mujoco><option timestep='.005'/><worldbody>"
       <<"<geom type='plane' size='10 10 .1' quat='.984807753 .173648178 0 0' group='2'/>"
       <<"<body name='carrier' pos='0 0 1'><camera name='climb_depth' resolution='48 32' sensorsize='48 32' focalpixel='"
       <<focal<<" "<<focal<<"'/><geom type='sphere' pos='0 0 -.5' size='.05' group='1'/>"
       <<"</body></worldbody></mujoco>";
    xml.close();
    char error[1024]{};
    auto* model=mj_loadXML("/tmp/climb_v2_plane_test.xml",nullptr,error,sizeof(error));
    require(model,error);
    auto* data=mj_makeData(model);mj_forward(model,data);
    int fd=::socket(AF_INET,SOCK_DGRAM,0);
    sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    require(::bind(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0,"plane bind");
    socklen_t size=sizeof(addr);getsockname(fd,reinterpret_cast<sockaddr*>(&addr),&size);
    ClimbDepthPublisher publisher(model,"127.0.0.1",ntohs(addr.sin_port),cfg["depth_camera"],0);
    publisher.maybe_publish(data);
    std::array<char,climb::kPacket> packet{};
    require(::recv(fd,packet.data(),packet.size(),0)==climb::kPacket,"plane packet");
    const auto rays=climb::training_proxy_rays(cfg["depth_camera"]);
    for(int y=0;y<32;++y) {
        const auto& ray=rays[y*48];
        const double ry=-(ray.y-16.)/focal;
        const double expected=1./(1.+std::tan(20*std::acos(-1.)/180.)*ry);
        near(read<float>(packet.data()+32+4*y*48),expected,2e-6,"analytic optical Z / proxy row");
    }
    require(read<float>(packet.data()+32+4*(15*48+23))<.6,"same-body visual occlusion missing");
    near(climb::nearest_even(2.5f),2,0,"nearest ties even low");
    near(climb::nearest_even(3.5f),4,0,"nearest ties even high");
    ::close(fd);mj_deleteData(data);mj_deleteModel(model);
    std::cout<<"PASS analytic optical-Z plane, proxy row orientation and self-occlusion\n";
}
void check_policy_preview(const mjModel* model,mjData* data,const YAML::Node& camera) {
    climb::DepthReceiver receiver("127.0.0.1",0,.3f,3.f);
    ClimbDepthPublisher publisher(model,"127.0.0.1",receiver.port(),camera,.02,false,7,false,true);
    data->time=0;
    publisher.maybe_publish(data);
    for (int i=0;i<500 && !receiver.fresh(.5);++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const auto reset=receiver.latest();
    require(!reset.pixels.empty() && reset.preview_port,"missing timed reset");
    const auto initial=publisher.pixels();
    for (int i=1;i<=11;++i) {
        data->time=i*.005;
        publisher.maybe_publish(data);
    }
    await_frame(receiver,1,reset.session);
    require(receiver.latest_at(.04).sequence==0 && receiver.latest_at(.06).sequence==1,
            "captured at 35ms but not delivered until 55ms");
    receiver.confirm(reset);
    require(publisher.poll_preview() && publisher.preview_pixels()==initial &&
            publisher.preview_pixels()!=publisher.pixels(),"preview must follow inference, not latest capture");
    receiver.confirm(receiver.latest());
    require(publisher.poll_preview() && publisher.preview_pixels()==publisher.pixels(),"stale preview");
    publisher.reset();
    receiver.confirm(reset);
    require(!publisher.poll_preview() && !publisher.has_policy_preview(),"retired camera session");
}

void check_scene(const std::filesystem::path& g1,const cnpy::npz_t* golden,
                 const std::filesystem::path& policy={}) {
    const auto folder=policy.empty() ? g1/"config/policy/climb/v2" : policy;
    const auto cfg=YAML::LoadFile((folder/"params/deploy.yaml").string());
    check_optical_z(cfg);
    const auto rays=climb::training_proxy_rays(cfg["depth_camera"]);
    if(golden) {
        const auto indices=golden->at("proxy_indices").as_vec<int64_t>();
        for(int i=0;i<1536;++i)
            require(rays[i].x==indices[2*i] && rays[i].y==indices[2*i+1],"training proxy pixel index");
    }
    char error[2048]{};
    auto* model=mj_loadXML((g1/"../../../mujoco/scenes/g1/climb/scene_climb_v2.xml").c_str(),nullptr,error,sizeof(error));
    require(model,error);validate_climb_model(model,cfg);
    near(model->opt.timestep,.005,1e-12,"physics timestep");
    auto* data=mj_makeData(model);
    mj_resetDataKeyframe(model,data,mj_name2id(model,mjOBJ_KEY,"home"));
    const int waist=mj_name2id(model,mjOBJ_JOINT,"waist_pitch_joint");
    data->qpos[model->jnt_qposadr[waist]]=.4;
    data->qvel[3]=.1;data->qvel[4]=.2;data->qvel[5]=.3;
    mj_forward(model,data);
    const int quat=mj_name2id(model,mjOBJ_SENSOR,"imu_quat");
    const int pelvis=mj_name2id(model,mjOBJ_BODY,"pelvis");
    for(int i=0;i<4;++i) near(data->sensordata[model->sensor_adr[quat]+i],data->xquat[4*pelvis+i],1e-10,"pelvis wxyz");
    const int gyro=mj_name2id(model,mjOBJ_SENSOR,"imu_gyro");
    for(int i=0;i<3;++i) near(data->sensordata[model->sensor_adr[gyro]+i],.1*(i+1),1e-10,"pelvis local angular velocity");
    for(double delay:{0.,.02}) {
        int fd=::socket(AF_INET,SOCK_DGRAM,0);
        sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
        require(::bind(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0,"test bind");
        socklen_t size=sizeof(addr);getsockname(fd,reinterpret_cast<sockaddr*>(&addr),&size);
        fcntl(fd,F_SETFL,O_NONBLOCK);
        ClimbDepthPublisher publisher(model,"127.0.0.1",ntohs(addr.sin_port),cfg["depth_camera"],delay);
        std::vector<double> captures;
        double latest=0.;
        std::ofstream timeline("/tmp/climb_v2_delivery_"+std::to_string(int(delay*1000))+".csv");
        timeline<<"control_time,capture_time\n";
        for(int step=0;step<=204;++step) {
            data->time=step*.005;publisher.maybe_publish(data);
            std::array<char,climb::kPacket> packet{};
            while(::recv(fd,packet.data(),packet.size(),0)>0) {
                const double time=read<double>(packet.data()+16);
                captures.push_back(time);latest=time;
                if(captures.size()>1) require(time+delay<=data->time+1e-9,"delivery before ready");
            }
            if(step%4==0 && step<=200) timeline<<data->time<<","<<latest<<"\n";
        }
        for(size_t i=1;i<captures.size();++i)
            near(captures[i],std::ceil((i/30.-1e-9)/.005)*.005,1e-9,"absolute 30 Hz deadline");
        require(captures.size()>=31,"capture frequency drift");
        publisher.reset();data->time=0;publisher.maybe_publish(data);
        std::array<char,climb::kPacket> packet{};
        require(::recv(fd,packet.data(),packet.size(),0)>0,"reset seed missing");
        require(read<uint64_t>(packet.data()+8)==0,"reset sequence");
        near(read<double>(packet.data()+16),0,1e-12,"reset timestamp");
        ::close(fd);
        std::cout<<"PASS mode "<<(delay==0?"A":"B")<<" timing and reset\n";
    }
    if (policy.empty()) check_policy_preview(model,data,cfg["depth_camera"]);
    near(climb_limited_torque(200,0,88,32),88,1e-12,"effort saturation");
    near(climb_limited_torque(20,33,88,32),0,1e-12,"speed guard");
    near(climb_limited_torque(-20,33,88,32),-20,1e-12,"braking");
    mj_deleteData(data);mj_deleteModel(model);
}
void check_control_timing(const std::filesystem::path& g1) {
    // Exercise the actual State_Climb thread with in-memory SDK messages.
    // No robot DDS channels are created, and depth uses an ephemeral UDP port.
    struct Case {
        std::string name;int duration;std::vector<std::pair<int,int>> gaps;std::string error;
        double wall_scale=1.;bool allow_slow=true;
    };
    const std::vector<Case> cases={
        {"one missed 20 ms slot",1200,{{300,330}},""},
        {"long overrun",650,{{300,420}},"Simulation control lateness"},
        {"persistent missed slots",950,{{200,230},{400,430},{600,630},{800,830}},"Too many skipped"},
        {"stalled simulation clock",700,{{5,710}},"Simulation clock stalled"},
        {"slow simulation RTF 0.5",1200,{},"",2.},
        {"slow simulation RTF 0.25",1200,{},"",4.},
        {"strict realtime opt-in",1200,{},"Simulation realtime factor outside configured tolerance",2.,false},
        {"excess simulation speed",1200,{},"Simulation realtime factor outside configured tolerance",.5}
    };
    for(const auto& test:cases) {
        param::proj_dir=std::filesystem::absolute(g1);
        param::config=param::read_config(g1/"config/config_climb_depth_ppo_30000.yaml");
        const auto policy=g1/param::config["FSM"]["Climb"]["policy_dir"].as<std::string>();
        param::config["FSM"]["Climb"].remove("transitions");
        const auto deploy=YAML::LoadFile((policy/"params/deploy.yaml").string());
        struct TemporaryPolicy {
            std::filesystem::path path;
            ~TemporaryPolicy(){if(!path.empty()){std::error_code ec;std::filesystem::remove_all(path,ec);}}
        } temporary;
        if(!test.allow_slow) {
            char pattern[]="/tmp/climb-rtf-policy-XXXXXX";
            const auto path=::mkdtemp(pattern);
            require(path,"temporary strict realtime policy");temporary.path=path;
            std::filesystem::create_directory(temporary.path/"params");
            std::filesystem::create_directory_symlink(
                std::filesystem::absolute(policy/"exported"),temporary.path/"exported");
            auto strict=YAML::Clone(deploy);
            strict["sim2sim"]["allow_slow_simulation"]=false;
            std::ofstream(temporary.path/"params/deploy.yaml")<<strict;
            param::config["FSM"]["Climb"]["policy_dir"]=temporary.path.string();
        }
        FSMStringMap.insert({1,"Passive"});
        FSMState::lowstate=std::make_shared<LowState_t>();
        FSMState::lowcmd=std::make_unique<LowCmd_t>();
        FSMState::lowstate->msg_.imu_state().quaternion()={1,0,0,0};
        const auto ids=deploy["joint_ids_map"].as<std::vector<int>>();
        const auto defaults=deploy["default_joint_pos"].as<std::vector<float>>();
        for(int i=0;i<29;++i) FSMState::lowstate->msg_.motor_state()[ids[i]].q()=defaults[i];
        int fd=::socket(AF_INET,SOCK_DGRAM,0);
        sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
        require(::bind(fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0,"timing port bind");
        socklen_t size=sizeof(addr);getsockname(fd,reinterpret_cast<sockaddr*>(&addr),&size);
        const int port=ntohs(addr.sin_port);::close(fd);
        param::config["FSM"]["Climb"]["depth"]["port"]=port;
        std::ostringstream log;
        const auto old_logger=spdlog::default_logger();
        struct RestoreLogger {
            std::shared_ptr<spdlog::logger> old;
            ~RestoreLogger(){spdlog::set_default_logger(old);}
        } restore{old_logger};
        auto sink=std::make_shared<spdlog::sinks::ostream_sink_mt>(log);
        spdlog::set_default_logger(std::make_shared<spdlog::logger>("timing_test",sink));
        State_Climb state(3,"Climb");
        const std::vector<float> raw(climb::kPixels,1.65f);
        uint64_t seq=1;
        send_frame(port,seq++,500,0,raw);
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        require(state.can_enter(),"timing test entry");
        state.enter();
        // Let the policy thread initialize its simulation epoch before the
        // first fake SDK update, independent of host thread startup latency.
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const auto origin=std::chrono::steady_clock::now();
        uint32_t tick=0;
        bool fault=false;
        for(int time=5;time<=test.duration;time+=5) {
            std::this_thread::sleep_until(origin+std::chrono::microseconds(
                std::llround(time*test.wall_scale*1000)));
            const bool gap=std::any_of(test.gaps.begin(),test.gaps.end(),[time](auto range){
                return time>=range.first && time<range.second;
            });
            if(!gap) {
                std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
                tick=time;FSMState::lowstate->msg_.tick()=tick;
            }
            // Keep images fresh even during the stalled-clock negative case.
            if(time%30==0) send_frame(port,seq++,500,tick*.001,raw);
            state.run();
            fault=state.registered_checks.front().first();
            if(fault) break;
        }
        state.exit();
        const auto output=log.str();
        std::cout<<output;
        require(fault==!test.error.empty(),"control timing outcome: "+test.name);
        if(test.error.empty()) {
            if(test.wall_scale>1.) {
                require(output.find("Climb slow simulation:")!=std::string::npos,"slow RTF diagnostic missing");
                require(output.find("control_steps=50")!=std::string::npos,"policy must run 50 steps per simulation second");
                require(output.find("held_steps=0")!=std::string::npos,"slow simulation should not miss control slots");
            } else {
                require(output.find("Climb timing recovery:")!=std::string::npos,"missed slot was not injected");
                require(output.find("held_steps=1")!=std::string::npos,"single held control slot");
            }
        } else require(output.find(test.error)!=std::string::npos,"wrong timing fault: "+test.name);
        std::cout<<"PASS actual control thread: "<<test.name<<"\n";
    }
}

int main(int argc,char** argv) {
    try {
        if(argc==3 && std::string(argv[1])=="--timing") {
            check_control_timing(argv[2]);return 0;
        }
        if(argc==4 && std::string(argv[1])=="--policy") {
            const auto folder=std::filesystem::absolute(argv[3]);
            check_scene(argv[2],nullptr,folder);
            check_policy(argv[2],folder.string(),nullptr);
            return 0;
        }
        if(argc==5 && std::string(argv[1])=="--reference") {
            const auto input=cnpy::npz_load(argv[3]);
            isaaclab::OrtRunner cnn((std::filesystem::path(argv[2])/"0-depth.onnx").string(),1);
            isaaclab::OrtRunner actor((std::filesystem::path(argv[2])/"actor.onnx").string(),1);
            auto feature=cnn.act({{"input",input.at("depth").as_vec<float>()}});
            auto tensor=input.at("normalized_proprio").as_vec<float>();
            tensor.insert(tensor.end(),feature.begin(),feature.end());
            auto action=actor.act({{"input",tensor}});
            cnpy::npz_save(argv[4],"actor_output",action.data(),{1,29},"w");
            return 0;
        }
        if(argc==3 && std::string(argv[1])=="--reject-normalizer") {
            climb::DepthReceiver receiver("127.0.0.1",0,.3f,3.f);
            bool rejected=false;
            try {climb::DepthPolicy policy(argv[2],receiver,.5);}
            catch(const std::exception&) {rejected=true;}
            require(rejected,"malformed normalizer accepted");
            std::cout<<"PASS malformed normalizer rejected\n";
            return 0;
        }
        require(argc>=2,"supply G1 directory and optional golden.npz");
        cnpy::npz_t golden;
        if(argc>2) golden=cnpy::npz_load(argv[2]);
        check_scene(argv[1],golden.empty()?nullptr:&golden);
        for(const auto& version:{"v0","v1","v2"})
            check_policy(argv[1],version,std::string(version)=="v2" && !golden.empty()?&golden:nullptr);
        std::cout<<"All climb depth offline checks passed\n";
    } catch(const std::exception& error) {
        std::cerr<<"FAIL "<<error.what()<<"\n";return 1;
    }
}
