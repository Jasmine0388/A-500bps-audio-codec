#include "funcodec_factory.h"
#include "file_adm.h"
#include "api/audio_options.h"
#include "api/create_peerconnection_factory.h"
#include "api/environment/environment_factory.h"
#include "api/make_ref_counted.h"
#include "api/stats/rtc_stats_collector_callback.h"
#include "api/stats/rtc_stats_report.h"
#include "rtc_base/ssl_adapter.h"
#include "rtc_base/thread.h"
#include <chrono>
#include <future>
#include <iostream>
#include <thread>

using namespace webrtc;
using PC=PeerConnectionInterface;
using Steady=std::chrono::steady_clock;
template<class F> void Await(F done,int seconds,const char* why){
  auto end=Steady::now()+std::chrono::seconds(seconds);
  while(!done()){Need(Steady::now()<end,why);std::this_thread::sleep_for(std::chrono::milliseconds(10));}
}
class Observer : public PeerConnectionObserver,public RtpReceiverObserverInterface {
 public:
  std::atomic<bool> gathered{false},connected{false},failed{false};
  std::atomic<bool> first_packet{false};
  void OnFirstPacketReceived(MediaType type) override{if(type==MediaType::AUDIO)first_packet=true;}
  void OnTrack(scoped_refptr<RtpTransceiverInterface> track) override{track->receiver()->SetObserver(this);}
  void OnSignalingChange(PC::SignalingState) override{}
  void OnDataChannel(scoped_refptr<DataChannelInterface>) override{}
  void OnIceCandidate(const IceCandidate*) override{}
  void OnIceGatheringChange(PC::IceGatheringState s) override{if(s==PC::kIceGatheringComplete)gathered=true;}
  void OnConnectionChange(PC::PeerConnectionState s) override{
    std::cerr<<"CONNECTION_STATE "<<static_cast<int>(s)<<"\n";
    connected=s==PC::PeerConnectionState::kConnected;
    if(s==PC::PeerConnectionState::kFailed)failed=true;
  }
};
class CreateObserver : public CreateSessionDescriptionObserver {
 public:
  std::promise<std::unique_ptr<SessionDescriptionInterface>> result;
  void OnSuccess(SessionDescriptionInterface* d) override{result.set_value(std::unique_ptr<SessionDescriptionInterface>(d));}
  void OnFailure(RTCError e) override{result.set_exception(std::make_exception_ptr(std::runtime_error(e.message())));}
};
class SetObserver : public SetSessionDescriptionObserver {
 public:
  std::promise<bool> result;
  void OnSuccess() override{result.set_value(true);}
  void OnFailure(RTCError e) override{result.set_exception(std::make_exception_ptr(std::runtime_error(e.message())));}
};
class FileStatsObserver : public RTCStatsCollectorCallback {
 public:
  std::promise<std::string> result;
  void OnStatsDelivered(const scoped_refptr<const RTCStatsReport>& r) override{result.set_value(r->ToJson());}
};
void SetDescription(scoped_refptr<PC> pc,std::unique_ptr<SessionDescriptionInterface> d,bool local){
  auto obs=make_ref_counted<SetObserver>();auto future=obs->result.get_future();
  if(local)pc->SetLocalDescription(obs.get(),d.release());else pc->SetRemoteDescription(obs.get(),d.release());
  Need(future.wait_for(std::chrono::seconds(20))==std::future_status::ready,"SDP set timeout");Need(future.get(),"SDP rejected");
}
void CreateLocal(scoped_refptr<PC> pc,Observer& observer,bool offer,const std::filesystem::path& out){
  auto obs=make_ref_counted<CreateObserver>();auto future=obs->result.get_future();
  PC::RTCOfferAnswerOptions opts;
  if(offer)pc->CreateOffer(obs.get(),opts);else pc->CreateAnswer(obs.get(),opts);
  Need(future.wait_for(std::chrono::seconds(20))==std::future_status::ready,"SDP create timeout");
  SetDescription(pc,future.get(),true);
  Await([&]{return observer.gathered.load();},30,"ICE gathering timeout");
  std::string sdp;Need(pc->local_description()->ToString(&sdp),"SDP serialization failed");
  Need(sdp.find("funcodec/8000")!=std::string::npos,"FunCodec absent from SDP");
  std::ofstream file(out.string()+".tmp");file<<sdp;file.close();Need(bool(file),"SDP write failed");
  std::filesystem::rename(out.string()+".tmp",out);std::cerr<<"SDP_READY\n";
}
void ReadRemote(scoped_refptr<PC> pc,const std::filesystem::path& path,bool offer){
  Await([&]{return std::filesystem::exists(path);},60,"Remote SDP file timeout");
  std::ifstream file(path);std::string sdp((std::istreambuf_iterator<char>(file)),{});
  auto description=CreateSessionDescription(offer?SdpType::kOffer:SdpType::kAnswer,sdp);
  Need(bool(description),"Remote SDP parse failed");SetDescription(pc,std::move(description),false);
}
int main(int argc,char** argv){
 try{
  // Separate fresh work directory per session. Files are relayed over SSH by
  // the controller; audio itself travels through the PeerConnection RTP path.
  Need(argc>=5,"webrtc_live_peer send|receive MODEL_ROOT SESSION_DIR INPUT.wav|- [--buffered] [--raw-input|--raw-output] [--live]");
  bool buffered=false,raw_input=false,raw_output=false,live=false,low_latency=false;
  for(int i=5;i<argc;++i){
    const std::string option=argv[i];
    if(option=="--buffered")buffered=true;
    else if(option=="--low-latency")low_latency=true;
    else if(option=="--raw-input")raw_input=true;
    else if(option=="--raw-output")raw_output=true;
    else if(option=="--live")live=true;
    else throw std::runtime_error("Unknown option "+option);
  }
  const bool sending=std::string(argv[1])=="send";
  Need(sending || std::string(argv[1])=="receive","Unknown role");
  const std::filesystem::path session=argv[3];Need(std::filesystem::is_directory(session),"Session directory missing");
  Need(!std::filesystem::exists(session/"local.sdp"),"Session already used");
  Need(!raw_input || sending,"Raw input is sender only");Need(!raw_output || !sending,"Raw output is receiver only");
  FileAudioState audio;audio.raw_input=raw_input;audio.raw_output=raw_output;
  if(sending && !raw_input)audio.input=LoadPcm(argv[4]);
  auto env=CreateEnvironment();auto adm=MakeFileAdm(env,audio,sending,buffered && !sending);
  InitializeSSL();
  auto net=Thread::CreateWithSocketServer();auto signaling=Thread::Create();net->Start();signaling->Start();
  auto factory=CreatePeerConnectionFactory(net.get(),signaling.get(),adm,
      MakeFunCodecEncoderFactory(argv[2]),MakeFunCodecDecoderFactory(argv[2]),nullptr,nullptr,nullptr,nullptr);
  Need(bool(factory),"Factory failed");Observer observer;
  PC::RTCConfiguration cfg;cfg.sdp_semantics=SdpSemantics::kUnifiedPlan;
  auto created=factory->CreatePeerConnectionOrError(cfg,PeerConnectionDependencies(&observer));
  if(!created.ok())throw std::runtime_error(created.error().message());
  auto pc=created.MoveValue();
  // Release blocked raw PCM reads/writes before PeerConnection/ADM teardown
  // on exceptions (e.g. transport failure while a device stalls).
  struct MediaStopGuard{FileAudioState& state;~MediaStopGuard(){state.stop=true;}} media_stop_guard{audio};
  if(sending){
    AudioOptions options;options.echo_cancellation=false;options.auto_gain_control=false;options.noise_suppression=false;options.highpass_filter=false;
    auto source=factory->CreateAudioSource(options);auto track=factory->CreateAudioTrack("funcodec-file",source.get());
    Need(pc->AddTrack(track,{"funcodec-stream"}).ok(),"AddTrack failed");
    CreateLocal(pc,observer,true,session/"local.sdp");ReadRemote(pc,session/"remote.sdp",false);
  }else{
    ReadRemote(pc,session/"remote.sdp",true);
    if(buffered)for(const auto& receiver:pc->GetReceivers())receiver->SetJitterBufferMinimumDelay(low_latency?0.02:0.08);
    CreateLocal(pc,observer,false,session/"local.sdp");
  }
  Await([&]{return observer.connected.load() || observer.failed.load();},30,"Peer connection timeout");
  Need(observer.connected,"Peer connection failed");std::ofstream(session/"connected")<<"ICE and DTLS connected\n";
  std::cerr<<"CONNECTED\n";
  Await([&]{return std::filesystem::exists(session/"start") || observer.failed.load();},60,"Start marker timeout");
  Need(!observer.failed,"Connection failed before audio");audio.start=true;
  if(buffered && !sending){
    if(raw_output)Await([&]{return observer.first_packet.load() || observer.failed.load() || std::filesystem::exists(session/"stop");},60,"No first audio packet");
    std::this_thread::sleep_for(std::chrono::milliseconds(low_latency?20:100));audio.release_playout();
  }
  if(sending){
    if(live){while(!audio.capture_done && !observer.failed && !std::filesystem::exists(session/"stop"))std::this_thread::sleep_for(std::chrono::milliseconds(20));}
    else Await([&]{return audio.capture_done.load() || observer.failed.load();},180,"Capture timeout");
    Need(!observer.failed,"Connection failed while sending");
    if(audio.capture_done)std::ofstream(session/"capture_done")<<(raw_input?audio.real_input_samples:audio.input.size())<<"\n";
  }
  if(live){while(!std::filesystem::exists(session/"stop") && !observer.failed)std::this_thread::sleep_for(std::chrono::milliseconds(20));}
  else Await([&]{return std::filesystem::exists(session/"stop") || observer.failed.load();},180,"Stop marker timeout");
  Need(!observer.failed,"Connection failed while playing");
  auto stats=make_ref_counted<FileStatsObserver>();auto stats_future=stats->result.get_future();pc->GetStats(stats.get());
  Need(stats_future.wait_for(std::chrono::seconds(10))==std::future_status::ready,"Stats timeout");
  std::ofstream(session/"rtc_stats.json")<<stats_future.get();
  audio.stop=true;
  for(const auto& receiver:pc->GetReceivers())receiver->SetObserver(nullptr);
  pc->Close();pc=nullptr;factory=nullptr;adm->StopRecording();adm->StopPlayout();adm->Terminate();adm=nullptr;
  signaling->Stop();net->Stop();CleanupSSL();
  if(!sending && !raw_output){std::lock_guard<std::mutex> lock(audio.mutex);SavePcm((session/"playout.wav").string(),audio.output);}
  std::ofstream(session/"endpoint_stats.json")<<"{\"raw_input\":"<<raw_input<<",\"raw_output\":"<<raw_output<<",\"input_samples\":"<<audio.real_input_samples<<",\"output_samples\":"<<audio.raw_output_samples<<"}";
  std::ofstream(session/"complete")<<"Real PeerConnection file audio session completed\n";
  std::cerr<<"SESSION_COMPLETE\n";return 0;
 }catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<"\n";return 1;}
}
