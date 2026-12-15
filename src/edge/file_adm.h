#pragma once
#include "wav_io.h"
#include "api/make_ref_counted.h"
#include "modules/audio_device/audio_device_impl.h"
#include "modules/audio_device/test_audio_device_impl.h"
#include <atomic>
#include <mutex>
#include <functional>
#include <poll.h>
#include <unistd.h>
#include <cerrno>

struct FileAudioState {
  std::atomic<bool> start{false},capture_done{false};
  std::vector<int16_t> input,output;
  std::mutex mutex;
  size_t offset=0;
  std::function<void()> release_playout;
  std::atomic<bool> stop{false};
  bool raw_input=false,raw_output=false;
  uint64_t real_input_samples=0,raw_output_samples=0;
  size_t raw_blocks=0,flush_blocks=0;
  bool raw_eof=false;
};
// Delay requesting NetEq audio until initial RTP packets have arrived. This
// preserves its normal adaptive buffering/PLC after startup.
class GatedTestAudioDevice final : public webrtc::TestAudioDevice {
 public:
  using webrtc::TestAudioDevice::TestAudioDevice;
  int32_t StartPlayout() override {
    requested_=true;
    return released_?webrtc::TestAudioDevice::StartPlayout():0;
  }
  bool Playing() const override{return requested_;}
  int32_t StopPlayout() override {requested_=false;return webrtc::TestAudioDevice::StopPlayout();}
  void Release(){released_=true;if(requested_)Need(webrtc::TestAudioDevice::StartPlayout()==0,"Playout release failed");}
 private:std::atomic<bool> requested_{false},released_{false};
};
class FileCapturer final : public webrtc::TestAudioDeviceModule::Capturer {
 public:
  explicit FileCapturer(FileAudioState& state):state_(state){}
  int SamplingFrequency() const override{return 8000;}
  int NumChannels() const override{return 1;}
  bool Capture(webrtc::BufferT<int16_t>* b) override{
    b->Clear();if(!state_.start)return true;
    if(state_.raw_input){
      if(state_.stop)return false;
      if(!state_.raw_eof){
        uint8_t bytes[160];size_t count=0;
        while(count<sizeof(bytes) && !state_.stop){
          pollfd fd{STDIN_FILENO,POLLIN,0};int ready=::poll(&fd,1,100);
          if(ready<0 && errno==EINTR)continue;
          RTC_CHECK_GE(ready,0);if(!ready)continue;
          auto got=::read(STDIN_FILENO,bytes+count,sizeof(bytes)-count);
          if(got<0 && errno==EINTR)continue;
          RTC_CHECK_GE(got,0);
          if(got==0){state_.raw_eof=true;break;}
          count+=got;
        }
        if(state_.stop)return false;
        RTC_CHECK_EQ(count%2,0u)<<"Incomplete PCM16 sample";
        if(count){
          b->SetSize(80);for(size_t i=0;i<80;++i)(*b)[i]=i<count/2?static_cast<int16_t>(Read16(bytes+2*i)):0;
          state_.real_input_samples+=count/2;++state_.raw_blocks;state_.offset+=80;
          if(state_.raw_eof)state_.flush_blocks=(4-state_.raw_blocks%4)%4;
          return true;
        }
        state_.flush_blocks=(4-state_.raw_blocks%4)%4;
      }
      if(state_.flush_blocks){
        --state_.flush_blocks;b->SetSize(80);std::fill(b->begin(),b->end(),0);state_.offset+=80;return true;
      }
      state_.capture_done=true;return false;
    }
    const size_t padded=((state_.input.size()+319)/320)*320;
    if(state_.offset>=padded){state_.capture_done=true;return false;}
    b->SetSize(80);
    for(size_t i=0;i<80;++i)(*b)[i]=state_.offset+i<state_.input.size()?state_.input[state_.offset+i]:0;
    state_.offset+=80;return true;
  }
 private:FileAudioState& state_;
};
class FileRenderer final : public webrtc::TestAudioDeviceModule::Renderer {
 public:
  explicit FileRenderer(FileAudioState& state):state_(state){}
  int SamplingFrequency() const override{return 8000;}
  int NumChannels() const override{return 1;}
  bool Render(std::span<const int16_t> data) override{
    if(state_.raw_output && state_.start){
      const auto* bytes=reinterpret_cast<const uint8_t*>(data.data());size_t remaining=data.size()*2;
      while(remaining && !state_.stop){
        pollfd fd{STDOUT_FILENO,POLLOUT,0};int ready=::poll(&fd,1,100);
        if(ready<0 && errno==EINTR)continue;
        RTC_CHECK_GE(ready,0);if(!ready)continue;
        auto wrote=::write(STDOUT_FILENO,bytes,remaining);
        if(wrote<0 && errno==EINTR)continue;
        RTC_CHECK_GT(wrote,0)<<"PCM output sink failed";
        bytes+=wrote;remaining-=wrote;
      }
      if(!remaining)state_.raw_output_samples+=data.size();
      return !state_.stop;
    }
    if(state_.start){std::lock_guard<std::mutex> lock(state_.mutex);state_.output.insert(state_.output.end(),data.begin(),data.end());}
    return true;
  }
 private:FileAudioState& state_;
};
inline webrtc::scoped_refptr<webrtc::AudioDeviceModule> MakeFileAdm(const webrtc::Environment& env,FileAudioState& state,bool sending,bool gated=false){
  std::unique_ptr<webrtc::TestAudioDeviceModule::Capturer> capturer;
  if(sending)capturer=std::make_unique<FileCapturer>(state);
  std::unique_ptr<webrtc::AudioDeviceGeneric> device;
  if(gated){
    auto test=std::make_unique<GatedTestAudioDevice>(env,std::move(capturer),std::make_unique<FileRenderer>(state));
    auto* pointer=test.get();state.release_playout=[pointer]{pointer->Release();};device=std::move(test);
  }else device=std::make_unique<webrtc::TestAudioDevice>(env,std::move(capturer),std::make_unique<FileRenderer>(state));
  auto adm=webrtc::make_ref_counted<webrtc::AudioDeviceModuleImpl>(env,webrtc::AudioDeviceModule::kDummyAudio,std::move(device),true);
  Need(adm->AttachAudioBuffer()==0,"ADM attach failed");
  return adm;
}
