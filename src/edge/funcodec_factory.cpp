#include "funcodec_factory.h"
#include "codec_bridge.h"
#include "api/make_ref_counted.h"
#include "rtc_base/checks.h"
#include <array>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace {
bool Supports(const webrtc::SdpAudioFormat& f) {
  auto name=f.name;
  std::transform(name.begin(),name.end(),name.begin(),[](unsigned char c){return std::tolower(c);});
  return name=="funcodec" && f.clockrate_hz==8000 && f.num_channels==1;
}
webrtc::AudioCodecSpec Spec() {
  // The model emits 20 meaningful bits. Byte alignment makes the RTP payload
  // 3 bytes / 40 ms = 600 bps; 500 bps excludes those four padding bits.
  webrtc::AudioCodecInfo info(8000,1,600);
  info.allow_comfort_noise=false;
  info.supports_network_adaption=false;
  return {webrtc::SdpAudioFormat("funcodec",8000,1),info};
}
class Encoder final : public webrtc::AudioEncoder {
 public:
  Encoder(std::string root,int payload_type):root_(std::move(root)),pt_(payload_type) {
    Reset();
    if(const char* path=std::getenv("FC_ENCODER_DUMP")){
      RTC_CHECK(!std::filesystem::exists(path))<<"Encoder dump already exists";
      dump_.open(path,std::ios::binary);RTC_CHECK(dump_.good());
    }
  }
  ~Encoder() override {fc_encoder_destroy(handle_);}
  int SampleRateHz() const override {return 8000;}
  size_t NumChannels() const override {return 1;}
  size_t Num10MsFramesInNextPacket() const override {return 4;}
  size_t Max10MsFramesInAPacket() const override {return 4;}
  int GetTargetBitrate() const override {return 600;}
  std::optional<std::pair<webrtc::TimeDelta,webrtc::TimeDelta>> GetFrameLengthRange() const override {
    return std::make_pair(webrtc::TimeDelta::Millis(40),webrtc::TimeDelta::Millis(40));
  }
  void Reset() override {
    fc_encoder_destroy(handle_);handle_=fc_encoder_create(root_.c_str());
    RTC_CHECK(handle_)<<fc_last_error(); count_=0;
  }
 protected:
  EncodedInfo EncodeImpl(uint32_t timestamp,std::span<const int16_t> audio,webrtc::Buffer* out) override {
    RTC_CHECK_EQ(audio.size(),80u);
    if(count_==0) first_timestamp_=timestamp;
    RTC_CHECK_EQ(timestamp,static_cast<uint32_t>(first_timestamp_+count_));
    std::copy(audio.begin(),audio.end(),buffer_.begin()+count_);count_+=80;
    EncodedInfo info;
    if(count_<320) return info;
    std::array<uint8_t,3> payload;
    RTC_CHECK_EQ(fc_encode(handle_,buffer_.data(),payload.data()),0)<<fc_last_error();
    if(dump_.is_open()){dump_.write(reinterpret_cast<const char*>(payload.data()),3);RTC_CHECK(dump_.good());}
    out->AppendData(payload.data(),payload.size());count_=0;
    info.encoded_bytes=3;info.encoded_timestamp=first_timestamp_;info.payload_type=pt_;
    info.speech=true;info.encoder_type=CodecType::kOther;
    return info;
  }
 private:
  std::string root_;int pt_;void* handle_=nullptr;std::ofstream dump_;
  std::array<int16_t,320> buffer_{};size_t count_=0;uint32_t first_timestamp_=0;
};
class Decoder final : public webrtc::AudioDecoder {
 public:
  explicit Decoder(std::string root):root_(std::move(root)){
    Reset();
    if(const char* path=std::getenv("FC_DECODER_DUMP")){
      RTC_CHECK(!std::filesystem::exists(path))<<"Decoder dump already exists";
      dump_.open(path,std::ios::binary);RTC_CHECK(dump_.good());
    }
  }
  ~Decoder() override {fc_decoder_destroy(handle_);}
  int SampleRateHz() const override {return 8000;}
  size_t Channels() const override {return 1;}
  int PacketDuration(const uint8_t* data,size_t bytes) const override {
    return bytes==3 && (data[0]&0xf0)==0 ? 320 : -1;
  }
  void Reset() override {
    fc_decoder_destroy(handle_);handle_=fc_decoder_create(root_.c_str());
    RTC_CHECK(handle_)<<fc_last_error();
  }
 protected:
  int DecodeInternal(const uint8_t* data,size_t bytes,int sample_rate,int16_t* pcm,SpeechType* type) override {
    if(sample_rate!=8000 || PacketDuration(data,bytes)!=320)return -1;
    if(fc_decode(handle_,data,pcm))return -1;
    if(dump_.is_open()){dump_.write(reinterpret_cast<const char*>(pcm),640);RTC_CHECK(dump_.good());}
    *type=kSpeech;return 320;
  }
 private:
  std::string root_;void* handle_=nullptr;std::ofstream dump_;
};
class EncoderFactory : public webrtc::AudioEncoderFactory {
 public:
  explicit EncoderFactory(std::string root):root_(std::move(root)){}
  std::vector<webrtc::AudioCodecSpec> GetSupportedEncoders() override {return {Spec()};}
  std::optional<webrtc::AudioCodecInfo> QueryAudioEncoder(const webrtc::SdpAudioFormat& f) override {
    if(!Supports(f))return std::nullopt;
    return Spec().info;
  }
  std::unique_ptr<webrtc::AudioEncoder> Create(const webrtc::Environment&,const webrtc::SdpAudioFormat& f,Options opts) override {
    if(!Supports(f))return nullptr;
    return std::make_unique<Encoder>(root_,opts.payload_type);
  }
 private:std::string root_;
};
class DecoderFactory : public webrtc::AudioDecoderFactory {
 public:
  explicit DecoderFactory(std::string root):root_(std::move(root)){}
  std::vector<webrtc::AudioCodecSpec> GetSupportedDecoders() override {return {Spec()};}
  bool IsSupportedDecoder(const webrtc::SdpAudioFormat& f) override {return Supports(f);}
  std::unique_ptr<webrtc::AudioDecoder> Create(const webrtc::Environment&,const webrtc::SdpAudioFormat& f) override {
    if(!Supports(f))return nullptr;
    return std::make_unique<Decoder>(root_);
  }
 private:std::string root_;
};
}
webrtc::scoped_refptr<webrtc::AudioEncoderFactory> MakeFunCodecEncoderFactory(const std::string& root) {
  return webrtc::make_ref_counted<EncoderFactory>(root);
}
webrtc::scoped_refptr<webrtc::AudioDecoderFactory> MakeFunCodecDecoderFactory(const std::string& root) {
  return webrtc::make_ref_counted<DecoderFactory>(root);
}
