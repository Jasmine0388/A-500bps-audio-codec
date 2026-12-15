#define FUNCODEC_STREAM_LIBRARY_ONLY 1
#include "codec_stream.cpp"
#include "codec_bridge.h"

namespace { thread_local std::string last_error; }
extern "C" {
const char* fc_last_error() { return last_error.c_str(); }
void* fc_encoder_create(const char* root) {
  try { return new StreamEncoder(root); }
  catch(const std::exception& e) { last_error=e.what(); return nullptr; }
}
void* fc_decoder_create(const char* root) {
  try { return new StreamDecoder(root); }
  catch(const std::exception& e) { last_error=e.what(); return nullptr; }
}
int fc_encode(void* encoder,const int16_t pcm[320],uint8_t packet[3]) {
  try {
    if(!encoder) throw std::runtime_error("Null encoder");
    std::vector<float> frame(320);
    for(size_t i=0;i<320;++i) frame[i]=pcm[i]/32768.0f;
    const auto codes=static_cast<StreamEncoder*>(encoder)->step(frame);
    const uint32_t word=(uint32_t(codes[0])<<10)|codes[1];
    packet[0]=word>>16; packet[1]=word>>8; packet[2]=word;
    return 0;
  } catch(const std::exception& e) { last_error=e.what();return -1; }
}
int fc_decode(void* decoder,const uint8_t packet[3],int16_t pcm[320]) {
  try {
    if(!decoder || (packet[0]&0xf0)) throw std::runtime_error("Invalid decoder or payload padding");
    const uint32_t word=(uint32_t(packet[0])<<16)|(uint32_t(packet[1])<<8)|packet[2];
    const auto frame=static_cast<StreamDecoder*>(decoder)->step({uint16_t(word>>10),uint16_t(word&1023)});
    for(size_t i=0;i<320;++i) pcm[i]=static_cast<int16_t>(std::lrint(std::max(-1.0f,std::min(1.0f,frame[i]))*32767.0f));
    return 0;
  } catch(const std::exception& e) { last_error=e.what();return -1; }
}
void fc_encoder_destroy(void* p) { delete static_cast<StreamEncoder*>(p); }
void fc_decoder_destroy(void* p) { delete static_cast<StreamDecoder*>(p); }
}
