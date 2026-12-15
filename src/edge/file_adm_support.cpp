#include "modules/audio_device/include/test_audio_device.h"
namespace webrtc {
size_t TestAudioDeviceModule::SamplesPerFrame(int sample_rate){return sample_rate/100;}
}
