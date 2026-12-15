#pragma once
#include <string>
#include "api/audio_codecs/audio_encoder_factory.h"
#include "api/audio_codecs/audio_decoder_factory.h"
#include "api/scoped_refptr.h"

webrtc::scoped_refptr<webrtc::AudioEncoderFactory> MakeFunCodecEncoderFactory(const std::string& model_root);
webrtc::scoped_refptr<webrtc::AudioDecoderFactory> MakeFunCodecDecoderFactory(const std::string& model_root);
