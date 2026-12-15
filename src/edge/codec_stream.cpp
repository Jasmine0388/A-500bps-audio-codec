// Continuous endpoint adapter. Stdout is binary; diagnostics go to stderr.
#define FUNCODEC_LIBRARY_ONLY 1
#include "codec_core.cpp"
#include <array>
#include <memory>
#include <thread>

void configure_native() {
  for (const char* name : {"FUNCODEC_BOUND_IO", "FUNCODEC_BATCH_RVQ", "FUNCODEC_RVQ_CPU", "FUNCODEC_NPU_CORE_MASK", "FUNCODEC_SRAM"}) unsetenv(name);
  for (const char* name : {"FUNCODEC_NATIVE_STATE", "FUNCODEC_NATIVE_DUP_CONTEXT", "FUNCODEC_FLAT_NATIVE"}) setenv(name, "1", 1);
  std::cout.rdbuf(std::cerr.rdbuf());
}

class StreamEncoder {
 public:
  explicit StreamEncoder(const fs::path& root) {
    configure_native();
    const auto assets = root / "cpp_api/assets";
    books_ = read_floats(assets / "codebooks_q2_f32le.bin", kCodebooks*kEntries*kDim);
    scale_ = read_floats(assets / "latent_scale_f32le.bin", kDim);
    bias_ = read_floats(assets / "latent_bias_f32le.bin", kDim);
    norms_.resize(kCodebooks*kEntries);
    for (size_t i=0;i<norms_.size();++i) norms_[i]=dot128(&books_[i*kDim],&books_[i*kDim]);
    model_=std::make_unique<MultiModel>(root / "streaming40/models_native_flat_20261105/funcodec_weightnorm500_encoder_step40ms_fp16.rknn");
    state_=zero_state(*model_,"audio_frame");
  }
  std::array<uint16_t,2> step(const std::vector<float>& pcm) {
    require(pcm.size()==kFrameSamples,"Encoder needs exactly 320 samples");
    state_["audio_frame"]=floats_to_native(pcm,model_->input_attr("audio_frame"));
    model_->infer(state_);
    auto latent=native_to_floats(model_->output("latent"),model_->output_attr("latent"));
    require(latent.size()==kDim,"Encoder latent shape mismatch");
    for(size_t i=0;i<kDim;++i) latent[i]=latent[i]*scale_[i]+bias_[i];
    const auto q=quantize_frame(latent,books_,norms_);
    return {q.codes[0],q.codes[1]};
  }
 private:
  std::unique_ptr<MultiModel> model_;
  TensorMap state_;
  std::vector<float> books_,norms_,scale_,bias_;
};

class StreamDecoder {
 public:
  explicit StreamDecoder(const fs::path& root) {
    configure_native();
    books_=read_floats(root/"cpp_api/assets/codebooks_q2_f32le.bin",kCodebooks*kEntries*kDim);
    model_=std::make_unique<MultiModel>(root/"streaming40/models_native_flat_20261105/funcodec_weightnorm500_decoder_step40ms_fp16.rknn");
    state_=zero_state(*model_,"quantized_latent");
  }
  std::vector<float> step(const std::array<uint16_t,2>& codes) {
    std::vector<float> latent(kDim,0.0f);
    for(size_t book=0;book<kCodebooks;++book) {
      require(codes[book]<kEntries,"Codeword is out of range");
      const float* selected=&books_[(book*kEntries+codes[book])*kDim];
      for(size_t d=0;d<kDim;++d) latent[d]+=selected[d];
    }
    state_["quantized_latent"]=floats_to_native(latent,model_->input_attr("quantized_latent"));
    model_->infer(state_);
    auto pcm=native_to_floats(model_->output("pcm_frame"),model_->output_attr("pcm_frame"));
    require(pcm.size()==kFrameSamples,"Decoder output shape mismatch");
    return pcm;
  }
 private:
  std::unique_ptr<MultiModel> model_;
  TensorMap state_;
  std::vector<float> books_;
};

#ifndef FUNCODEC_STREAM_LIBRARY_ONLY
void exact_read(std::istream& in,char* dst,size_t count) {
  in.read(dst,count);
  require(static_cast<size_t>(in.gcount())==count,"Truncated codec stream");
}
void put64(std::ostream& out,uint64_t v) {for(size_t i=0;i<8;++i) out.put(static_cast<char>(v>>(8*i)));}
uint64_t get64(std::istream& in) {uint8_t b[8];exact_read(in,reinterpret_cast<char*>(b),8);uint64_t v=0;for(size_t i=0;i<8;++i)v|=uint64_t(b[i])<<(8*i);return v;}
void put_codes(std::ostream& out,const std::array<uint16_t,2>& codes) {
  const uint32_t packed=(uint32_t(codes[0])<<10)|codes[1];
  out.put(static_cast<char>(packed>>16));out.put(static_cast<char>(packed>>8));out.put(static_cast<char>(packed));
}
std::array<uint16_t,2> get_codes(std::istream& in) {
  uint8_t b[3];exact_read(in,reinterpret_cast<char*>(b),3);
  require((b[0]&0xf0)==0,"Invalid codeword padding");
  const uint32_t packed=(uint32_t(b[0])<<16)|(uint32_t(b[1])<<8)|b[2];
  return {static_cast<uint16_t>(packed>>10),static_cast<uint16_t>(packed&1023)};
}

class PcmSink {
 public:
  explicit PcmSink(const std::string& path) {
    if(path=="-") output_=&std::cout;
    else {
      require(!fs::exists(path),"Output exists; refusing to overwrite");
      const fs::path p(path);if(!p.parent_path().empty())fs::create_directories(p.parent_path());
      file_.open(path,std::ios::binary|std::ios::out|std::ios::in|std::ios::trunc);
      require(file_.good(),"Cannot create output WAV");output_=&file_;header(0);
    }
  }
  void append(float value) {
    const float clipped=std::max(-1.0f,std::min(1.0f,value));
    const auto pcm=static_cast<int16_t>(std::lrint(clipped*32767.0f));
    write_u16(*output_,static_cast<uint16_t>(pcm));++samples_;
    require(samples_<=(UINT32_MAX-36)/2,"WAV/stream length limit reached");
  }
  void flush() {output_->flush();require(output_->good(),"Audio output write failed");}
  void finish() {if(file_.is_open()){file_.seekp(0);header(static_cast<uint32_t>(samples_*2));}flush();}
  uint64_t samples()const{return samples_;}
 private:
  void header(uint32_t bytes) {
    file_.write("RIFF",4);write_u32(file_,36+bytes);file_.write("WAVEfmt ",8);write_u32(file_,16);
    write_u16(file_,1);write_u16(file_,1);write_u32(file_,kSampleRate);write_u32(file_,kSampleRate*2);
    write_u16(file_,2);write_u16(file_,16);file_.write("data",4);write_u32(file_,bytes);
  }
  std::fstream file_;std::ostream* output_=nullptr;uint64_t samples_=0;
};

int main(int argc,char** argv) {
  try {
    require(argc>=2,"Usage: codec_stream encode|decode --root PATH --input FILE|- --output FILE|- [--pace 1]");
    const std::string mode=argv[1];std::unordered_map<std::string,std::string> options;
    for(int i=2;i<argc;i+=2){require(i+1<argc,"Missing argument value");options[argv[i]]=argv[i+1];}
    const fs::path root=options.at("--root");const auto input=options.at("--input"),output=options.at("--output");
    // std::cout may be redirected to stderr by model initialization. Binary IO
    // uses its original streambuf, so diagnostics can never enter the payload.
    std::ostream binary_stdout(std::cout.rdbuf());
    if(mode=="encode") {
      std::ofstream file;std::ostream* out=&binary_stdout;
      if(output!="-"){require(!fs::exists(output),"Output exists");file.open(output,std::ios::binary);require(file.good(),"Cannot create codec stream");out=&file;}
      StreamEncoder encoder(root);
      const char magic[8]={'F','C','N','5','0','0','S','1'};out->write(magic,8);write_u32(*out,kSampleRate);write_u16(*out,kFrameSamples);write_u16(*out,kDelaySamples);write_u32(*out,0x20261105);write_u32(*out,0);out->flush();
      Wav wav;if(input!="-")wav=read_wav(input);
      const bool pace=input!="-"&&options.count("--pace")&&options["--pace"]=="1";
      const auto start=Clock::now();uint64_t total=0,frames=0;size_t offset=0;
      while(true) {
        std::vector<float> frame(kFrameSamples,0.0f);size_t count=0;
        if(input=="-"){
          uint8_t bytes[kFrameSamples*2];std::cin.read(reinterpret_cast<char*>(bytes),sizeof(bytes));
          const size_t got=static_cast<size_t>(std::cin.gcount());require(got%2==0,"PCM stream has an incomplete sample");count=got/2;
          for(size_t i=0;i<count;++i)frame[i]=static_cast<int16_t>(read_u16(bytes+2*i))/32768.0f;
        }else{
          count=std::min(kFrameSamples,wav.samples.size()-offset);
          if(count)std::copy_n(wav.samples.data()+offset,count,frame.data());
          offset+=count;
        }
        if(!count)break;
        if(pace)std::this_thread::sleep_until(start+std::chrono::milliseconds(40*frames));
        out->put(0);put_codes(*out,encoder.step(frame));out->flush();require(out->good(),"Codec output failed");
        total+=count;++frames;
      }
      require(total>0,"No input samples");
      for(size_t i=0;i<kTailFrames;++i){
        if(pace)std::this_thread::sleep_until(start+std::chrono::milliseconds(40*frames));
        out->put(i==0?1:0);if(i==0)put64(*out,total);
        put_codes(*out,encoder.step(std::vector<float>(kFrameSamples,0.0f)));out->flush();++frames;
      }
      out->put(2);out->flush();require(out->good(),"Codec output failed");
      std::cerr<<"encoded_samples="<<total<<" frames_including_flush="<<frames<<"\n";
    } else if(mode=="decode") {
      std::ifstream file;std::istream* in=&std::cin;
      if(input!="-"){file.open(input,std::ios::binary);require(file.good(),"Cannot open codec stream");in=&file;}
      uint8_t header[24];exact_read(*in,reinterpret_cast<char*>(header),24);
      require(std::memcmp(header,"FCN500S1",8)==0&&read_u32(header+8)==kSampleRate&&read_u16(header+12)==kFrameSamples&&read_u16(header+14)==kDelaySamples&&read_u32(header+16)==0x20261105&&read_u32(header+20)==0,"Incompatible codec stream header");
      StreamDecoder decoder(root);
      // Construct the sink after replacing cout's diagnostic streambuf, but
      // always direct raw output to the preserved binary stream.
      PcmSink sink(output=="-"?"-":output);
      std::streambuf* diagnostic=std::cout.rdbuf();if(output=="-")std::cout.rdbuf(binary_stdout.rdbuf());
      uint64_t skip=kDelaySamples,total=UINT64_MAX,frames=0;bool flushing=false;
      while(true){
        const int type=in->get();require(type!=EOF,"Truncated stream: missing end record");
        if(type==2)break;
        require(type==0||type==1,"Invalid frame record");
        if(type==1){require(!flushing,"Duplicate tail marker");total=get64(*in);flushing=true;}
        auto pcm=decoder.step(get_codes(*in));++frames;
        for(float value:pcm){if(skip){--skip;continue;}if(sink.samples()<total)sink.append(value);}
        sink.flush();
      }
      require(flushing&&skip==0&&sink.samples()==total,"Decoded stream sample count mismatch");sink.finish();
      if(output=="-")std::cout.rdbuf(diagnostic);
      std::cerr<<"decoded_samples="<<sink.samples()<<" frames="<<frames<<"\n";
    }else throw std::runtime_error("Mode must be encode or decode");
    return 0;
  }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
}
#endif  // FUNCODEC_STREAM_LIBRARY_ONLY
