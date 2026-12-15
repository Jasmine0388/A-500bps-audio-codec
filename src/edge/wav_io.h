#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>
#include <stdexcept>
inline void Need(bool yes,const char* why){if(!yes)throw std::runtime_error(why);}
inline uint32_t Read32(const uint8_t* p){return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);}
inline uint16_t Read16(const uint8_t* p){return p[0]|(uint16_t(p[1])<<8);}
inline std::vector<int16_t> LoadPcm(const std::string& path){
  std::ifstream f(path,std::ios::binary);Need(bool(f),"Cannot open WAV");
  std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)),{});Need(b.size()>=44,"Short WAV");
  Need(std::string(reinterpret_cast<char*>(b.data()),4)=="RIFF" && std::string(reinterpret_cast<char*>(b.data()+8),4)=="WAVE","Invalid WAV");
  bool fmt=false;std::vector<int16_t> out;
  for(size_t p=12;p+8<=b.size();){size_t n=Read32(b.data()+p+4);Need(n<=b.size()-p-8,"Short WAV chunk");auto* d=b.data()+p+8;std::string tag(reinterpret_cast<char*>(b.data()+p),4);
    if(tag=="fmt "){Need(n>=16 && Read16(d)==1 && Read16(d+2)==1 && Read32(d+4)==8000 && Read16(d+14)==16,"Need 8k mono PCM16");fmt=true;}
    if(tag=="data"){Need(fmt && n%2==0,"Invalid data");for(size_t i=0;i<n;i+=2)out.push_back(static_cast<int16_t>(Read16(d+i)));}
    p+=8+n+(n&1);
  }Need(!out.empty(),"Empty WAV");return out;
}
inline void SavePcm(const std::string& path,std::span<const int16_t> pcm){
  Need(!std::filesystem::exists(path),"WAV already exists");std::ofstream f(path,std::ios::binary);
  auto put=[&](uint32_t v,int n){for(int i=0;i<n;++i)f.put(static_cast<char>(v>>(i*8)));};
  f.write("RIFF",4);put(36+pcm.size()*2,4);f.write("WAVEfmt ",8);put(16,4);put(1,2);put(1,2);put(8000,4);put(16000,4);put(2,2);put(16,2);f.write("data",4);put(pcm.size()*2,4);for(auto v:pcm)put(static_cast<uint16_t>(v),2);Need(bool(f),"WAV write failed");
}
