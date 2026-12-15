#include "rknn_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <sched.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef FUNCODEC_USE_NEON
#include <arm_neon.h>
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<uint8_t>;
using TensorMap = std::unordered_map<std::string, Bytes>;

constexpr uint32_t kSampleRate = 8000;
constexpr size_t kFrameSamples = 320;
constexpr double kFrameMs = 40.0;
constexpr size_t kTailFrames = 0;
constexpr size_t kDelaySamples = 0;
constexpr size_t kDim = 128;
constexpr size_t kCodebooks = 2;
constexpr size_t kEntries = 1024;

double elapsed_ms(const Clock::time_point& start, const Clock::time_point& end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

uint16_t read_u16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

void write_u16(std::ostream& out, uint16_t value) {
  uint8_t bytes[2] = {static_cast<uint8_t>(value), static_cast<uint8_t>(value >> 8)};
  out.write(reinterpret_cast<const char*>(bytes), 2);
}

void write_u32(std::ostream& out, uint32_t value) {
  uint8_t bytes[4] = {static_cast<uint8_t>(value), static_cast<uint8_t>(value >> 8),
                      static_cast<uint8_t>(value >> 16), static_cast<uint8_t>(value >> 24)};
  out.write(reinterpret_cast<const char*>(bytes), 4);
}

uint32_t float_bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

float bits_float(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

uint16_t float_to_half(float value) {
  const uint32_t bits = float_bits(value);
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const uint32_t exponent = (bits >> 23) & 0xffu;
  uint32_t mantissa = bits & 0x7fffffu;
  if (exponent == 0xffu) return static_cast<uint16_t>(sign | (mantissa ? 0x7e00u : 0x7c00u));
  int32_t half_exp = static_cast<int32_t>(exponent) - 112;
  if (half_exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  if (half_exp <= 0) {
    if (half_exp < -10) return static_cast<uint16_t>(sign);
    mantissa |= 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - half_exp);
    uint32_t rounded = mantissa >> shift;
    const uint32_t remainder = mantissa & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1u);
    if (remainder > halfway || (remainder == halfway && (rounded & 1u))) ++rounded;
    return static_cast<uint16_t>(sign | rounded);
  }
  uint32_t rounded = mantissa >> 13;
  const uint32_t remainder = mantissa & 0x1fffu;
  if (remainder > 0x1000u || (remainder == 0x1000u && (rounded & 1u))) {
    if (++rounded == 0x400u) {
      rounded = 0;
      if (++half_exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(half_exp) << 10) | rounded);
}

float half_to_float(uint16_t value) {
  const uint32_t sign = static_cast<uint32_t>(value & 0x8000u) << 16;
  uint32_t exponent = (value >> 10) & 0x1fu;
  uint32_t mantissa = value & 0x3ffu;
  uint32_t bits;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      int shift = 0;
      while ((mantissa & 0x400u) == 0) {
        mantissa <<= 1;
        ++shift;
      }
      mantissa &= 0x3ffu;
      bits = sign | (static_cast<uint32_t>(112 - shift) << 23) | (mantissa << 13);
    }
  } else if (exponent == 31) {
    bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    bits = sign | ((exponent + 112) << 23) | (mantissa << 13);
  }
  return bits_float(bits);
}

std::vector<float> read_floats(const fs::path& path, size_t count) {
  std::ifstream input(path, std::ios::binary);
  require(input.good(), "Cannot open asset: " + path.string());
  std::vector<float> values(count);
  input.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(float)));
  require(input.gcount() == static_cast<std::streamsize>(count * sizeof(float)),
          "Wrong asset size: " + path.string());
  return values;
}

struct Wav {
  std::vector<float> samples;
};

Wav read_wav(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  require(input.good(), "Cannot open WAV: " + path.string());
  char riff[4], wave[4];
  uint8_t size_bytes[4];
  input.read(riff, 4);
  input.read(reinterpret_cast<char*>(size_bytes), 4);
  input.read(wave, 4);
  require(std::memcmp(riff, "RIFF", 4) == 0 && std::memcmp(wave, "WAVE", 4) == 0,
          "Invalid WAV: " + path.string());
  uint16_t format = 0, channels = 0, bits = 0;
  uint32_t rate = 0;
  Bytes pcm;
  while (input.good()) {
    char id[4];
    input.read(id, 4);
    input.read(reinterpret_cast<char*>(size_bytes), 4);
    if (!input.good()) break;
    const uint32_t size = read_u32(size_bytes);
    Bytes chunk(size);
    input.read(reinterpret_cast<char*>(chunk.data()), size);
    require(input.good(), "Truncated WAV: " + path.string());
    if (size & 1u) input.seekg(1, std::ios::cur);
    if (std::memcmp(id, "fmt ", 4) == 0) {
      require(size >= 16, "Short WAV fmt chunk");
      format = read_u16(chunk.data());
      channels = read_u16(chunk.data() + 2);
      rate = read_u32(chunk.data() + 4);
      bits = read_u16(chunk.data() + 14);
    } else if (std::memcmp(id, "data", 4) == 0) {
      pcm = std::move(chunk);
    }
  }
  require(format == 1 && channels > 0 && rate == kSampleRate && bits == 16 && !pcm.empty(),
          "Expected 8 kHz PCM16 WAV: " + path.string());
  const size_t frames = pcm.size() / sizeof(int16_t) / channels;
  const int16_t* source = reinterpret_cast<const int16_t*>(pcm.data());
  Wav result;
  result.samples.resize(frames);
  for (size_t frame = 0; frame < frames; ++frame) {
    float sum = 0.0f;
    for (size_t channel = 0; channel < channels; ++channel) {
      sum += static_cast<float>(source[frame * channels + channel]) / 32768.0f;
    }
    result.samples[frame] = sum / static_cast<float>(channels);
  }
  return result;
}

void write_wav(const fs::path& path, const std::vector<float>& samples) {
  fs::create_directories(path.parent_path());
  std::ofstream output(path, std::ios::binary);
  require(output.good(), "Cannot write WAV: " + path.string());
  const uint32_t data_bytes = static_cast<uint32_t>(samples.size() * sizeof(int16_t));
  output.write("RIFF", 4);
  write_u32(output, 36 + data_bytes);
  output.write("WAVEfmt ", 8);
  write_u32(output, 16);
  write_u16(output, 1);
  write_u16(output, 1);
  write_u32(output, kSampleRate);
  write_u32(output, kSampleRate * 2);
  write_u16(output, 2);
  write_u16(output, 16);
  output.write("data", 4);
  write_u32(output, data_bytes);
  for (float sample : samples) {
    const float clipped = std::max(-1.0f, std::min(1.0f, sample));
    const auto pcm = static_cast<int16_t>(std::lrint(clipped * 32767.0f));
    write_u16(output, static_cast<uint16_t>(pcm));
  }
}

Bytes floats_to_native(const std::vector<float>& values, const rknn_tensor_attr& attr) {
  Bytes result(attr.size);
  if (attr.type == RKNN_TENSOR_FLOAT16) {
    require(result.size() == values.size() * sizeof(uint16_t), "FP16 input size mismatch");
    auto* destination = reinterpret_cast<uint16_t*>(result.data());
    for (size_t index = 0; index < values.size(); ++index) destination[index] = float_to_half(values[index]);
  } else if (attr.type == RKNN_TENSOR_FLOAT32) {
    require(result.size() == values.size() * sizeof(float), "FP32 input size mismatch");
    std::memcpy(result.data(), values.data(), result.size());
  } else {
    throw std::runtime_error("Unsupported streaming input type: " + std::to_string(attr.type));
  }
  return result;
}

std::vector<float> native_to_floats(const Bytes& values, const rknn_tensor_attr& attr) {
  std::vector<float> result;
  if (attr.type == RKNN_TENSOR_FLOAT16) {
    result.resize(values.size() / sizeof(uint16_t));
    const auto* source = reinterpret_cast<const uint16_t*>(values.data());
    for (size_t index = 0; index < result.size(); ++index) result[index] = half_to_float(source[index]);
  } else if (attr.type == RKNN_TENSOR_FLOAT32) {
    result.resize(values.size() / sizeof(float));
    std::memcpy(result.data(), values.data(), values.size());
  } else {
    throw std::runtime_error("Unsupported streaming output type: " + std::to_string(attr.type));
  }
  return result;
}

struct InferTiming {
  double api_ms = 0.0;
  double run_ms = 0.0;
};

class MultiModel {
 public:
  explicit MultiModel(const fs::path& path) : path_(path.string()) {
    native_state_ = std::getenv("FUNCODEC_NATIVE_STATE") != nullptr;
    uint32_t flags = native_state_ ? RKNN_FLAG_DISABLE_FLUSH_INPUT_MEM_CACHE |
                                           RKNN_FLAG_DISABLE_FLUSH_OUTPUT_MEM_CACHE : 0;
    if (std::getenv("FUNCODEC_SRAM")) flags |= RKNN_FLAG_ENABLE_SRAM;
    int result = rknn_init(&context_, const_cast<char*>(path_.c_str()), 0, flags, nullptr);
    require(result == RKNN_SUCC, "rknn_init failed: " + path_ + " code=" + std::to_string(result));
    rknn_input_output_num count{};
    require(rknn_query(context_, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)) == RKNN_SUCC,
            "RKNN_QUERY_IN_OUT_NUM failed: " + path_);
    input_attrs_.resize(count.n_input);
    output_attrs_.resize(count.n_output);
    output_buffers_.resize(count.n_output);
    for (uint32_t index = 0; index < count.n_input; ++index) {
      input_attrs_[index] = {};
      input_attrs_[index].index = index;
      require(rknn_query(context_, RKNN_QUERY_INPUT_ATTR, &input_attrs_[index], sizeof(rknn_tensor_attr)) == RKNN_SUCC,
              "RKNN_QUERY_INPUT_ATTR failed: " + path_);
    }
    for (uint32_t index = 0; index < count.n_output; ++index) {
      output_attrs_[index] = {};
      output_attrs_[index].index = index;
      require(rknn_query(context_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[index], sizeof(rknn_tensor_attr)) == RKNN_SUCC,
              "RKNN_QUERY_OUTPUT_ATTR failed: " + path_);
      output_buffers_[index].resize(output_attrs_[index].size);
    }
    const char* mask_env = std::getenv("FUNCODEC_NPU_CORE_MASK");
    const auto core_mask = mask_env ? static_cast<rknn_core_mask>(std::stoi(mask_env)) : RKNN_NPU_CORE_AUTO;
    const int mask_result = rknn_set_core_mask(context_, core_mask);
    if (mask_result != RKNN_SUCC) std::cerr << "Warning: rknn_set_core_mask returned " << mask_result << "\n";
    bound_io_ = native_state_ || std::getenv("FUNCODEC_BOUND_IO") != nullptr;
    if (native_state_) {
      native_inputs_ = input_attrs_;
      native_outputs_ = output_attrs_;
      input_mems_.resize(input_attrs_.size(), nullptr);
      output_mems_.resize(output_attrs_.size(), nullptr);
      for (auto& attr : native_inputs_) {
        require(rknn_query(context_, RKNN_QUERY_NATIVE_INPUT_ATTR, &attr, sizeof(attr)) == RKNN_SUCC,
                "Native input attribute query failed");
        attr.pass_through = 1;
      }
      for (auto& attr : native_outputs_) {
        const auto query = std::getenv("FUNCODEC_FLAT_NATIVE") ? RKNN_QUERY_NATIVE_OUTPUT_ATTR : RKNN_QUERY_NATIVE_NHWC_OUTPUT_ATTR;
        require(rknn_query(context_, query, &attr, sizeof(attr)) == RKNN_SUCC,
                "Native NHWC output attribute query failed");
      }
      input_mems_[0] = allocate_native(std::max(native_inputs_[0].size, native_inputs_[0].size_with_stride));
      output_mems_[0] = allocate_native(std::max(native_outputs_[0].size, native_outputs_[0].size_with_stride));
      for (size_t input_index = 1; input_index < native_inputs_.size(); ++input_index) {
        const auto& input_attr = native_inputs_[input_index];
        size_t output_index = native_outputs_.size();
        for (size_t j = 1; j < native_outputs_.size(); ++j)
          if (std::string(native_outputs_[j].name) == std::string(input_attr.name) + "_out") output_index = j;
        require(output_index < native_outputs_.size(), "State output not found");
        const auto& output_attr = native_outputs_[output_index];
        if (std::getenv("FUNCODEC_FLAT_NATIVE")) {
          // All external IO was verified as [1, element_count, 1, 1].
          // With H=W=1, NCHW and NC1HWC2 channel blocks have identical order.
          require(input_attr.type == output_attr.type && input_attr.size == output_attr.size &&
                  input_attrs_[input_index].size == output_attrs_[output_index].size,
                  "Flat native state byte size mismatch");
        } else {
        require(input_attr.type == output_attr.type && input_attr.fmt == output_attr.fmt &&
                input_attr.n_dims == output_attr.n_dims && input_attr.size == output_attr.size,
                "Native state layouts are incompatible");
        for (size_t d=0; d<input_attr.n_dims; ++d)
          require(input_attr.dims[d] == output_attr.dims[d], "Native state shape mismatch");
        }
        const size_t capacity = std::max(std::max(input_attr.size, input_attr.size_with_stride),
                                         std::max(output_attr.size, output_attr.size_with_stride));
        input_mems_[input_index] = allocate_native(capacity);
        output_mems_[output_index] = allocate_native(capacity);
        state_pairs_.push_back({input_index, output_index});
      }
      require(state_pairs_.size() + 1 == native_outputs_.size(), "State mapping must be bijective");
      if (std::getenv("FUNCODEC_NATIVE_DUP_CONTEXT")) {
        require(rknn_dup_context(&context_, &alternate_context_) == RKNN_SUCC,
                "Cannot duplicate shared-weight context");
        bind_native(context_, false);
        bind_native(alternate_context_, true);
      }
    } else if (bound_io_) {
      for (auto attr : input_attrs_) {
        auto* mem = rknn_create_mem(context_, std::max(attr.size, attr.size_with_stride));
        require(mem != nullptr, "Input memory allocation failed");
        input_mems_.push_back(mem);
        attr.pass_through = 0;
        require(rknn_set_io_mem(context_, mem, &attr) == RKNN_SUCC, "Input binding failed");
      }
      for (auto attr : output_attrs_) {
        // Start with logical attributes; runtime validates supported format.
        auto* mem = rknn_create_mem(context_, std::max(attr.size, attr.size_with_stride));
        require(mem != nullptr, "Output memory allocation failed");
        output_mems_.push_back(mem);
        require(rknn_set_io_mem(context_, mem, &attr) == RKNN_SUCC, "Output binding failed");
      }
    }
    std::cout << "Loaded " << path_ << " inputs=" << input_attrs_.size()
              << " outputs=" << output_attrs_.size() << "\n";
  }

  ~MultiModel() {
    if (alternate_context_) rknn_destroy(alternate_context_);
    if (native_state_) {
      for (auto* mem : owned_native_mems_) rknn_destroy_mem(context_, mem);
    } else {
      for (auto* mem : input_mems_) rknn_destroy_mem(context_, mem);
      for (auto* mem : output_mems_) rknn_destroy_mem(context_, mem);
    }
    if (context_ != 0) rknn_destroy(context_);
  }

  MultiModel(const MultiModel&) = delete;
  MultiModel& operator=(const MultiModel&) = delete;

  const std::vector<rknn_tensor_attr>& input_attrs() const { return input_attrs_; }
  const std::vector<rknn_tensor_attr>& output_attrs() const { return output_attrs_; }
  bool native_state() const { return native_state_; }
  void reset_native_state() {
    if (!native_state_) return;
    native_step_ = 0;
    for (auto* mem : owned_native_mems_) {
      std::memset(mem->virt_addr, 0, mem->size);
      require(rknn_mem_sync(context_, mem, RKNN_MEMORY_SYNC_TO_DEVICE) == RKNN_SUCC,
              "Initial native memory synchronization failed");
    }
  }

  const rknn_tensor_attr& input_attr(const std::string& name) const {
    for (const auto& attr : input_attrs_) if (name == attr.name) return attr;
    throw std::runtime_error("Missing input " + name + " in " + path_);
  }

  const rknn_tensor_attr& output_attr(const std::string& name) const {
    for (const auto& attr : output_attrs_) if (name == attr.name) return attr;
    throw std::runtime_error("Missing output " + name + " in " + path_);
  }

  const Bytes& output(const std::string& name) const {
    for (size_t index = 0; index < output_attrs_.size(); ++index) {
      if (name == output_attrs_[index].name) return output_buffers_[index];
    }
    throw std::runtime_error("Missing output bytes " + name + " in " + path_);
  }

  InferTiming infer(const TensorMap& tensors) {
    if (native_state_) {
      const auto api_start = Clock::now();
      const auto& primary = tensors.at(input_attrs_[0].name);
      require(primary.size() == input_attrs_[0].size, "Primary native input size mismatch");
      std::memcpy(input_mems_[0]->virt_addr, primary.data(), primary.size());
      require(rknn_mem_sync(context_, input_mems_[0], RKNN_MEMORY_SYNC_TO_DEVICE) == RKNN_SUCC,
              "Primary input synchronization failed");
      const rknn_context active_context = alternate_context_ && native_step_ % 2 ? alternate_context_ : context_;
      if (!alternate_context_) bind_native(context_, false);
      const auto run_start = Clock::now();
      const int result = rknn_run(active_context, nullptr);
      const auto run_end = Clock::now();
      require(result == RKNN_SUCC, "Native state run failed");
      require(rknn_mem_sync(context_, output_mems_[0], RKNN_MEMORY_SYNC_FROM_DEVICE) == RKNN_SUCC,
              "Primary output synchronization failed");
      std::memcpy(output_buffers_[0].data(), output_mems_[0]->virt_addr, output_buffers_[0].size());
      if (!alternate_context_)
        for (const auto& pair : state_pairs_) std::swap(input_mems_[pair.first], output_mems_[pair.second]);
      ++native_step_;
      return {elapsed_ms(api_start, Clock::now()), elapsed_ms(run_start, run_end)};
    }
    std::vector<rknn_input> inputs(input_attrs_.size());
    for (size_t index = 0; index < input_attrs_.size(); ++index) {
      const std::string name(input_attrs_[index].name);
      const auto found = tensors.find(name);
      require(found != tensors.end(), "Missing tensor " + name + " for " + path_);
      require(found->second.size() == input_attrs_[index].size,
              "Tensor size mismatch for " + name + " in " + path_);
      inputs[index] = {};
      inputs[index].index = static_cast<uint32_t>(index);
      inputs[index].buf = const_cast<uint8_t*>(found->second.data());
      inputs[index].size = static_cast<uint32_t>(found->second.size());
      inputs[index].type = input_attrs_[index].type;
      inputs[index].fmt = input_attrs_[index].fmt;
      inputs[index].pass_through = 0;
    }
    std::vector<rknn_output> outputs(output_attrs_.size());
    for (size_t index = 0; index < output_attrs_.size(); ++index) {
      outputs[index] = {};
      outputs[index].index = static_cast<uint32_t>(index);
      outputs[index].want_float = 0;
      outputs[index].is_prealloc = 1;
      outputs[index].buf = output_buffers_[index].data();
      outputs[index].size = static_cast<uint32_t>(output_buffers_[index].size());
    }
    const auto api_start = Clock::now();
    if (bound_io_) {
      for (size_t index = 0; index < inputs.size(); ++index)
        std::memcpy(input_mems_[index]->virt_addr, inputs[index].buf, inputs[index].size);
      const auto run_start = Clock::now();
      const int result = rknn_run(context_, nullptr);
      const auto run_end = Clock::now();
      require(result == RKNN_SUCC, "Bound rknn_run failed");
      for (size_t index = 0; index < output_buffers_.size(); ++index)
        std::memcpy(output_buffers_[index].data(), output_mems_[index]->virt_addr,
                    output_buffers_[index].size());
      return {elapsed_ms(api_start, Clock::now()), elapsed_ms(run_start, run_end)};
    }
    int result = rknn_inputs_set(context_, static_cast<uint32_t>(inputs.size()), inputs.data());
    require(result == RKNN_SUCC, "rknn_inputs_set failed: " + path_ + " code=" + std::to_string(result));
    const auto run_start = Clock::now();
    result = rknn_run(context_, nullptr);
    const auto run_end = Clock::now();
    require(result == RKNN_SUCC, "rknn_run failed: " + path_ + " code=" + std::to_string(result));
    result = rknn_outputs_get(context_, static_cast<uint32_t>(outputs.size()), outputs.data(), nullptr);
    require(result == RKNN_SUCC, "rknn_outputs_get failed: " + path_ + " code=" + std::to_string(result));
    result = rknn_outputs_release(context_, static_cast<uint32_t>(outputs.size()), outputs.data());
    require(result == RKNN_SUCC, "rknn_outputs_release failed: " + path_ + " code=" + std::to_string(result));
    const auto api_end = Clock::now();
    return {elapsed_ms(api_start, api_end), elapsed_ms(run_start, run_end)};
  }

 private:
  void bind_native(rknn_context ctx, bool reversed) {
    auto inputs = input_mems_;
    auto outputs = output_mems_;
    if (reversed)
      for (const auto& pair : state_pairs_) std::swap(inputs[pair.first], outputs[pair.second]);
    for (size_t index=0; index<native_inputs_.size(); ++index)
      require(rknn_set_io_mem(ctx, inputs[index], &native_inputs_[index]) == RKNN_SUCC,
              "Native input binding failed");
    for (size_t index=0; index<native_outputs_.size(); ++index)
      require(rknn_set_io_mem(ctx, outputs[index], &native_outputs_[index]) == RKNN_SUCC,
              "Native output binding failed");
  }
  rknn_tensor_mem* allocate_native(size_t bytes) {
    auto* mem = std::getenv("FUNCODEC_SRAM")
                  ? rknn_create_mem2(context_, bytes, RKNN_FLAG_MEMORY_CACHEABLE | RKNN_FLAG_MEMORY_TRY_ALLOC_SRAM)
                  : rknn_create_mem(context_, bytes);
    require(mem != nullptr, "Native state memory allocation failed");
    owned_native_mems_.push_back(mem);
    return mem;
  }
  std::string path_;
  rknn_context context_ = 0;
  rknn_context alternate_context_ = 0;
  size_t native_step_ = 0;
  std::vector<rknn_tensor_attr> input_attrs_;
  std::vector<rknn_tensor_attr> output_attrs_;
  std::vector<Bytes> output_buffers_;
  bool bound_io_ = false;
  bool native_state_ = false;
  std::vector<rknn_tensor_attr> native_inputs_, native_outputs_;
  std::vector<rknn_tensor_mem*> owned_native_mems_;
  std::vector<std::pair<size_t,size_t>> state_pairs_;
  std::vector<rknn_tensor_mem*> input_mems_, output_mems_;
};

TensorMap zero_state(MultiModel& model, const std::string& primary_name) {
  TensorMap state;
  if (model.native_state()) { model.reset_native_state(); return state; }
  for (const auto& attr : model.input_attrs()) {
    const std::string name(attr.name);
    if (name != primary_name) state.emplace(name, Bytes(attr.size, 0));
  }
  return state;
}

void update_state(const MultiModel& model, const std::string& primary_output, TensorMap& state) {
  if (model.native_state()) return;
  for (const auto& attr : model.output_attrs()) {
    const std::string output_name(attr.name);
    if (output_name == primary_output) continue;
    const std::string suffix = "_out";
    require(output_name.size() > suffix.size() &&
                output_name.compare(output_name.size() - suffix.size(), suffix.size(), suffix) == 0,
            "Unexpected state output: " + output_name);
    const std::string input_name = output_name.substr(0, output_name.size() - suffix.size());
    state[input_name] = model.output(output_name);
  }
}

float dot128(const float* a, const float* b) {
#ifdef FUNCODEC_USE_NEON
  float32x4_t sum0 = vdupq_n_f32(0.0f);
  float32x4_t sum1 = sum0, sum2 = sum0, sum3 = sum0;
  for (size_t index = 0; index < kDim; index += 16) {
    sum0 = vfmaq_f32(sum0, vld1q_f32(a + index), vld1q_f32(b + index));
    sum1 = vfmaq_f32(sum1, vld1q_f32(a + index + 4), vld1q_f32(b + index + 4));
    sum2 = vfmaq_f32(sum2, vld1q_f32(a + index + 8), vld1q_f32(b + index + 8));
    sum3 = vfmaq_f32(sum3, vld1q_f32(a + index + 12), vld1q_f32(b + index + 12));
  }
  return vaddvq_f32(vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3)));
#else
  float sum = 0.0f;
  for (size_t index = 0; index < kDim; ++index) sum += a[index] * b[index];
  return sum;
#endif
}

struct QuantizedFrame {
  std::vector<float> latent;
  uint16_t codes[kCodebooks] = {};
};

#ifdef FUNCODEC_USE_NEON
// Four independent codeword distances share the same residual loads. Keep
// each dot product's four-accumulator reduction order identical to dot128.
void dot128x4(const float* a, const float* b, float* out) {
  float32x4_t sums[4][4];
  for (auto& candidate : sums) for (auto& sum : candidate) sum = vdupq_n_f32(0.0f);
  for (size_t dimension = 0; dimension < kDim; dimension += 16) {
    for (size_t group = 0; group < 4; ++group) {
      const auto residual = vld1q_f32(a + dimension + group * 4);
      for (size_t candidate = 0; candidate < 4; ++candidate)
        sums[candidate][group] = vfmaq_f32(sums[candidate][group], residual,
          vld1q_f32(b + candidate * kDim + dimension + group * 4));
    }
  }
  for (size_t candidate = 0; candidate < 4; ++candidate)
    out[candidate] = vaddvq_f32(vaddq_f32(vaddq_f32(sums[candidate][0], sums[candidate][1]),
                                       vaddq_f32(sums[candidate][2], sums[candidate][3])));
}
#endif

QuantizedFrame quantize_frame(const std::vector<float>& input,
                              const std::vector<float>& codebooks,
                              const std::vector<float>& book_norms) {
  require(input.size() == kDim, "Expected one 128-D latent frame");
  QuantizedFrame result;
  result.latent.assign(kDim, 0.0f);
  std::vector<float> residual = input;
  for (size_t book = 0; book < kCodebooks; ++book) {
    const float residual_norm = dot128(residual.data(), residual.data());
    float best_distance = std::numeric_limits<float>::infinity();
    size_t best_index = 0;
#ifdef FUNCODEC_USE_NEON
    static const bool batch_rvq = std::getenv("FUNCODEC_BATCH_RVQ") != nullptr;
    if (batch_rvq) {
      for (size_t entry = 0; entry < kEntries; entry += 4) {
        float dots[4];
        dot128x4(residual.data(), &codebooks[(book * kEntries + entry) * kDim], dots);
        for (size_t lane = 0; lane < 4; ++lane) {
          const float distance = residual_norm - 2.0f * dots[lane] + book_norms[book * kEntries + entry + lane];
          if (distance < best_distance) { best_distance = distance; best_index = entry + lane; }
        }
      }
    } else
#endif
    for (size_t entry = 0; entry < kEntries; ++entry) {
      const float* candidate = &codebooks[(book * kEntries + entry) * kDim];
      const float distance = residual_norm - 2.0f * dot128(residual.data(), candidate) +
                             book_norms[book * kEntries + entry];
      if (distance < best_distance) {
        best_distance = distance;
        best_index = entry;
      }
    }
    result.codes[book] = static_cast<uint16_t>(best_index);
    const float* selected = &codebooks[(book * kEntries + best_index) * kDim];
    for (size_t dimension = 0; dimension < kDim; ++dimension) {
      residual[dimension] -= selected[dimension];
      result.latent[dimension] += selected[dimension];
    }
  }
  return result;
}

struct FrameTiming {
  std::string stem;
  size_t frame_index = 0;
  bool flush = false;
  double preprocess_ms = 0.0;
  double encoder_api_ms = 0.0;
  double encoder_run_ms = 0.0;
  double rvq_ms = 0.0;
  double decoder_api_ms = 0.0;
  double decoder_run_ms = 0.0;
  double postprocess_ms = 0.0;
  double closed_loop_ms = 0.0;
  uint16_t code0 = 0;
  uint16_t code1 = 0;
};

struct FileTiming {
  std::string stem;
  size_t input_samples = 0;
  size_t input_frames = 0;
  size_t flush_frames = 0;
  double wall_ms = 0.0;
};

struct Stats {
  size_t count = 0;
  double mean_ms = 0.0;
  double median_ms = 0.0;
  double p95_ms = 0.0;
  double min_ms = 0.0;
  double max_ms = 0.0;
};

double percentile(const std::vector<double>& sorted, double fraction) {
  require(!sorted.empty(), "Cannot calculate percentile of empty values");
  const double position = fraction * static_cast<double>(sorted.size() - 1);
  const size_t lower = static_cast<size_t>(std::floor(position));
  const size_t upper = static_cast<size_t>(std::ceil(position));
  const double weight = position - static_cast<double>(lower);
  return sorted[lower] * (1.0 - weight) + sorted[upper] * weight;
}

Stats calculate_stats(std::vector<double> values) {
  Stats result;
  result.count = values.size();
  if (values.empty()) return result;
  result.mean_ms = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
  std::sort(values.begin(), values.end());
  result.median_ms = percentile(values, 0.50);
  result.p95_ms = percentile(values, 0.95);
  result.min_ms = values.front();
  result.max_ms = values.back();
  return result;
}

void write_stats(std::ostream& output, const Stats& stats) {
  output << "{\"count\":" << stats.count << ",\"mean_ms\":" << stats.mean_ms
         << ",\"median_ms\":" << stats.median_ms << ",\"p95_ms\":" << stats.p95_ms
         << ",\"min_ms\":" << stats.min_ms << ",\"max_ms\":" << stats.max_ms << "}";
}

struct Options {
  fs::path input_dir, input_file, output_dir, output_file;
  fs::path encoder, decoder, assets, report, frame_csv, file_csv;
  bool use_calibration = true;
};

Options parse_options(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; index += 2) {
    require(index + 1 < argc, "Missing option value");
    const std::string key(argv[index]);
    const fs::path value(argv[index + 1]);
    if (key == "--input-dir") options.input_dir = value;
    else if (key == "--input") options.input_file = value;
    else if (key == "--output-dir") options.output_dir = value;
    else if (key == "--output") options.output_file = value;
    else if (key == "--encoder") options.encoder = value;
    else if (key == "--decoder") options.decoder = value;
    else if (key == "--assets") options.assets = value;
    else if (key == "--report") options.report = value;
    else if (key == "--frame-csv") options.frame_csv = value;
    else if (key == "--file-csv") options.file_csv = value;
    else if (key == "--use-calibration") options.use_calibration = (value.string() != "0");
    else throw std::runtime_error("Unknown option: " + key);
  }
  require((!options.input_dir.empty()) != (!options.input_file.empty()),
          "Use exactly one of --input-dir or --input");
  require((!options.output_dir.empty()) != (!options.output_file.empty()),
          "Use exactly one of --output-dir or --output");
  require(!options.encoder.empty() && !options.decoder.empty() && !options.assets.empty() &&
              !options.report.empty() && !options.frame_csv.empty() && !options.file_csv.empty(),
          "Required option missing");
  return options;
}

#ifndef FUNCODEC_LIBRARY_ONLY
int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    if (!options.output_dir.empty()) fs::create_directories(options.output_dir);
    else fs::create_directories(options.output_file.parent_path());
    fs::create_directories(options.report.parent_path());
    fs::create_directories(options.frame_csv.parent_path());
    fs::create_directories(options.file_csv.parent_path());

    const auto codebooks = read_floats(options.assets / "codebooks_q2_f32le.bin",
                                       kCodebooks * kEntries * kDim);
    auto latent_scale = read_floats(options.assets / "latent_scale_f32le.bin", kDim);
    auto latent_bias = read_floats(options.assets / "latent_bias_f32le.bin", kDim);
    if (!options.use_calibration) {
      std::fill(latent_scale.begin(), latent_scale.end(), 1.0f);
      std::fill(latent_bias.begin(), latent_bias.end(), 0.0f);
    }
    std::vector<float> book_norms(kCodebooks * kEntries);
    for (size_t book = 0; book < kCodebooks; ++book) {
      for (size_t entry = 0; entry < kEntries; ++entry) {
        const float* vector = &codebooks[(book * kEntries + entry) * kDim];
        book_norms[book * kEntries + entry] = dot128(vector, vector);
      }
    }

    const auto load_start = Clock::now();
    MultiModel encoder(options.encoder);
    MultiModel decoder(options.decoder);
    const double model_load_ms = elapsed_ms(load_start, Clock::now());
    require(encoder.input_attrs().size() == 13 && encoder.output_attrs().size() == 13,
            "Encoder must expose 1 data tensor and 12 states (native zero-delay82k)");
    require(decoder.input_attrs().size() == 13 && decoder.output_attrs().size() == 13,
            "Decoder must expose 1 data tensor and 12 states");

    std::vector<fs::path> inputs;
    if (!options.input_file.empty()) {
      inputs.push_back(options.input_file);
    } else {
      for (const auto& entry : fs::directory_iterator(options.input_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".wav") inputs.push_back(entry.path());
      }
      std::sort(inputs.begin(), inputs.end());
    }
    require(!inputs.empty(), "No WAV files found");

    std::vector<FrameTiming> frame_rows;
    std::vector<FileTiming> file_rows;
    const auto batch_start = Clock::now();

    for (size_t file_index = 0; file_index < inputs.size(); ++file_index) {
      const Wav wav = read_wav(inputs[file_index]);
      const size_t input_frames = (wav.samples.size() + kFrameSamples - 1) / kFrameSamples;
      TensorMap encoder_state = zero_state(encoder, "audio_frame");
      TensorMap decoder_state = zero_state(decoder, "quantized_latent");
      std::vector<float> decoded;
      decoded.reserve((input_frames + kTailFrames) * kFrameSamples);
      const auto file_start = Clock::now();

      for (size_t frame_index = 0; frame_index < input_frames + kTailFrames; ++frame_index) {
        const bool flush = frame_index >= input_frames;
        const auto closed_start = Clock::now();
        const auto preprocess_start = closed_start;
        std::vector<float> audio_frame(kFrameSamples, 0.0f);
        if (!flush) {
          const size_t offset = frame_index * kFrameSamples;
          const size_t count = std::min(kFrameSamples, wav.samples.size() - offset);
          std::copy_n(wav.samples.data() + offset, count, audio_frame.data());
        }
        TensorMap& encoder_inputs = encoder_state;
        encoder_inputs["audio_frame"] = floats_to_native(audio_frame, encoder.input_attr("audio_frame"));
        const auto preprocess_end = Clock::now();

        const InferTiming encoder_timing = encoder.infer(encoder_inputs);
        auto latent = native_to_floats(encoder.output("latent"), encoder.output_attr("latent"));
        require(latent.size() == kDim, "Encoder must emit one 128-D frame");
        update_state(encoder, "latent", encoder_state);
        for (size_t dimension = 0; dimension < kDim; ++dimension) {
          latent[dimension] = latent[dimension] * latent_scale[dimension] + latent_bias[dimension];
        }

        const auto rvq_start = Clock::now();
        static const char* rvq_cpu_env = std::getenv("FUNCODEC_RVQ_CPU");
        cpu_set_t original_affinity;
        int original_cpu = -1;
        if (rvq_cpu_env) {
          require(sched_getaffinity(0, sizeof(original_affinity), &original_affinity) == 0,
                  "Cannot read thread affinity");
          original_cpu = sched_getcpu();
          cpu_set_t rvq_affinity;
          CPU_ZERO(&rvq_affinity);
          const int rvq_cpu = std::stoi(rvq_cpu_env);
          require(rvq_cpu >= 0 && rvq_cpu < CPU_SETSIZE && CPU_ISSET(rvq_cpu, &original_affinity),
                  "Requested RVQ CPU is not allowed");
          CPU_SET(rvq_cpu, &rvq_affinity);
          require(sched_setaffinity(0, sizeof(rvq_affinity), &rvq_affinity) == 0,
                  "Cannot set RVQ CPU affinity");
        }
        const QuantizedFrame quantized = quantize_frame(latent, codebooks, book_norms);
        if (rvq_cpu_env) {
          cpu_set_t return_affinity;
          CPU_ZERO(&return_affinity);
          CPU_SET(original_cpu, &return_affinity);
          require(sched_setaffinity(0, sizeof(return_affinity), &return_affinity) == 0,
                  "Cannot return to original CPU");
          require(sched_setaffinity(0, sizeof(original_affinity), &original_affinity) == 0,
                  "Cannot restore original affinity");
        }
        const auto rvq_end = Clock::now();

        TensorMap& decoder_inputs = decoder_state;
        decoder_inputs["quantized_latent"] =
            floats_to_native(quantized.latent, decoder.input_attr("quantized_latent"));
        const InferTiming decoder_timing = decoder.infer(decoder_inputs);
        auto pcm_frame = native_to_floats(decoder.output("pcm_frame"), decoder.output_attr("pcm_frame"));
        require(pcm_frame.size() == kFrameSamples, "Decoder must emit one 320-sample frame");
        update_state(decoder, "pcm_frame", decoder_state);

        const auto postprocess_start = Clock::now();
        decoded.insert(decoded.end(), pcm_frame.begin(), pcm_frame.end());
        const auto closed_end = Clock::now();
        frame_rows.push_back({inputs[file_index].stem().string(), frame_index, flush,
                              elapsed_ms(preprocess_start, preprocess_end),
                              encoder_timing.api_ms, encoder_timing.run_ms,
                              elapsed_ms(rvq_start, rvq_end),
                              decoder_timing.api_ms, decoder_timing.run_ms,
                              elapsed_ms(postprocess_start, closed_end),
                              elapsed_ms(closed_start, closed_end),
                              quantized.codes[0], quantized.codes[1]});
      }

      const double file_wall_ms = elapsed_ms(file_start, Clock::now());
      require(decoded.size() >= kDelaySamples + wav.samples.size(), "Decoded stream is too short after delay crop");
      std::vector<float> cropped(decoded.begin() + kDelaySamples,
                                 decoded.begin() + kDelaySamples + wav.samples.size());
      const fs::path output_path = !options.output_file.empty()
                                       ? options.output_file
                                       : options.output_dir / (inputs[file_index].stem().string() + ".wav");
      write_wav(output_path, cropped);
      file_rows.push_back({inputs[file_index].stem().string(), wav.samples.size(), input_frames,
                           kTailFrames, file_wall_ms});
      if ((file_index + 1) % 10 == 0 || file_index + 1 == inputs.size()) {
        std::cout << "Processed " << (file_index + 1) << "/" << inputs.size() << "\n";
      }
    }

    const double batch_wall_seconds = elapsed_ms(batch_start, Clock::now()) / 1000.0;
    std::ofstream frame_csv(options.frame_csv);
    frame_csv << "stem,frame_index,is_flush,preprocess_ms,encoder_api_ms,encoder_run_ms,rvq_ms,"
                 "decoder_api_ms,decoder_run_ms,postprocess_ms,closed_loop_ms,codebook0,codebook1\n";
    frame_csv << std::setprecision(12);
    for (const auto& row : frame_rows) {
      frame_csv << row.stem << ',' << row.frame_index << ',' << (row.flush ? 1 : 0) << ','
                << row.preprocess_ms << ',' << row.encoder_api_ms << ',' << row.encoder_run_ms << ','
                << row.rvq_ms << ',' << row.decoder_api_ms << ',' << row.decoder_run_ms << ','
                << row.postprocess_ms << ',' << row.closed_loop_ms << ','
                << row.code0 << ',' << row.code1 << '\n';
    }

    std::ofstream file_csv(options.file_csv);
    file_csv << "stem,input_samples,input_frames,flush_frames,audio_ms,wall_ms,end_of_utterance_rtf\n";
    file_csv << std::setprecision(12);
    for (const auto& row : file_rows) {
      const double audio_ms = static_cast<double>(row.input_samples) * 1000.0 / kSampleRate;
      file_csv << row.stem << ',' << row.input_samples << ',' << row.input_frames << ','
               << row.flush_frames << ',' << audio_ms << ',' << row.wall_ms << ','
               << row.wall_ms / audio_ms << '\n';
    }

    auto collect = [&](auto selector, bool include_flush, bool steady_only) {
      std::vector<double> values;
      for (const auto& row : frame_rows) {
        if (!include_flush && row.flush) continue;
        if (steady_only && (row.flush || row.frame_index < kTailFrames)) continue;
        values.push_back(selector(row));
      }
      return calculate_stats(values);
    };
    const auto closed = [](const FrameTiming& row) { return row.closed_loop_ms; };
    const auto encoder_api = [](const FrameTiming& row) { return row.encoder_api_ms; };
    const auto encoder_run = [](const FrameTiming& row) { return row.encoder_run_ms; };
    const auto rvq = [](const FrameTiming& row) { return row.rvq_ms; };
    const auto decoder_api = [](const FrameTiming& row) { return row.decoder_api_ms; };
    const auto decoder_run = [](const FrameTiming& row) { return row.decoder_run_ms; };
    const Stats input_closed = collect(closed, false, false);
    const Stats steady_closed = collect(closed, false, true);

    std::ofstream report(options.report);
    report << std::setprecision(12);
    report << "{\n"
           << "  \"passed\":true,\n"
           << "  \"implementation\":\"RKNN C API / C++17 stateful streaming\",\n"
           << "  \"input_count\":" << inputs.size() << ",\n"
           << "  \"sample_rate\":" << kSampleRate << ",\n"
           << "  \"frame_samples\":" << kFrameSamples << ",\n"
           << "  \"frame_ms\":" << kFrameMs << ",\n"
           << "  \"tail_flush_frames\":" << kTailFrames << ",\n"
           << "  \"fixed_delay_samples\":" << kDelaySamples << ",\n"
           << "  \"algorithmic_delay_ms\":" << static_cast<double>(kDelaySamples) * 1000.0 / kSampleRate << ",\n"
           << "  \"nominal_bitrate_bps\":500,\n"
           << "  \"use_latent_calibration\":" << (options.use_calibration ? "true" : "false") << ",\n"
           << "  \"model_load_ms\":" << model_load_ms << ",\n"
           << "  \"batch_wall_seconds\":" << batch_wall_seconds << ",\n"
           << "  \"bound_io\":" << (std::getenv("FUNCODEC_BOUND_IO") ? "true" : "false") << ",\n"
           << "  \"native_state_pingpong\":" << (std::getenv("FUNCODEC_NATIVE_STATE") ? "true" : "false") << ",\n"
           << "  \"native_flat_io\":" << (std::getenv("FUNCODEC_FLAT_NATIVE") ? "true" : "false") << ",\n"
           << "  \"shared_weight_dual_context\":" << (std::getenv("FUNCODEC_NATIVE_DUP_CONTEXT") ? "true" : "false") << ",\n"
           << "  \"sram_requested\":" << (std::getenv("FUNCODEC_SRAM") ? "true" : "false") << ",\n"
           << "  \"batch_rvq\":" << (std::getenv("FUNCODEC_BATCH_RVQ") ? "true" : "false") << ",\n"
           << "  \"timing_scope\":\"per 40 ms frame; API includes run and host IO; bound mode uses persistent mapped buffers\",\n"
           << "  \"input_frames\":{\n";
    report << "    \"encoder_api\":"; write_stats(report, collect(encoder_api, false, false));
    report << ",\n    \"encoder_run\":"; write_stats(report, collect(encoder_run, false, false));
    report << ",\n    \"rvq_host\":"; write_stats(report, collect(rvq, false, false));
    report << ",\n    \"decoder_api\":"; write_stats(report, collect(decoder_api, false, false));
    report << ",\n    \"decoder_run\":"; write_stats(report, collect(decoder_run, false, false));
    report << ",\n    \"closed_loop\":"; write_stats(report, input_closed);
    report << "\n  },\n  \"steady_input_frames_after_8_frame_warmup\":{\n";
    report << "    \"closed_loop\":"; write_stats(report, steady_closed);
    report << "\n  },\n  \"all_invocations_including_flush\":{\n";
    report << "    \"closed_loop\":"; write_stats(report, collect(closed, true, false));
    report << "\n  },\n"
           << "  \"processing_rtf_from_input_frame_mean\":" << input_closed.mean_ms / kFrameMs << ",\n"
           << "  \"speed_realtime_multiple_from_input_frame_mean\":" << kFrameMs / input_closed.mean_ms << ",\n"
           << "  \"p95_meets_40ms_deadline\":" << (input_closed.p95_ms < kFrameMs ? "true" : "false") << "\n"
           << "}\n";

    std::cout << std::fixed << std::setprecision(3)
              << "40 ms stream: mean=" << input_closed.mean_ms << " ms, p95=" << input_closed.p95_ms
              << " ms, speed=" << kFrameMs / input_closed.mean_ms << "x realtime, deadline="
              << (input_closed.p95_ms < kFrameMs ? "PASS" : "FAIL") << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << "\n";
    return 1;
  }
}
#endif
