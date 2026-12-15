# Codec500

Stateful 8 kHz speech codec inference and edge integration. Each 40 ms frame carries two 10-bit indices.



Run `python -m pip install -r requirements.txt`. Model assets are separate from the source-only release. Arrange the separately obtained assets as:

```
models/
  assets/codebooks_q2_f32le.bin
  onnx_flat/funcodec_weightnorm500_encoder_step40ms_fp16.onnx
  onnx_flat/funcodec_weightnorm500_decoder_step40ms_fp16.onnx
```

```bash
python src/codec500.py --models models --input native8k_mono.wav --output decoded.wav
```

Input is mono 8 kHz PCM16 or floating-point WAV. The driver saves a reconstructed floating-point WAV and packed FC36 bitstream. It preserves graph states, adds only terminal frame-completion padding, and removes no output-head samples. Exported filenames retain their historical `fp16` suffix; graph input types determine the ONNX driver dtype. The RKNN deployment uses FP16 neural execution and FP32 host RVQ. 

The ONNX driver has been checked for syntax and bit packing only. Inference requires separate compatible weights and codebooks. Training code is outside this release.

# RK3588 build notes

The archived board experiment used RK3588/aarch64, openEuler 24.03, RKNN C API, and models converted with RKNN Toolkit2 2.5.0. Install the compatible Rockchip runtime/SDK, provide `rknn_api.h` and `librknnrt.so`, and use the available C++17 compiler on the board.

Example file-benchmark build (adapt the SDK path):

```bash
g++ -O3 -std=c++17 -DFUNCODEC_USE_NEON -I /path/to/rknn/include src/edge/codec_core.cpp -L /path/to/rknn/lib -lrknnrt -o codec_benchmark
./codec_benchmark --input native8k.wav --output decoded.wav --encoder models/rknn/funcodec_weightnorm500_encoder_step40ms_fp16.rknn --decoder models/rknn/funcodec_weightnorm500_decoder_step40ms_fp16.rknn --assets models/assets --report summary.json --frame-csv frames.csv --file-csv files.csv
```

This build command documents the source dependencies; it was not re-executed on an RK3588 during paper preparation.  WebRTC factory and file-peer sources are integration components for an external matching WebRTC build; the package does not contain WebRTC's full build tree. The C++ streaming container and Python FC36 file container are different formats and must not be interchanged blindly.

The model's `latent_scale_f32le.bin` values are all 1 and `latent_bias_f32le.bin` all 0. No additional learned latent calibration is used in the measured assets.
