#ifndef FUNCODEC_C_BRIDGE_H
#define FUNCODEC_C_BRIDGE_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// No STL, ownership or exceptions cross this interface. One handle per stream.
void* fc_encoder_create(const char* root);
void* fc_decoder_create(const char* root);
int fc_encode(void* encoder, const int16_t pcm[320], uint8_t packet[3]);
int fc_decode(void* decoder, const uint8_t packet[3], int16_t pcm[320]);
void fc_encoder_destroy(void* encoder);
void fc_decoder_destroy(void* decoder);
const char* fc_last_error(void);
#ifdef __cplusplus
}
#endif
#endif
