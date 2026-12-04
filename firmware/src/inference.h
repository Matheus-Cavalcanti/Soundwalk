#ifndef SOUNDWALK_INFERENCE_H
#define SOUNDWALK_INFERENCE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define SOUNDWALK_SAMPLE_RATE 16000U
#define SOUNDWALK_HOP_SAMPLES (SOUNDWALK_SAMPLE_RATE / 2U)
#define SOUNDWALK_CONTEXT_SECONDS 3U

#ifdef __cplusplus
extern "C" {
#endif

int soundwalk_inference_init(void);
int soundwalk_inference_self_test(void);
int soundwalk_pcm_self_test(void);
void soundwalk_classify_window(const int16_t *pcm, uint32_t skipped_windows, bool starts_new_history);
void soundwalk_live_reset(void);
void soundwalk_live_push(const int16_t *pcm, size_t count);

#ifdef __cplusplus
}
#endif

#endif
