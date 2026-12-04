#include <string.h>

#include <zephyr/kernel.h>

#include "inference.h"

K_SEM_DEFINE(window_ready, 0, 1);
K_SEM_DEFINE(window_available, 1, 1);

static int16_t pcm_ring[SOUNDWALK_SAMPLE_RATE];
static struct {
	int16_t pcm[SOUNDWALK_SAMPLE_RATE];
	uint32_t skipped_windows;
	bool starts_new_history;
} inference_window;
static size_t write_index;
static size_t samples_until_prediction = SOUNDWALK_SAMPLE_RATE;
static uint32_t skipped_windows;
static bool start_new_history = true;

static void classify_audio(void *unused_1, void *unused_2, void *unused_3)
{
	ARG_UNUSED(unused_1);
	ARG_UNUSED(unused_2);
	ARG_UNUSED(unused_3);
	while (true) {
		k_sem_take(&window_ready, K_FOREVER);
		soundwalk_classify_window(inference_window.pcm, inference_window.skipped_windows,
					 inference_window.starts_new_history);
		k_sem_give(&window_available);
	}
}

K_THREAD_DEFINE(classifier, 4096, classify_audio, NULL, NULL, NULL, 7, 0, 0);

void soundwalk_live_reset(void)
{
	write_index = 0;
	samples_until_prediction = SOUNDWALK_SAMPLE_RATE;
	start_new_history = true;
}

static void queue_latest_window(void)
{
	if (k_sem_take(&window_available, K_NO_WAIT) != 0) {
		++skipped_windows;
		start_new_history = true;
		return;
	}

	/* The oldest sample in the full ring is at the next write position. */
	const size_t first_part = ARRAY_SIZE(pcm_ring) - write_index;
	memcpy(inference_window.pcm, &pcm_ring[write_index], first_part * sizeof(*pcm_ring));
	memcpy(&inference_window.pcm[first_part], pcm_ring, write_index * sizeof(*pcm_ring));
	inference_window.skipped_windows = skipped_windows;
	inference_window.starts_new_history = start_new_history;
	start_new_history = false;
	k_sem_give(&window_ready);
}

void soundwalk_live_push(const int16_t *pcm, size_t count)
{
	for (size_t index = 0; index < count; ++index) {
		pcm_ring[write_index++] = pcm[index];
		if (write_index == ARRAY_SIZE(pcm_ring)) {
			write_index = 0;
		}
		if (--samples_until_prediction == 0) {
			samples_until_prediction = SOUNDWALK_HOP_SAMPLES;
			queue_latest_window();
		}
	}
}
