#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>

#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/schema/schema_generated.h>

#ifdef CONFIG_SOUNDWALK_LIVE
#include <dsp/transform_functions.h>
#endif

#include "inference.h"
#include "model_data.h"

LOG_MODULE_REGISTER(soundwalk_inference, LOG_LEVEL_INF);

namespace {
constexpr int kAllowedError = 1;
alignas(16) uint8_t tensor_arena[32 * 1024];
tflite::MicroInterpreter *model_runner;
TfLiteTensor *model_input;
const TfLiteTensor *model_output;

template <size_t N>
bool tensor_matches(const TfLiteTensor *tensor, const int (&shape)[N], size_t byte_count)
{
	return tensor != nullptr && tensor->type == kTfLiteInt8 && tensor->bytes == byte_count &&
	       tensor->dims->size == static_cast<int>(N) &&
	       std::equal(shape, shape + N, tensor->dims->data);
}

int max_int8_error(const int8_t *actual, const int8_t *expected, size_t count)
{
	int max_error = 0;
	for (size_t i = 0; i < count; ++i) {
		max_error = std::max(max_error, std::abs(actual[i] - expected[i]));
	}
	return max_error;
}

#ifdef CONFIG_SOUNDWALK_LIVE
static_assert(kFftLength == 512);
static_assert(ARRAY_SIZE(kReferencePcm) == SOUNDWALK_SAMPLE_RATE);
static_assert((SOUNDWALK_SAMPLE_RATE - ARRAY_SIZE(kWindow)) / kFrameStep + 1 == kInputShape[1]);
static_assert(ARRAY_SIZE(kMelFirstBin) == kInputShape[2]);

constexpr size_t kContextSamples = SOUNDWALK_CONTEXT_SECONDS * SOUNDWALK_SAMPLE_RATE;
static_assert(kContextSamples >= SOUNDWALK_SAMPLE_RATE);
static_assert((kContextSamples - SOUNDWALK_SAMPLE_RATE) % SOUNDWALK_HOP_SAMPLES == 0);
constexpr size_t kHistoryWindows = 1 + (kContextSamples - SOUNDWALK_SAMPLE_RATE) / SOUNDWALK_HOP_SAMPLES;
int8_t score_history[kHistoryWindows][ARRAY_SIZE(kClassNames)];
size_t next_score_slot;
size_t score_history_count;

arm_rfft_fast_instance_f32 fft;
float fft_input[kFftLength];
float fft_output[kFftLength];
float power[kFftLength / 2 + 1];

void quantized_log_mel(const int16_t *pcm)
{
	const float input_scale = model_input->params.scale;
	const int32_t input_zero = model_input->params.zero_point;
	int8_t *features = model_input->data.int8;

	for (int frame = 0; frame < kInputShape[1]; ++frame) {
		const int16_t *samples = &pcm[frame * kFrameStep];
		for (size_t i = 0; i < ARRAY_SIZE(kWindow); ++i) {
			fft_input[i] = (samples[i] / 32768.0f) * kWindow[i];
		}
		std::fill(fft_input + ARRAY_SIZE(kWindow), fft_input + kFftLength, 0.0f);
		arm_rfft_fast_f32(&fft, fft_input, fft_output, 0);
		/* CMSIS packs DC and Nyquist in the first pair of floats. */
		power[0] = fft_output[0] * fft_output[0] * kInvWindowGain;
		power[kFftLength / 2] = fft_output[1] * fft_output[1] * kInvWindowGain;
		for (size_t bin = 1; bin < kFftLength / 2; ++bin) {
			const float re = fft_output[2 * bin];
			const float im = fft_output[2 * bin + 1];
			power[bin] = (re * re + im * im) * kInvWindowGain;
		}

		for (size_t band = 0; band < ARRAY_SIZE(kMelFirstBin); ++band) {
			float energy = 0.0f;
			size_t bin = kMelFirstBin[band];
			for (size_t weight = kMelOffsets[band]; weight < kMelOffsets[band + 1]; ++weight) {
				energy += power[bin++] * kMelWeights[weight];
			}
			const float db = 10.0f * std::log10(std::max(energy, 1e-12f));
			const float value = std::clamp(db, kFloorDb, 0.0f) / -kFloorDb + 1.0f;
			const long quantized = std::lrint(value / input_scale) + input_zero;
			*features++ = static_cast<int8_t>(std::clamp(quantized, -128L, 127L));
		}
	}
}
#endif
} // namespace

int soundwalk_inference_init(void)
{
	const auto *model = tflite::GetModel(kModelData);
	if (model->version() != TFLITE_SCHEMA_VERSION) {
		LOG_ERR("Versão de FlatBuffer TFLite incompatível: %u", model->version());
		return -EINVAL;
	}

	static tflite::MicroMutableOpResolver<6> resolver;
	if (resolver.AddAveragePool2D() != kTfLiteOk || resolver.AddConv2D() != kTfLiteOk ||
	    resolver.AddDepthwiseConv2D() != kTfLiteOk || resolver.AddFullyConnected() != kTfLiteOk ||
	    resolver.AddMean() != kTfLiteOk || resolver.AddReshape() != kTfLiteOk) {
		LOG_ERR("Falha no registro dos operadores TFLite Micro");
		return -EINVAL;
	}

	static tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, sizeof(tensor_arena));
	if (interpreter.AllocateTensors() != kTfLiteOk) {
		LOG_ERR("Falha ao alocar os tensores do modelo %s", kModelName);
		return -ENOMEM;
	}

	model_input = interpreter.input(0);
	model_output = interpreter.output(0);
	if (!tensor_matches(model_input, kInputShape, sizeof(kInputData)) ||
	    !tensor_matches(model_output, kOutputShape, sizeof(kExpectedOutput)) ||
	    model_input->params.scale <= 0.0f) {
		LOG_ERR("As formas ou os tipos dos tensores não correspondem à referência");
		return -EINVAL;
	}
	model_runner = &interpreter;
	return 0;
}

#ifdef CONFIG_SOUNDWALK_INFERENCE_SELF_TEST
int soundwalk_inference_self_test(void)
{
	std::memcpy(model_input->data.int8, kInputData, sizeof(kInputData));
	const uint32_t start = k_cycle_get_32();
	if (model_runner->Invoke() != kTfLiteOk) {
		LOG_ERR("Falha ao executar o modelo %s", kModelName);
		return -EIO;
	}
	const uint32_t elapsed_us = k_cyc_to_us_floor32(k_cycle_get_32() - start);

	for (size_t index = 0; index < ARRAY_SIZE(kExpectedOutput); ++index) {
		LOG_INF("%s: placa=%d PC=%d", kClassNames[index], model_output->data.int8[index],
			kExpectedOutput[index]);
	}

	const int max_error = max_int8_error(model_output->data.int8, kExpectedOutput,
					    ARRAY_SIZE(kExpectedOutput));
	LOG_INF("Modelo %s: Invoke=%u us | arena=%zu/%zu B | erro max.=%d int8", kModelName,
		elapsed_us, model_runner->arena_used_bytes(), sizeof(tensor_arena), max_error);
	if (max_error > kAllowedError) {
		LOG_ERR("Autoteste int8 FALHOU (tolerância %d)", kAllowedError);
		return -EIO;
	}
	LOG_INF("Autoteste int8 OK (tolerância %d)", kAllowedError);
	return 0;
}
#endif

#ifdef CONFIG_SOUNDWALK_LIVE
int soundwalk_pcm_self_test(void)
{
	if (arm_rfft_fast_init_512_f32(&fft) != ARM_MATH_SUCCESS) {
		LOG_ERR("Falha ao configurar a FFT para o log-mel");
		return -EINVAL;
	}
	quantized_log_mel(kReferencePcm);
	const int input_error = max_int8_error(model_input->data.int8, kInputData, ARRAY_SIZE(kInputData));
	if (model_runner->Invoke() != kTfLiteOk) {
		LOG_ERR("Falha ao executar a CNN no autoteste PCM");
		return -EIO;
	}
	const int output_error = max_int8_error(model_output->data.int8, kExpectedOutput,
					       ARRAY_SIZE(kExpectedOutput));
	LOG_INF("Autoteste PCM: erro max. log-mel=%d int8 | CNN=%d int8 | arena=%zu B",
		input_error, output_error, model_runner->arena_used_bytes());
	return (input_error <= kAllowedError && output_error <= kAllowedError) ? 0 : -EIO;
}

void soundwalk_classify_window(const int16_t *pcm, uint32_t skipped_windows, bool starts_new_history)
{
	const uint32_t start = k_cycle_get_32();
	quantized_log_mel(pcm);
	const uint32_t features_done = k_cycle_get_32();
	const TfLiteStatus status = model_runner->Invoke();
	const uint32_t inference_done = k_cycle_get_32();
	if (starts_new_history || status != kTfLiteOk) {
		next_score_slot = 0;
		score_history_count = 0;
	}
	if (status != kTfLiteOk) {
		LOG_ERR("Falha na inferência ao vivo");
		return;
	}
	std::memcpy(score_history[next_score_slot], model_output->data.int8, sizeof(score_history[0]));
	next_score_slot = (next_score_slot + 1) % kHistoryWindows;
	if (score_history_count < kHistoryWindows) {
		++score_history_count;
		if (score_history_count < kHistoryWindows) {
			return;
		}
	}

	/* All scores share an affine int8 scale. Comparing sums preserves the mean's ranking. */
	int32_t score_sums[ARRAY_SIZE(kClassNames)]{};
	for (const auto &scores : score_history) {
		for (size_t category = 0; category < ARRAY_SIZE(kClassNames); ++category) {
			score_sums[category] += scores[category];
		}
	}
	const auto *best = std::max_element(score_sums, score_sums + ARRAY_SIZE(score_sums));
	const int32_t mean_score = *best / static_cast<int32_t>(kHistoryWindows);
	const uint32_t finished = k_cycle_get_32();
	LOG_INF("Cena: %s | score=%d | contexto=%u s | log-mel=%u us | CNN=%u us | total=%u us | descartadas=%u",
		kClassNames[best - score_sums], mean_score, SOUNDWALK_CONTEXT_SECONDS,
		k_cyc_to_us_floor32(features_done - start), k_cyc_to_us_floor32(inference_done - features_done),
		k_cyc_to_us_floor32(finished - start), skipped_windows);
}
#endif
