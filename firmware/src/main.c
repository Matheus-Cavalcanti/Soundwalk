#include <stdlib.h>

#include <zephyr/device.h>
#include <zephyr/drivers/pinctrl.h>
#include <zephyr/irq.h>
#include <zephyr/kernel.h>
#include <zephyr/logging/log.h>
#include <zephyr/sys/atomic.h>
#include <nrfx_clock.h>
#include <nrfx_i2s.h>

#include "cs47l63_comm.h"
#include "cs47l63_reg_conf.h"
#include "inference.h"

LOG_MODULE_REGISTER(soundwalk, LOG_LEVEL_INF);

#define I2S_NODE DT_NODELABEL(i2s0)
#define BLOCK_MS 10U
#define BLOCK_FRAMES (SOUNDWALK_SAMPLE_RATE * BLOCK_MS / 1000U)
#define BLOCKS_PER_REPORT (1000U / BLOCK_MS)

/* Clock net and I2S timing from the nRF5340 Audio DK reference application. */
#define AUDIO_CLOCK_12_288_MHZ 0x9BA6
#define AUDIO_MCK_DIV_2 0x66666000

PINCTRL_DT_DEFINE(I2S_NODE);

struct pcm_block {
	/* Each 32-bit DMA word contains one stereo frame with two 16-bit samples. */
	uint32_t frames[BLOCK_FRAMES];
#ifdef CONFIG_SOUNDWALK_LIVE
	uint32_t sequence;
#endif
};

K_MSGQ_DEFINE(pcm_queue, sizeof(struct pcm_block), 8, 4);

static struct pcm_block dma[2];
static uint32_t *next_dma = dma[1].frames;
static nrfx_i2s_t i2s = NRFX_I2S_INSTANCE(0);
static cs47l63_t codec;
static atomic_t lost_blocks;
#ifdef CONFIG_SOUNDWALK_LIVE
static uint32_t next_sequence;
#endif

static void on_i2s_event(const nrfx_i2s_buffers_t *released, uint32_t status)
{
	if (!(status & NRFX_I2S_STATUS_NEXT_BUFFERS_NEEDED)) {
		return;
	}
	if (released == NULL) {
		atomic_inc(&lost_blocks);
#ifdef CONFIG_SOUNDWALK_LIVE
		++next_sequence;
#endif
	} else if (released->p_rx_buffer != NULL) {
		next_dma = released->p_rx_buffer;
		/* The DMA pointer addresses the first member of its owning block. */
		struct pcm_block *completed = (void *)next_dma;
#ifdef CONFIG_SOUNDWALK_LIVE
		completed->sequence = next_sequence++;
#endif
		if (k_msgq_put(&pcm_queue, completed, K_NO_WAIT) != 0) {
			atomic_inc(&lost_blocks);
		}
	}

	const nrfx_i2s_buffers_t buffers = {
		.p_rx_buffer = next_dma,
		.buffer_size = BLOCK_FRAMES,
	};
	if (nrfx_i2s_next_buffers_set(&i2s, &buffers) != NRFX_SUCCESS) {
		atomic_inc(&lost_blocks);
	}
}

static int write_codec_settings(const uint32_t registers[][2], size_t count)
{
	for (size_t index = 0; index < count; ++index) {
		uint32_t address = registers[index][0];
		uint32_t value = registers[index][1];

		if (address == SPI_BUSY_WAIT) {
			k_busy_wait(value);
			continue;
		}
		int err = cs47l63_write_reg(&codec, address, value);
		if (err != 0) {
			return err;
		}
	}
	return 0;
}

static int codec_init(void)
{
	int err = cs47l63_comm_init(&codec);
	if (err != 0) {
		return err;
	}
	err = write_codec_settings(soft_reset, ARRAY_SIZE(soft_reset));
	if (err != 0) {
		return err;
	}
	codec.state = CS47L63_STATE_STANDBY;

	const struct {
		const uint32_t (*registers)[2];
		size_t count;
	} settings[] = {
		{ clock_configuration, ARRAY_SIZE(clock_configuration) },
		{ GPIO_configuration, ARRAY_SIZE(GPIO_configuration) },
		{ asp1_enable, ARRAY_SIZE(asp1_enable) },
		{ pdm_mic_enable_configure, ARRAY_SIZE(pdm_mic_enable_configure) },
		{ FLL_toggle, ARRAY_SIZE(FLL_toggle) },
	};
	for (size_t index = 0; index < ARRAY_SIZE(settings); ++index) {
		err = write_codec_settings(settings[index].registers, settings[index].count);
		if (err != 0) {
			return err;
		}
	}
	return 0;
}

static int capture_init(void)
{
	const nrfx_i2s_config_t config = {
		.skip_gpio_cfg = true,
		.skip_psel_cfg = true,
		.irq_priority = DT_IRQ(I2S_NODE, priority),
		.mode = NRF_I2S_MODE_MASTER,
		.format = NRF_I2S_FORMAT_I2S,
		.alignment = NRF_I2S_ALIGN_LEFT,
		.ratio = NRF_I2S_RATIO_384X,
		.mck_setup = AUDIO_MCK_DIV_2,
		.sample_width = NRF_I2S_SWIDTH_16BIT,
		.channels = NRF_I2S_CHANNELS_STEREO,
		.clksrc = NRF_I2S_CLKSRC_ACLK,
	};

	nrfx_clock_hfclkaudio_config_set(AUDIO_CLOCK_12_288_MHZ);
	nrf_clock_event_clear(NRF_CLOCK, NRF_CLOCK_EVENT_HFCLKAUDIOSTARTED);
	nrf_clock_task_trigger(NRF_CLOCK, NRF_CLOCK_TASK_HFCLKAUDIOSTART);
	const int64_t deadline = k_uptime_get() + 100;
	while (!nrf_clock_event_check(NRF_CLOCK, NRF_CLOCK_EVENT_HFCLKAUDIOSTARTED)) {
		if (k_uptime_get() >= deadline) {
			LOG_ERR("HFCLKAUDIO não iniciou em 100 ms");
			return -ETIMEDOUT;
		}
		k_sleep(K_MSEC(1));
	}

	int err = pinctrl_apply_state(PINCTRL_DT_DEV_CONFIG_GET(I2S_NODE), PINCTRL_STATE_DEFAULT);
	if (err != 0) {
		return err;
	}
	IRQ_CONNECT(DT_IRQN(I2S_NODE), DT_IRQ(I2S_NODE, priority), nrfx_isr, nrfx_i2s_0_irq_handler, 0);
	irq_enable(DT_IRQN(I2S_NODE));
	return nrfx_i2s_init(&i2s, &config, on_i2s_event) == NRFX_SUCCESS ? 0 : -EIO;
}

int main(void)
{
	static struct pcm_block block;
	LOG_INF("Soundwalk: boot do núcleo de aplicação");
#if defined(CONFIG_SOUNDWALK_INFERENCE_SELF_TEST) || defined(CONFIG_SOUNDWALK_LIVE)
	const bool model_ready = soundwalk_inference_init() == 0;
#endif
#ifdef CONFIG_SOUNDWALK_INFERENCE_SELF_TEST
	if (model_ready && soundwalk_inference_self_test() != 0) {
		LOG_ERR("O autoteste de inferência falhou");
	}
#endif
#ifdef CONFIG_SOUNDWALK_LIVE
	static int16_t mono[BLOCK_FRAMES];
	uint32_t expected_sequence = 0;
	const bool live_ready = model_ready && soundwalk_pcm_self_test() == 0;
	if (live_ready) {
		LOG_INF("Classificação ao vivo: contexto de %u s, inferências de 1 s a cada 500 ms",
			SOUNDWALK_CONTEXT_SECONDS);
	} else {
		LOG_ERR("Classificação ao vivo indisponível; verifique o autoteste PCM");
	}
#endif
	LOG_INF("Configurando clock de áudio e I2S");
	int err = capture_init();
	if (err != 0) {
		LOG_ERR("Falha na configuração I2S: %d", err);
		return err;
	}
	LOG_INF("Configurando o codec CS47L63 e o microfone PDM");
	err = codec_init();
	if (err != 0) {
		LOG_ERR("Falha no codec CS47L63: %d", err);
		return err;
	}
	const nrfx_i2s_buffers_t first = {
		.p_rx_buffer = dma[0].frames,
		.buffer_size = BLOCK_FRAMES,
	};
	LOG_INF("Iniciando a transferência I2S");
	if (nrfx_i2s_start(&i2s, &first, 0) != NRFX_SUCCESS) {
		LOG_ERR("Falha ao iniciar I2S");
		return -EIO;
	}
	LOG_INF("Soundwalk: captura PCM16, %u Hz", SOUNDWALK_SAMPLE_RATE);

	uint32_t blocks = 0;
	uint32_t peak[2] = {0};
	int64_t interval_start = k_uptime_get();
	while (true) {
		if (k_msgq_get(&pcm_queue, &block, K_SECONDS(1)) != 0) {
			LOG_ERR("I2S sem amostras; blocos perdidos=%ld", (long)atomic_get(&lost_blocks));
#ifdef CONFIG_SOUNDWALK_LIVE
			soundwalk_live_reset();
#endif
			blocks = 0;
			peak[0] = 0;
			peak[1] = 0;
			interval_start = k_uptime_get();
			continue;
		}
		for (size_t frame = 0; frame < BLOCK_FRAMES; ++frame) {
			uint32_t word = block.frames[frame];
			int32_t left = (int16_t)word;
			int32_t right = (int16_t)(word >> 16);
			peak[0] = MAX(peak[0], (uint32_t)abs(left));
			peak[1] = MAX(peak[1], (uint32_t)abs(right));
#ifdef CONFIG_SOUNDWALK_LIVE
			mono[frame] = (int16_t)left;
#endif
		}
#ifdef CONFIG_SOUNDWALK_LIVE
		if (live_ready) {
			if (block.sequence != expected_sequence) {
				soundwalk_live_reset();
			}
			expected_sequence = block.sequence + 1;
			soundwalk_live_push(mono, ARRAY_SIZE(mono));
		}
#endif
		if (++blocks == BLOCKS_PER_REPORT) {
			const int64_t now = k_uptime_get();
			LOG_INF("%u amostras/canal em %lld ms | picos PCM L=%u R=%u | perdidos=%ld",
				blocks * BLOCK_FRAMES, (long long)(now - interval_start),
				peak[0], peak[1], (long)atomic_get(&lost_blocks));
			blocks = 0;
			peak[0] = 0;
			peak[1] = 0;
			interval_start = now;
		}
	}
}
