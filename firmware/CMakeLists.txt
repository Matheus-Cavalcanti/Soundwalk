cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(soundwalk_capture LANGUAGES C)

set(audio_app "${ZEPHYR_NRF_MODULE_DIR}/applications/nrf5340_audio")
target_include_directories(app PRIVATE "${audio_app}/src/drivers")
target_compile_definitions(app PRIVATE CONFIG_AUDIO_SAMPLE_RATE_16000_HZ=1)
target_sources(app PRIVATE src/main.c "${audio_app}/src/drivers/cs47l63_comm.c")
