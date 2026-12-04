cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(soundwalk_capture LANGUAGES C)

set(audio_app "${ZEPHYR_NRF_MODULE_DIR}/applications/nrf5340_audio")
target_include_directories(app PRIVATE "${audio_app}/src/drivers")
target_compile_definitions(app PRIVATE CONFIG_AUDIO_SAMPLE_RATE_16000_HZ=1)
target_sources(app PRIVATE src/main.c "${audio_app}/src/drivers/cs47l63_comm.c")

if(CONFIG_SOUNDWALK_INFERENCE_SELF_TEST OR CONFIG_SOUNDWALK_LIVE)
  set(SOUNDWALK_TEST_DATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../build/soundwalk-model"
      CACHE PATH "Directory with the generated model_data.h")
  if(NOT EXISTS "${SOUNDWALK_TEST_DATA_DIR}/model_data.h")
    message(FATAL_ERROR "Generate model_data.h with ml/export_firmware_self_test.py before building")
  endif()
  target_include_directories(app PRIVATE "${SOUNDWALK_TEST_DATA_DIR}")
  target_sources(app PRIVATE src/inference.cpp)
endif()

if(CONFIG_SOUNDWALK_LIVE)
  target_sources(app PRIVATE src/live_audio.c)
endif()
