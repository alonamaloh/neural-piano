# Neural Piano: the oscillator piano engine (cpp/engine48.h) as an AU / VST3 / standalone instrument.
#   cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release -j
# JUCE is fetched at configure time. The engine's vector code is AVX2 on x86 and NEON via SIMDe on ARM.
cmake_minimum_required(VERSION 3.22)
project(NeuralPiano VERSION 0.1.0)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)
FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 9.0.6 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(JUCE)

set(FORMATS VST3 Standalone)
if(APPLE)
    list(APPEND FORMATS AU)
endif()

juce_add_plugin(NeuralPiano
    COMPANY_NAME "Neural Piano"
    BUNDLE_ID "org.neuralpiano.plugin"
    PLUGIN_MANUFACTURER_CODE Nrpn
    PLUGIN_CODE Npn1
    FORMATS ${FORMATS}
    PRODUCT_NAME "Neural Piano"
    IS_SYNTH TRUE
    NEEDS_MIDI_INPUT TRUE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    COPY_PLUGIN_AFTER_BUILD TRUE
    AU_MAIN_TYPE kAudioUnitType_MusicDevice
    VST3_CATEGORIES Instrument Piano)

juce_generate_juce_header(NeuralPiano)
juce_add_binary_data(NeuralPianoModels SOURCES models/ko.bin models/res.bin)

target_sources(NeuralPiano PRIVATE Source/PluginProcessor.cpp)
target_include_directories(NeuralPiano PRIVATE ../cpp ../cpp/third_party/simde)
target_compile_definitions(NeuralPiano PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(NeuralPiano PRIVATE -mavx2 -mfma -mf16c)
endif()
target_link_libraries(NeuralPiano
    PRIVATE NeuralPianoModels juce::juce_audio_utils juce::juce_audio_processors
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_lto_flags)

# Speed test without a DAW:  build/np_bench models/ko.bin models/res.bin ../midi/chopin_events.bin /tmp/out.wav 48000 --block 512 --seconds 60 [--fp32]
add_executable(np_bench ../cpp/test_core.cpp)
target_include_directories(np_bench PRIVATE ../cpp ../cpp/third_party/simde)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(np_bench PRIVATE -mavx2 -mfma -mf16c)
endif()
if(NOT MSVC)
    target_compile_options(np_bench PRIVATE -O3)
endif()
