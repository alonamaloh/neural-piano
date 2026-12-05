# Minimal plugin host for testing the built VST3 without a DAW (loads it like a host does).
cmake_minimum_required(VERSION 3.22)
project(HostTest VERSION 0.1.0)
set(CMAKE_CXX_STANDARD 17)
add_subdirectory(../build/_deps/juce-src juce)
juce_add_console_app(HostTest PRODUCT_NAME "HostTest")
target_sources(HostTest PRIVATE main.cpp)
target_compile_definitions(HostTest PRIVATE JUCE_PLUGINHOST_VST3=1 JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)
target_link_libraries(HostTest PRIVATE juce::juce_audio_processors juce::juce_audio_formats juce::juce_audio_utils
                      PUBLIC juce::juce_recommended_config_flags)
