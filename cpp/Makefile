CXXFLAGS = -O3 -march=native -mavx2 -mfma -mf16c -std=c++17 -Wall -Wextra -fno-math-errno

all: piano piano16 libpiano.so chain chain16

piano: piano.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< -pthread

piano16: piano.cpp
	$(CXX) $(CXXFLAGS) -DWEIGHTS_FP16 -o $@ $< -pthread

libpiano.so: piano.cpp
	$(CXX) $(CXXFLAGS) -DPIANO_LIB -fPIC -shared -o $@ $< -pthread

chain: chain.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

chain16: chain.cpp
	$(CXX) $(CXXFLAGS) -DWEIGHTS_FP16 -o $@ $<

np_live: np_live.cpp
	$(CXX) $(CXXFLAGS) -Ithird_party/simde -o $@ $< -pthread -lasound
