CXX := clang++
OBJCXX := clang++
METAL := xcrun -sdk macosx metal
METALLIB := xcrun -sdk macosx metallib

CXXFLAGS := -std=c++20 -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Inative -Isrc
OBJCXXFLAGS := -std=c++20 -O3 -mcpu=native -fobjc-arc -Wall -Wextra -Wno-unused-parameter -Inative
LDFLAGS := -framework Metal -framework Foundation -lpthread

.PHONY: all metallib dylib clean

all: build/nemochonk-test build/libnemochonk_metal.dylib

metallib: build/nemochonk.metallib

build:
	mkdir -p build

build/nemochonk.air: metal/kernels_nemochonk.metal metal/common.metal | build
	$(METAL) -std=metal4.0 -O3 -Imetal -c metal/kernels_nemochonk.metal -o $@

build/prefill.air: metal/kernels_prefill.metal metal/common.metal | build
	$(METAL) -std=metal4.0 -O3 -Imetal -c metal/kernels_prefill.metal -o $@

build/nemochonk.metallib: build/nemochonk.air build/prefill.air
	$(METALLIB) $^ -o $@

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(OBJCXX) $(OBJCXXFLAGS) -c native/metal_bridge.mm -o $@

build/nemochonk-test: src/test_main.cpp src/config.hpp src/weights.hpp src/kv_cache.hpp src/sampler.hpp src/prefix_cache.hpp src/engine.hpp build/metal_bridge.o
	$(CXX) $(CXXFLAGS) src/test_main.cpp build/metal_bridge.o -o $@ $(LDFLAGS)

build/libnemochonk_metal.dylib: src/c_api.cpp src/config.hpp src/weights.hpp src/kv_cache.hpp src/sampler.hpp src/prefix_cache.hpp src/engine.hpp build/metal_bridge.o
	$(CXX) $(CXXFLAGS) -shared -fPIC src/c_api.cpp build/metal_bridge.o -o $@ $(LDFLAGS)

clean:
	rm -rf build/*
