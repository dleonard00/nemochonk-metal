CXX := clang++
OBJCXX := clang++
METAL := xcrun -sdk macosx metal
METALLIB := xcrun -sdk macosx metallib

CXXFLAGS := -std=c++20 -O3 -mcpu=native -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Inative -Isrc
OBJCXXFLAGS := -std=c++20 -O3 -mcpu=native -fobjc-arc -Wall -Wextra -Wno-unused-parameter -Inative
LDFLAGS := -framework Metal -framework Foundation -lpthread

HAS_METAL := $(shell xcrun --find metal >/dev/null 2>&1 && echo 1 || echo 0)

.PHONY: all metallib http dylib clean

ifeq ($(HAS_METAL),1)
all: build/nemochonk.metallib build/nemochonk-test build/libnemochonk_metal.dylib build/nemochonk-http
else
all: build/nemochonk-test build/libnemochonk_metal.dylib build/nemochonk-http
endif

metallib: build/nemochonk.metallib
http: build/nemochonk-http

build:
	mkdir -p build

build/nemochonk.air: metal/kernels_nemochonk.metal metal/common.metal | build
	$(METAL) -std=metal4.1 -O3 -ffast-math -Imetal -c metal/kernels_nemochonk.metal -o $@

build/prefill.air: metal/kernels_prefill.metal metal/common.metal | build
	$(METAL) -std=metal4.1 -O3 -ffast-math -Imetal -c metal/kernels_prefill.metal -o $@

build/r3.air: metal/kernels_r3.metal metal/common.metal | build
	$(METAL) -std=metal4.1 -O3 -ffast-math -Imetal -c metal/kernels_r3.metal -o $@

build/r4.air: metal/kernels_r4.metal metal/common.metal | build
	$(METAL) -std=metal4.1 -O3 -ffast-math -Imetal -c metal/kernels_r4.metal -o $@

build/r5.air: metal/kernels_r5.metal metal/common.metal | build
	$(METAL) -std=metal4.1 -O3 -ffast-math -Imetal -c metal/kernels_r5.metal -o $@

build/r6.air: metal/kernels_r6.metal metal/common.metal | build
	$(METAL) -std=metal4.1 -O3 -ffast-math -Imetal -c metal/kernels_r6.metal -o $@

build/r7.air: metal/kernels_r7.metal metal/common.metal | build
	$(METAL) -std=metal4.1 -O3 -ffast-math -Imetal -c metal/kernels_r7.metal -o $@

build/r8.air: metal/kernels_r8.metal metal/common.metal | build
	$(METAL) -std=metal4.1 -O3 -ffast-math -Imetal -c metal/kernels_r8.metal -o $@

build/r9.air: metal/kernels_r9.metal metal/common.metal | build
	$(METAL) -std=metal4.1 -O3 -ffast-math -Imetal -c metal/kernels_r9.metal -o $@

build/r10.air: metal/kernels_r10.metal metal/common.metal | build
	$(METAL) -std=metal4.1 -O3 -ffast-math -Imetal -c metal/kernels_r10.metal -o $@

build/nemochonk.metallib: build/nemochonk.air build/prefill.air build/r3.air build/r4.air build/r5.air build/r6.air build/r7.air build/r8.air build/r9.air build/r10.air
	$(METALLIB) $^ -o $@

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(OBJCXX) $(OBJCXXFLAGS) -c native/metal_bridge.mm -o $@

build/nemochonk-test: src/test_main.cpp src/config.hpp src/weights.hpp src/kv_cache.hpp src/sampler.hpp src/prefix_cache.hpp src/engine.hpp build/metal_bridge.o
	$(CXX) $(CXXFLAGS) src/test_main.cpp build/metal_bridge.o -o $@ $(LDFLAGS)

build/libnemochonk_metal.dylib: src/c_api.cpp src/config.hpp src/weights.hpp src/kv_cache.hpp src/sampler.hpp src/prefix_cache.hpp src/engine.hpp build/metal_bridge.o
	$(CXX) $(CXXFLAGS) -shared -fPIC src/c_api.cpp build/metal_bridge.o -o $@ $(LDFLAGS)

build/nemochonk-http: src/http_server.cpp src/tekken_detok.hpp src/config.hpp src/weights.hpp src/kv_cache.hpp src/sampler.hpp src/prefix_cache.hpp src/engine.hpp build/metal_bridge.o
	$(CXX) $(CXXFLAGS) src/http_server.cpp build/metal_bridge.o -o $@ $(LDFLAGS)

clean:
	rm -rf build/*
