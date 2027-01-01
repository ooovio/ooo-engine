# ooo-engine Makefile — zero-dependency fast parallel build
# Uses explicit Xcode toolchain + macOS SDK paths so sandboxed builds succeed cleanly.

UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  XCODE_DEV := /Applications/Xcode.app/Contents/Developer
  ifneq ($(wildcard $(XCODE_DEV)/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++),)
    CC      := $(XCODE_DEV)/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang
    CXX     := $(XCODE_DEV)/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++
    SDKROOT := $(XCODE_DEV)/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
  else
    CC      := clang
    CXX     := clang++
    SDKROOT := $(shell xcrun --show-sdk-path)
  endif
  SYSROOT_FLAGS := -isysroot $(SDKROOT)
  PLATFORM_LDFLAGS := -framework Metal -weak_framework MetalFX -weak_framework GameController -framework QuartzCore -framework Cocoa -framework CoreGraphics -framework ImageIO -framework Foundation -framework AudioToolbox -framework AVFoundation -framework CoreMedia -framework CoreVideo -lsqlite3 -lz
  SHLIB_EXT := dylib
  SHLIB_FLAGS := -dynamiclib -install_name @rpath/libooo.dylib
  RPATH_FLAGS := -Wl,-rpath,@executable_path
else
  CC  := clang
  CXX := clang++
  SYSROOT_FLAGS := -D_POSIX_C_SOURCE=200809L
  PLATFORM_LDFLAGS := -lsqlite3 -lz -ldl -lpthread
  SHLIB_EXT := so
  SHLIB_FLAGS := -shared -fPIC
  RPATH_FLAGS := -Wl,-rpath,\$$ORIGIN
endif

USE_CUDA   ?= 0
USE_VULKAN ?= 0
NVCC       ?= nvcc

BUILD_DIR  := build
OBJ_DIR    := $(BUILD_DIR)/obj
ABI_HEADER := $(BUILD_DIR)/generated/ooo_engine_abi.h
ABI_INPUTS := $(shell find include/ue -type f \( -name '*.h' -o -name '*.hpp' \)) include/ooo/rhi.h include/ooo/uuid7.h include/ooo/material_compiler.h src/tools/ooo_uht.cpp scripts/gen_engine_abi.py

INCLUDES         := -Iinclude -Iinclude/ue -I$(BUILD_DIR)/generated
PREFIX_MAP_FLAGS := -ffile-prefix-map=$(CURDIR)=.
CFLAGS           := -O2 -std=c11 -MMD -MP -Wall -Wextra -Wno-unused-parameter -fPIC $(SYSROOT_FLAGS) $(PREFIX_MAP_FLAGS) $(INCLUDES)
CXXFLAGS         := -O2 -std=c++20 -MMD -MP -Wall -Wextra -Wno-unused-parameter -fPIC $(SYSROOT_FLAGS) $(PREFIX_MAP_FLAGS) $(INCLUDES)
OBJCXXFLAGS := $(CXXFLAGS) -fobjc-arc

ifeq ($(USE_CUDA),1)
  CXXFLAGS += -DOOO_ENABLE_CUDA=1
  PLATFORM_LDFLAGS += -lcudart -lcuda
endif

ifeq ($(USE_VULKAN),1)
  CXXFLAGS += -DOOO_ENABLE_VULKAN=1
  PLATFORM_LDFLAGS += -lvulkan
endif

CORE_C_SRCS := \
	src/core/uuid7.c \
	src/core/blake3.c \
	src/third_party/monocypher/monocypher.c

CORE_CPP_SRCS := \
	src/core/telemetry.cpp \
	src/core/gc.cpp \
	src/core/job_system.cpp \
	$(wildcard src/core/core_runtime.cpp) \
	$(wildcard src/assets/*.cpp) \
	$(wildcard src/audio/*.cpp) \
	$(wildcard src/ui/*.cpp) \
	$(wildcard src/ai/*.cpp) \
	$(wildcard src/net/*.cpp) \
	$(wildcard src/physics/*.cpp) \
	$(wildcard src/engine/*.cpp) \
	$(wildcard src/rhi/*.cpp) \
	$(wildcard src/rhi/cuda/*.cpp) \
	src/rhi/dx12/rhi_dx12.cpp \
	src/rhi/vulkan/rhi_vulkan.cpp \
	$(wildcard src/tools/ooo_uht.cpp) \
	$(wildcard src/tools/ooo_build.cpp) \
	$(wildcard src/tools/hot_reload.cpp) \
	$(wildcard src/tools/agent_api.cpp) \
	$(wildcard src/tools/mcp_server.cpp)

ifeq ($(UNAME_S),Darwin)
  OBJCPP_SRCS := $(wildcard src/rhi/metal/*.mm) $(wildcard src/engine/*.mm)
else
  OBJCPP_SRCS :=
  CORE_CPP_SRCS += src/rhi/linux/window_linux.cpp
endif

ifeq ($(USE_CUDA),1)
  CUDA_SRCS := $(wildcard src/rhi/cuda/kernels/*.cu)
else
  CUDA_SRCS :=
endif

LIB_OBJS := \
	$(patsubst src/%.c,$(OBJ_DIR)/%.o,$(CORE_C_SRCS)) \
	$(patsubst src/%.cpp,$(OBJ_DIR)/%.o,$(CORE_CPP_SRCS)) \
	$(patsubst src/%.mm,$(OBJ_DIR)/%.o,$(OBJCPP_SRCS)) \
	$(patsubst src/%.cu,$(OBJ_DIR)/%.cu.o,$(CUDA_SRCS))

CLI_SRCS := $(wildcard src/tools/ooo_cli.cpp)
CLI_OBJS := $(patsubst src/%.cpp,$(OBJ_DIR)/%.o,$(CLI_SRCS))

TEST_SRCS := $(wildcard tests/*.cpp)
TEST_OBJS := $(patsubst tests/%.cpp,$(OBJ_DIR)/tests/%.o,$(TEST_SRCS))

LIB_TARGET  := $(BUILD_DIR)/libooo.$(SHLIB_EXT)
CLI_TARGET  := $(BUILD_DIR)/ooo
TEST_TARGET := $(BUILD_DIR)/ooo-tests

ifeq ($(UNAME_S),Darwin)
  HAS_METAL_TOOLCHAIN := $(shell xcrun -sdk macosx --find metal >/dev/null 2>&1 && xcrun -sdk macosx metal --version >/dev/null 2>&1 && echo 1 || echo 0)
  ifeq ($(HAS_METAL_TOOLCHAIN),1)
    METALLIB_TARGET := $(BUILD_DIR)/ooo_metal.metallib
  endif
endif

.PHONY: all lib cli tests run-tests validate-shaders check-hygiene clean

all: $(LIB_TARGET) $(METALLIB_TARGET) $(TEST_TARGET) $(if $(CLI_SRCS),$(CLI_TARGET))

lib: $(LIB_TARGET) $(METALLIB_TARGET)

cli: $(CLI_TARGET)

tests: $(TEST_TARGET)

run-tests: $(TEST_TARGET)
	./$(TEST_TARGET)

validate-shaders:
ifeq ($(UNAME_S),Darwin)
	xcrun -sdk macosx metal -std=metal3.0 -Wall -I src/rhi/metal/shaders -c src/rhi/metal/shaders/ooo_metal.metal -o $(BUILD_DIR)/ooo_metal_check.air && rm -f $(BUILD_DIR)/ooo_metal_check.air
endif
	@VALIDATOR=""; \
	if [ -x third_party/vulkan/bin/glslangValidator ]; then VALIDATOR="third_party/vulkan/bin/glslangValidator"; \
	elif command -v glslangValidator >/dev/null 2>&1; then VALIDATOR="glslangValidator"; fi; \
	if [ -n "$$VALIDATOR" ]; then \
		python3 -c 'import re, subprocess, sys; val = sys.argv[1]; src = open("src/rhi/vulkan/shaders/ooo_vulkan.glsl").read(); stages = sorted(set(re.findall(r"OOO_STAGE_LIVE_[A-Z0-9_]+", src))); fail = [s for s in stages if subprocess.run([val, "-V", "--target-env", "vulkan1.3", "-S", "vert" if s.endswith("_VS") else ("frag" if s.endswith("_FS") else ("task" if s.endswith("_TS") else ("mesh" if s.endswith("_MS") else "comp"))), "-D"+s, "src/rhi/vulkan/shaders/ooo_vulkan.glsl", "-o", "/tmp/ooo_vk_check.spv"], capture_output=True).returncode != 0]; print(f"Vulkan 1.3 GLSL stages passed: {len(stages)-len(fail)}/{len(stages)}"); sys.exit(1 if fail else 0)' "$$VALIDATOR" && rm -f /tmp/ooo_vk_check.spv; \
	else \
		echo "glslangValidator not found; skipping Vulkan GLSL validation"; \
	fi

check-hygiene:
	python3 scripts/check_public_hygiene.py --run-self-test
	python3 scripts/check_public_hygiene.py --scan-repo
	@echo "Hygiene check passed: 0 trademark matches, 0 hardcoded user paths."

$(ABI_HEADER): $(ABI_INPUTS)
	@mkdir -p $(dir $@)
	python3 scripts/gen_engine_abi.py --root . --out $@

$(OBJ_DIR)/tools/ooo_build.o: $(ABI_HEADER)

$(OBJ_DIR)/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: src/%.mm
	@mkdir -p $(dir $@)
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

$(OBJ_DIR)/%.cu.o: src/%.cu
	@mkdir -p $(dir $@)
	$(NVCC) -O2 -std=c++17 -Xcompiler -fPIC -Iinclude -c $< -o $@

$(OBJ_DIR)/tests/%.o: tests/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/ooo_metal.metallib: src/rhi/metal/shaders/ooo_metal.metal src/rhi/metal/shaders/ooo_metal_common.metal
	@mkdir -p $(dir $@)
	xcrun -sdk macosx metal -std=metal3.0 -O2 -ffast-math -I src/rhi/metal/shaders -c src/rhi/metal/shaders/ooo_metal.metal -o $(BUILD_DIR)/ooo_metal.air
	xcrun -sdk macosx metallib $(BUILD_DIR)/ooo_metal.air -o $@
	@rm -f $(BUILD_DIR)/ooo_metal.air

$(LIB_TARGET): $(LIB_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(SYSROOT_FLAGS) $(SHLIB_FLAGS) $^ $(PLATFORM_LDFLAGS) -o $@

$(CLI_TARGET): $(CLI_OBJS) $(LIB_TARGET)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(CLI_OBJS) -L$(BUILD_DIR) -looo $(RPATH_FLAGS) $(PLATFORM_LDFLAGS) -o $@

$(TEST_TARGET): $(TEST_OBJS) $(LIB_TARGET)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(TEST_OBJS) -L$(BUILD_DIR) -looo $(RPATH_FLAGS) $(PLATFORM_LDFLAGS) -o $@

clean:
	rm -rf $(BUILD_DIR)

-include $(LIB_OBJS:.o=.d) $(CLI_OBJS:.o=.d) $(TEST_OBJS:.o=.d)
