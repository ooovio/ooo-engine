# Contributing to ooovio-engine

We follow strict Software Development Life Cycle (SDLC) standards across every change.

## Engineering Standards

1. **ID-Based Lookups Only**: Always key and resolve actors, components, assets, materials, and subsystems via RFC 9562 `Uuid7` identifiers — never by human-readable names.
2. **Clean-Room Naming**: Do not introduce third-party trademarked subsystem names. Create original `ooovio` / `Vio*` names for engine subsystems and features.
3. **No Partial Implementations or Legacy Fallbacks**: Implement features end-to-end and remove dead/legacy fallback paths when refactoring.
4. **Cross-Platform Portability**: Never commit hardcoded machine or home-directory paths or prebuilt platform binaries. Use `ooovio_test::ArtifactDir()` and environment-variable overrides in tests.
5. **Compatibility Surface Discipline**: Keep native engine code in `include/ooovio/` and `src/`. Avoid unnecessary edits to `include/ue/`.
6. **Tests Required**: Every behavioral change or new subsystem must add or update unit tests under `tests/`.

## Required Pre-Commit Verification Checklist

Before pushing any change, run and verify all of the following with **0 warnings and 0 errors**:

```sh
# 1. Clean parallel build (Makefile + CMake)
make -j
cmake -B build_cmake -DCMAKE_BUILD_TYPE=Release && cmake --build build_cmake -j && rm -rf build_cmake

# 2. Validate GPU shaders (Metal 3 -Wall + all 46 live Vulkan 1.3 GLSL stages)
make validate-shaders

# 3. Run the full unit test suite (305+ tests)
./build/ooovio test

# 4. Verify live MCP server startup and tool registry
printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}\n' | ./build/ooovio mcp --headless

# 5. Verify zero trademark terms and zero hardcoded local paths
make check-hygiene
```
