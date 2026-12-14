# All torch-extension sources now live under src/: the merged Bindings.cpp
# (learned + transform + lz4 registrations) and DietGpu.cpp (bulk ANS/float).
add_library(dietgpu SHARED
  src/DietGpu.cpp
  src/Bindings.cpp
)
add_dependencies(dietgpu
  gpu_float_compress
  gpu_learned
  gpu_transform
  gpu_lz4
)
target_link_libraries(dietgpu PRIVATE
  gpu_float_compress
  gpu_learned
  gpu_transform
  gpu_lz4
  glog::glog
  ${TORCH_LIBRARIES}
)
target_include_directories(dietgpu PRIVATE
  $<BUILD_INTERFACE:${dietgpu_SOURCE_DIR}>
  "${TORCH_INCLUDE_DIRS}"
)

# C ABI library over the torch-free core: what plain C/C++ consumers link
# against (include/dietgpu/dietgpu.h). No torch dependency, so it can also be
# consumed from non-Python runtimes and other language bindings.
add_library(dietgpu_c SHARED
  src/CApi.cpp
)
target_link_libraries(dietgpu_c PRIVATE
  gpu_ans
  gpu_float_compress
  gpu_learned
  gpu_lz4
  dietgpu_utils
  glog::glog
)
target_include_directories(dietgpu_c PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_include_directories(dietgpu_c PRIVATE
  $<BUILD_INTERFACE:${dietgpu_SOURCE_DIR}>
)

if(DIETGPU_BUILD_TESTS)
  # A plain C consumer: proves the installed header + library are usable
  # without torch or C++ (compile-only in GPU-less CI, runs on a GPU host).
  add_executable(capi_test src/CApiTest.c)
  target_link_libraries(capi_test dietgpu_c ${CUDA_LIBRARIES})
  target_include_directories(capi_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDA_INCLUDE_DIRS}
  )
  set_target_properties(capi_test PROPERTIES LINKER_LANGUAGE CXX)
  add_test(NAME capi_test COMMAND capi_test)
endif()
