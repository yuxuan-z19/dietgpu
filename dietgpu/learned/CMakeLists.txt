add_library(gpu_learned SHARED
  GpuLearnedTable.cu
  GpuLearnedRans.cu
  GpuLearnedTans.cu
)
add_dependencies(gpu_learned
  dietgpu_utils
)
target_include_directories(gpu_learned PUBLIC
 $<BUILD_INTERFACE:${dietgpu_SOURCE_DIR}>
)
target_link_libraries(gpu_learned PUBLIC
  dietgpu_utils
)
target_link_libraries(gpu_learned PRIVATE
  glog::glog
)
target_compile_options(gpu_learned PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:
  --generate-line-info
>)

get_property(GLOBAL_CUDA_ARCHITECTURES GLOBAL PROPERTY CUDA_ARCHITECTURES)
set_target_properties(gpu_learned PROPERTIES
  CUDA_ARCHITECTURES "${GLOBAL_CUDA_ARCHITECTURES}"
  LINKER_LANGUAGE CXX
)

if(DIETGPU_BUILD_TESTS)
  add_executable(learned_test LearnedTest.cu)
  target_link_libraries(learned_test
    gpu_learned
    gtest_main
  )
  gtest_discover_tests(learned_test)
  set_target_properties(learned_test PROPERTIES
    CUDA_ARCHITECTURES "${GLOBAL_CUDA_ARCHITECTURES}"
    LINKER_LANGUAGE CXX
  )
endif()