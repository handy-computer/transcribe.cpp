# transcribe-stream-bench: streaming latency / throughput measurement for a
# model and a set of WAVs (100 ms packets, realtime or fast pacing). Links
# against the public transcribe ABI and the shared WAV loader in
# transcribe-common-example. See main.cpp for the metric definitions.

add_executable(transcribe-stream-bench
    main.cpp
)

target_link_libraries(transcribe-stream-bench
    PRIVATE
        transcribe
        transcribe-common-example
)

transcribe_apply_warnings(transcribe-stream-bench)

set_target_properties(transcribe-stream-bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
