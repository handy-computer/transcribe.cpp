# transcribe-cli routes a DIARIZE model to the diarize path and prints speaker
# segments for the 2-speaker oracle mix, writes them with -o, honours --repeat,
# refuses --batch, and with --stream-chunk-ms (at a --diar-preset) prints
# updates and writes the same segments as the run. Gated on
# TRANSCRIBE_SORTFORMER_GGUF (reported as skipped).

if("$ENV{TRANSCRIBE_SORTFORMER_GGUF}" STREQUAL "")
    message("SKIP: TRANSCRIBE_SORTFORMER_GGUF not set")
    return()
endif()

file(REMOVE_RECURSE "${TEST_DIR}")
file(MAKE_DIRECTORY "${TEST_DIR}")
set(_output "${TEST_DIR}/segments.txt")

execute_process(
    COMMAND "${CLI}" -q --backend cpu -m "$ENV{TRANSCRIBE_SORTFORMER_GGUF}" -o "${_output}" "${WAV}"
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err)
if(NOT rc EQUAL 0)
    message(FATAL_ERROR "transcribe-cli exited ${rc}\n${out}\n${err}")
endif()
if(NOT out MATCHES "speaker segments: [1-9].*S2")
    message(FATAL_ERROR "unexpected output:\n${out}")
endif()
file(READ "${_output}" written)
if(NOT written MATCHES "^\\[ +0\\.[0-9]+ -> +[0-9.]+\\] S[0-9].*S2\n$")
    message(FATAL_ERROR "-o wrote unexpected segments:\n${written}")
endif()

file(WRITE "${TEST_DIR}/list.txt" "${WAV}\n")
execute_process(
    COMMAND "${CLI}" -q --backend cpu -m "$ENV{TRANSCRIBE_SORTFORMER_GGUF}" --batch "${TEST_DIR}/list.txt"
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err)
if(rc EQUAL 0 OR NOT err MATCHES "--batch is ASR-only")
    message(FATAL_ERROR "--batch on a diarize model: rc=${rc}\n${err}")
endif()

execute_process(
    COMMAND "${CLI}" -q --backend cpu -m "$ENV{TRANSCRIBE_SORTFORMER_GGUF}" --repeat 2 "${WAV}"
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err)
if(NOT rc EQUAL 0 OR NOT out MATCHES "speaker segments: [1-9].*S2")
    message(FATAL_ERROR "--repeat 2 on a diarize model: rc=${rc}\n${out}\n${err}")
endif()

foreach(_mode run stream)
    set(_extra "")
    if(_mode STREQUAL "stream")
        set(_extra --stream-chunk-ms 173)
    endif()
    execute_process(
        COMMAND "${CLI}" -q --backend cpu -m "$ENV{TRANSCRIBE_SORTFORMER_GGUF}" --diar-preset low_latency ${_extra}
                -o "${TEST_DIR}/${_mode}.txt" "${WAV}"
        RESULT_VARIABLE rc
        OUTPUT_VARIABLE out
        ERROR_VARIABLE err)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "--diar-preset low_latency (${_mode}): rc=${rc}\n${out}\n${err}")
    endif()
    if(_mode STREQUAL "stream" AND NOT out MATCHES "update: fed [0-9.]+ s, processed [0-9.]+ s\n  \[[ 0-9.]+ -> [ 0-9.]+\] S1 open")
        message(FATAL_ERROR "--stream-chunk-ms printed no open-turn update:\n${out}")
    endif()
    file(READ "${TEST_DIR}/${_mode}.txt" "_${_mode}")
endforeach()
if(NOT _run STREQUAL _stream)
    message(FATAL_ERROR "stream segments differ from run:\nrun:\n${_run}\nstream:\n${_stream}")
endif()

execute_process(
    COMMAND "${CLI}" -q --backend cpu -m "$ENV{TRANSCRIBE_SORTFORMER_GGUF}" --diar-preset fastest "${WAV}"
    RESULT_VARIABLE rc
    OUTPUT_VARIABLE out
    ERROR_VARIABLE err)
if(rc EQUAL 0 OR NOT err MATCHES "unknown --diar-preset")
    message(FATAL_ERROR "--diar-preset fastest: rc=${rc}\n${err}")
endif()
