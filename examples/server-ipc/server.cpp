
#include "common.h"
#include "common-whisper.h"

#include "whisper.h"
#include "json.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#if defined (_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#endif

using json = nlohmann::ordered_json;

enum server_state {
    SERVER_STATE_LOADING_MODEL,
    SERVER_STATE_READY,
};

namespace {

const std::string k_format_json = "json";
const std::string k_format_text = "text";
const std::string k_format_vjson = "verbose_json";

std::function<void(int)> shutdown_handler;
std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;
std::atomic<bool> shutdown_requested(false);

inline void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        fprintf(stderr, "Received second interrupt, terminating immediately.\n");
        exit(1);
    }
    shutdown_handler(signal);
}

struct server_params {
    std::string tmp_dir = ".";
    uint32_t ipc_max_frame_bytes = 128u*1024u*1024u;
    bool ffmpeg_converter = false;
};

struct whisper_params {
    int32_t n_threads     = std::min(4, (int32_t) std::thread::hardware_concurrency());
    int32_t n_processors  = 1;
    int32_t offset_t_ms   = 0;
    int32_t duration_ms   = 0;
    int32_t max_context   = -1;
    int32_t max_len       = 0;
    int32_t best_of       = 2;
    int32_t beam_size     = -1;
    int32_t audio_ctx     = 0;

    float word_thold      = 0.01f;
    float entropy_thold   = 2.40f;
    float logprob_thold   = -1.00f;
    float temperature     = 0.00f;
    float temperature_inc = 0.20f;
    float no_speech_thold = 0.6f;

    bool debug_mode      = false;
    bool translate       = false;
    bool detect_language = false;
    bool split_on_word   = false;
    bool print_progress  = false;
    bool no_timestamps   = false;
    bool use_gpu         = true;
    bool flash_attn      = true;
    int32_t gpu_device   = 0;
    bool suppress_nst    = false;
    bool no_context      = true;
    bool no_language_probabilities = false;

    std::string language        = "en";
    std::string prompt          = "";
    std::string model           = "models/ggml-base.en.bin";
    std::string response_format = k_format_json;
    std::string openvino_encode_device = "CPU";
    std::string dtw = "";

    bool        vad           = false;
    std::string vad_model     = "";
    float       vad_threshold = 0.5f;
    int         vad_min_speech_duration_ms = 250;
    int         vad_min_silence_duration_ms = 100;
    float       vad_max_speech_duration_s = FLT_MAX;
    int         vad_speech_pad_ms = 30;
    float       vad_samples_overlap = 0.1f;
};

struct progress_user_data {
    const whisper_params * params;
    int progress_prev;
};

enum class frame_status {
    ok,
    eof,
    error,
};

std::string trim_copy(const std::string & value) {
    const auto begin = value.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return "";
    }
    const auto end = value.find_last_not_of(" \t\r\n");
    return value.substr(begin, end - begin + 1);
}

std::string lower_copy(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return (char) std::tolower(c); });
    return value;
}

bool parse_str_to_bool(const std::string & value) {
    const std::string v = lower_copy(value);
    return v == "true" || v == "1" || v == "yes" || v == "y" || v == "on";
}

void print_usage(char ** argv, const whisper_params & params, const server_params & sparams) {
    fprintf(stderr, "usage: %s [options]\n\n", argv[0]);
    fprintf(stderr, "  -h, --help                           show help\n");
    fprintf(stderr, "  -m, --model FNAME                    model path (default: %s)\n", params.model.c_str());
    fprintf(stderr, "  -t, --threads N                      threads (default: %d)\n", params.n_threads);
    fprintf(stderr, "  -p, --processors N                   processors (default: %d)\n", params.n_processors);
    fprintf(stderr, "  -l, --language LANG                  language (default: %s)\n", params.language.c_str());
    fprintf(stderr, "      --prompt TEXT                    prompt\n");
    fprintf(stderr, "      --convert                        decode via ffmpeg path\n");
    fprintf(stderr, "      --tmp-dir PATH                   temp dir for ffmpeg (default: %s)\n", sparams.tmp_dir.c_str());
    fprintf(stderr, "      --ipc-max-frame-bytes N          max frame bytes (default: %u)\n", sparams.ipc_max_frame_bytes);
    fprintf(stderr, "\n");
    fprintf(stderr, "Protocol:\n");
    fprintf(stderr, "  request:  [u32_le meta_len][meta_json][u32_le audio_len][audio_bytes]\n");
    fprintf(stderr, "  response: [u32_le json_len][response_json]\n");
    fprintf(stderr, "\n");
}

bool parse_args(int argc, char ** argv, whisper_params & params, server_params & sparams) {
    if (const char * env_device = std::getenv("WHISPER_ARG_DEVICE")) {
        params.gpu_device = std::stoi(env_device);
    }

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv, params, sparams);
            return false;
        } else if (arg == "-t" || arg == "--threads") {
            params.n_threads = std::stoi(argv[++i]);
        } else if (arg == "-p" || arg == "--processors") {
            params.n_processors = std::stoi(argv[++i]);
        } else if (arg == "-l" || arg == "--language") {
            params.language = argv[++i];
        } else if (arg == "--prompt") {
            params.prompt = argv[++i];
        } else if (arg == "-m" || arg == "--model") {
            params.model = argv[++i];
        } else if (arg == "-ot" || arg == "--offset-t") {
            params.offset_t_ms = std::stoi(argv[++i]);
        } else if (arg == "-d" || arg == "--duration") {
            params.duration_ms = std::stoi(argv[++i]);
        } else if (arg == "-mc" || arg == "--max-context") {
            params.max_context = std::stoi(argv[++i]);
        } else if (arg == "-ml" || arg == "--max-len") {
            params.max_len = std::stoi(argv[++i]);
        } else if (arg == "-bo" || arg == "--best-of") {
            params.best_of = std::stoi(argv[++i]);
        } else if (arg == "-bs" || arg == "--beam-size") {
            params.beam_size = std::stoi(argv[++i]);
        } else if (arg == "-ac" || arg == "--audio-ctx") {
            params.audio_ctx = std::stoi(argv[++i]);
        } else if (arg == "-wt" || arg == "--word-thold") {
            params.word_thold = std::stof(argv[++i]);
        } else if (arg == "-et" || arg == "--entropy-thold") {
            params.entropy_thold = std::stof(argv[++i]);
        } else if (arg == "-lpt" || arg == "--logprob-thold") {
            params.logprob_thold = std::stof(argv[++i]);
        } else if (arg == "-tr" || arg == "--translate") {
            params.translate = true;
        } else if (arg == "-dl" || arg == "--detect-language") {
            params.detect_language = true;
        } else if (arg == "-debug" || arg == "--debug-mode") {
            params.debug_mode = true;
        } else if (arg == "-sow" || arg == "--split-on-word") {
            params.split_on_word = true;
        } else if (arg == "-pp" || arg == "--print-progress") {
            params.print_progress = true;
        } else if (arg == "-nt" || arg == "--no-timestamps") {
            params.no_timestamps = true;
        } else if (arg == "-ng" || arg == "--no-gpu") {
            params.use_gpu = false;
        } else if (arg == "-dev" || arg == "--device") {
            params.gpu_device = std::stoi(argv[++i]);
        } else if (arg == "-fa" || arg == "--flash-attn") {
            params.flash_attn = true;
        } else if (arg == "-nfa" || arg == "--no-flash-attn") {
            params.flash_attn = false;
        } else if (arg == "-sns" || arg == "--suppress-nst") {
            params.suppress_nst = true;
        } else if (arg == "-nth" || arg == "--no-speech-thold") {
            params.no_speech_thold = std::stof(argv[++i]);
        } else if (arg == "-nc" || arg == "--no-context") {
            params.no_context = true;
        } else if (arg == "-nlp" || arg == "--no-language-probabilities") {
            params.no_language_probabilities = true;
        } else if (arg == "-oved" || arg == "--ov-e-device") {
            params.openvino_encode_device = argv[++i];
        } else if (arg == "-dtw" || arg == "--dtw") {
            params.dtw = argv[++i];
        } else if (arg == "--convert") {
            sparams.ffmpeg_converter = true;
        } else if (arg == "--tmp-dir") {
            sparams.tmp_dir = argv[++i];
        } else if (arg == "--ipc-max-frame-bytes") {
            sparams.ipc_max_frame_bytes = std::stoul(argv[++i]);
        } else if (arg == "--vad") {
            params.vad = true;
        } else if (arg == "-vm" || arg == "--vad-model") {
            params.vad_model = argv[++i];
        } else if (arg == "-vt" || arg == "--vad-threshold") {
            params.vad_threshold = std::stof(argv[++i]);
        } else if (arg == "-vspd" || arg == "--vad-min-speech-duration-ms") {
            params.vad_min_speech_duration_ms = std::stoi(argv[++i]);
        } else if (arg == "-vsd" || arg == "--vad-min-silence-duration-ms") {
            params.vad_min_silence_duration_ms = std::stoi(argv[++i]);
        } else if (arg == "-vmsd" || arg == "--vad-max-speech-duration-s") {
            params.vad_max_speech_duration_s = std::stof(argv[++i]);
        } else if (arg == "-vp" || arg == "--vad-speech-pad-ms") {
            params.vad_speech_pad_ms = std::stoi(argv[++i]);
        } else if (arg == "-vo" || arg == "--vad-samples-overlap") {
            params.vad_samples_overlap = std::stof(argv[++i]);
        } else {
            fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
            return false;
        }
    }

    return true;
}

void json_read_bool(const json & req, const char * key, bool & target) {
    if (!req.contains(key)) return;
    const auto & value = req.at(key);
    try {
        if (value.is_boolean()) target = value.get<bool>();
        else if (value.is_number_integer()) target = value.get<int64_t>() != 0;
        else if (value.is_string()) target = parse_str_to_bool(value.get<std::string>());
    } catch (...) {}
}

void json_read_i32(const json & req, const char * key, int32_t & target) {
    if (!req.contains(key)) return;
    const auto & value = req.at(key);
    try {
        if (value.is_number_integer()) target = (int32_t) value.get<int64_t>();
        else if (value.is_number_float()) target = (int32_t) value.get<double>();
        else if (value.is_string()) target = (int32_t) std::stol(value.get<std::string>());
    } catch (...) {}
}

void json_read_i(const json & req, const char * key, int & target) {
    if (!req.contains(key)) return;
    const auto & value = req.at(key);
    try {
        if (value.is_number_integer()) target = (int) value.get<int64_t>();
        else if (value.is_number_float()) target = (int) value.get<double>();
        else if (value.is_string()) target = (int) std::stol(value.get<std::string>());
    } catch (...) {}
}

void json_read_f32(const json & req, const char * key, float & target) {
    if (!req.contains(key)) return;
    const auto & value = req.at(key);
    try {
        if (value.is_number()) target = (float) value.get<double>();
        else if (value.is_string()) target = std::stof(value.get<std::string>());
    } catch (...) {}
}

void json_read_string(const json & req, const char * key, std::string & target) {
    if (!req.contains(key)) return;
    const auto & value = req.at(key);
    if (value.is_string()) target = value.get<std::string>();
}

void apply_request_params(const json & req, whisper_params & params) {
    json_read_i32(req, "offset_t", params.offset_t_ms);
    json_read_i32(req, "duration", params.duration_ms);
    json_read_i32(req, "max_context", params.max_context);
    json_read_i32(req, "max_len", params.max_len);
    json_read_i32(req, "best_of", params.best_of);
    json_read_i32(req, "beam_size", params.beam_size);
    json_read_i32(req, "audio_ctx", params.audio_ctx);
    json_read_f32(req, "word_thold", params.word_thold);
    json_read_f32(req, "entropy_thold", params.entropy_thold);
    json_read_f32(req, "logprob_thold", params.logprob_thold);
    json_read_bool(req, "debug_mode", params.debug_mode);
    json_read_bool(req, "translate", params.translate);
    json_read_bool(req, "split_on_word", params.split_on_word);
    json_read_bool(req, "no_timestamps", params.no_timestamps);
    json_read_string(req, "language", params.language);
    json_read_bool(req, "detect_language", params.detect_language);
    json_read_string(req, "prompt", params.prompt);
    json_read_string(req, "response_format", params.response_format);
    json_read_f32(req, "temperature", params.temperature);
    json_read_f32(req, "temperature_inc", params.temperature_inc);
    json_read_bool(req, "suppress_non_speech", params.suppress_nst);
    json_read_bool(req, "suppress_nst", params.suppress_nst);
    json_read_bool(req, "no_language_probabilities", params.no_language_probabilities);
    json_read_bool(req, "print_progress", params.print_progress);

    json_read_bool(req, "vad", params.vad);
    json_read_f32(req, "vad_threshold", params.vad_threshold);
    json_read_i(req, "vad_min_speech_duration_ms", params.vad_min_speech_duration_ms);
    json_read_i(req, "vad_min_silence_duration_ms", params.vad_min_silence_duration_ms);
    json_read_f32(req, "vad_max_speech_duration_s", params.vad_max_speech_duration_s);
    json_read_i(req, "vad_speech_pad_ms", params.vad_speech_pad_ms);
    json_read_f32(req, "vad_samples_overlap", params.vad_samples_overlap);
}

json make_error(const std::string & message) {
    return json{{"ok", false}, {"error", message}};
}

frame_status read_frame(FILE * stream, std::string & payload, uint32_t max_size) {
    uint8_t len_buf[4] = {0, 0, 0, 0};
    const size_t header_n = fread(len_buf, 1, sizeof(len_buf), stream);
    if (header_n == 0 && feof(stream)) {
        payload.clear();
        return frame_status::eof;
    }
    if (header_n != sizeof(len_buf)) {
        payload.clear();
        return frame_status::error;
    }

    const uint32_t len = ((uint32_t) len_buf[0]) |
                         ((uint32_t) len_buf[1] << 8) |
                         ((uint32_t) len_buf[2] << 16) |
                         ((uint32_t) len_buf[3] << 24);
    if (len > max_size) {
        payload.clear();
        return frame_status::error;
    }

    payload.resize(len);
    if (len == 0) {
        return frame_status::ok;
    }

    const size_t body_n = fread(payload.data(), 1, len, stream);
    if (body_n != len) {
        payload.clear();
        return frame_status::error;
    }

    return frame_status::ok;
}

bool write_frame(FILE * stream, const std::string & payload) {
    if (payload.size() > UINT32_MAX) {
        return false;
    }
    const uint32_t len = (uint32_t) payload.size();
    const uint8_t len_buf[4] = {
        (uint8_t) (len & 0xff),
        (uint8_t) ((len >> 8) & 0xff),
        (uint8_t) ((len >> 16) & 0xff),
        (uint8_t) ((len >> 24) & 0xff),
    };
    if (fwrite(len_buf, 1, sizeof(len_buf), stream) != sizeof(len_buf)) {
        return false;
    }
    if (!payload.empty() && fwrite(payload.data(), 1, payload.size(), stream) != payload.size()) {
        return false;
    }
    return fflush(stream) == 0;
}

void check_ffmpeg_availability() {
    const int result = system("ffmpeg -version");
    if (result != 0) {
        fprintf(stderr, "ffmpeg not found in PATH\n");
        exit(1);
    }
}

std::string generate_temp_filename(const std::string & path, const std::string & prefix, const std::string & extension) {
    auto now = std::chrono::system_clock::now();
    auto now_time_t = std::chrono::system_clock::to_time_t(now);

    static std::mt19937 rng{std::random_device{}()};
    std::uniform_int_distribution<long long> dist(0, 1000000000);

    std::stringstream ss;
    ss << path
       << std::filesystem::path::preferred_separator
       << prefix
       << "-"
       << std::put_time(std::localtime(&now_time_t), "%Y%m%d-%H%M%S")
       << "-"
       << dist(rng)
       << extension;
    return ss.str();
}

bool convert_to_wav(const std::string & temp_filename, std::string & error_msg) {
    const std::string converted_temp = temp_filename + "_temp.wav";
    std::ostringstream cmd;
    cmd << "ffmpeg -i \"" << temp_filename << "\" -y -ar 16000 -ac 1 -c:a pcm_s16le \"" << converted_temp << "\" 2>&1";

    if (std::system(cmd.str().c_str()) != 0) {
        error_msg = "FFmpeg conversion failed";
        return false;
    }
    if (std::remove(temp_filename.c_str()) != 0) {
        error_msg = "failed to remove source temporary file";
        return false;
    }
    if (std::rename(converted_temp.c_str(), temp_filename.c_str()) != 0) {
        error_msg = "failed to rename converted temporary file";
        return false;
    }
    return true;
}

void progress_callback(struct whisper_context * /*ctx*/, struct whisper_state * /*state*/, int progress, void * user_data) {
    const int step = ((progress_user_data *) user_data)->params->n_threads > 0 ? 5 : 5;
    int * progress_prev = &(((progress_user_data *) user_data)->progress_prev);
    if (progress >= *progress_prev + step) {
        *progress_prev += step;
        fprintf(stderr, "progress=%d%%\n", progress);
    }
}

json build_verbose_json(struct whisper_context * ctx, const whisper_params & params, size_t n_samples) {
    json jres = json{
        {"task", params.translate ? "translate" : "transcribe"},
        {"language", whisper_lang_str_full(whisper_full_lang_id(ctx))},
        {"duration", float(n_samples)/WHISPER_SAMPLE_RATE},
        {"text", ""},
        {"segments", json::array()}
    };

    std::string full_text;
    const int n_segments = whisper_full_n_segments(ctx);
    for (int i = 0; i < n_segments; ++i) {
        const char * text = whisper_full_get_segment_text(ctx, i);
        full_text += text;
        full_text += "\n";

        json segment = json{{"id", i}, {"text", text}};
        if (!params.no_timestamps) {
            segment["start"] = whisper_full_get_segment_t0(ctx, i) * 0.01;
            segment["end"] = whisper_full_get_segment_t1(ctx, i) * 0.01;
        }
        jres["segments"].push_back(segment);
    }

    jres["text"] = full_text;
    return jres;
}

json run_inference(
    struct whisper_context * ctx,
    const char * prog_name,
    const server_params & sparams,
    const whisper_params & params,
    const std::string & filename,
    const std::string & audio_bytes) {

    if (ctx == nullptr) {
        return make_error("model not loaded");
    }

    std::vector<float> pcmf32;
    std::vector<std::vector<float>> pcmf32s;

    if (sparams.ffmpeg_converter) {
        const std::string temp_filename = generate_temp_filename(sparams.tmp_dir, "whisper-ipc", ".wav");
        {
            std::ofstream out(temp_filename, std::ios::binary);
            out.write(audio_bytes.data(), audio_bytes.size());
        }

        std::string ffmpeg_error;
        if (!convert_to_wav(temp_filename, ffmpeg_error)) {
            std::remove(temp_filename.c_str());
            return make_error(ffmpeg_error);
        }

        if (!::read_audio_data(temp_filename, pcmf32, pcmf32s, false)) {
            std::remove(temp_filename.c_str());
            return make_error("failed to decode WAV");
        }

        std::remove(temp_filename.c_str());
    } else {
        if (!::read_audio_data(audio_bytes, pcmf32, pcmf32s, false)) {
            return make_error("failed to decode audio payload");
        }
    }

    whisper_params req_params = params;
    if (!whisper_is_multilingual(ctx)) {
        if (req_params.language != "en" || req_params.translate) {
            req_params.language = "en";
            req_params.translate = false;
        }
    }
    if (req_params.detect_language) {
        req_params.language = "auto";
    }

    whisper_full_params wparams = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    wparams.strategy = req_params.beam_size > 1 ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY;

    // stdout is protocol-only in IPC mode.
    wparams.print_realtime   = false;
    wparams.print_progress   = req_params.print_progress;
    wparams.print_timestamps = !req_params.no_timestamps;
    wparams.translate        = req_params.translate;
    wparams.language         = req_params.language.c_str();
    wparams.detect_language  = req_params.detect_language;
    wparams.n_threads        = req_params.n_threads;
    wparams.n_max_text_ctx   = req_params.max_context >= 0 ? req_params.max_context : wparams.n_max_text_ctx;
    wparams.offset_ms        = req_params.offset_t_ms;
    wparams.duration_ms      = req_params.duration_ms;
    wparams.thold_pt         = req_params.word_thold;
    wparams.max_len          = req_params.max_len == 0 ? 60 : req_params.max_len;
    wparams.split_on_word    = req_params.split_on_word;
    wparams.audio_ctx        = req_params.audio_ctx;
    wparams.debug_mode       = req_params.debug_mode;
    wparams.initial_prompt   = req_params.prompt.c_str();
    wparams.greedy.best_of        = req_params.best_of;
    wparams.beam_search.beam_size = req_params.beam_size;
    wparams.temperature      = req_params.temperature;
    wparams.no_speech_thold  = req_params.no_speech_thold;
    wparams.temperature_inc  = req_params.temperature_inc;
    wparams.entropy_thold    = req_params.entropy_thold;
    wparams.logprob_thold    = req_params.logprob_thold;
    wparams.no_timestamps    = req_params.no_timestamps;
    wparams.token_timestamps = !req_params.no_timestamps && req_params.response_format == k_format_vjson;
    wparams.no_context       = req_params.no_context;
    wparams.suppress_nst     = req_params.suppress_nst;
    wparams.vad              = req_params.vad;
    wparams.vad_model_path   = req_params.vad_model.c_str();
    wparams.vad_params.threshold               = req_params.vad_threshold;
    wparams.vad_params.min_speech_duration_ms  = req_params.vad_min_speech_duration_ms;
    wparams.vad_params.min_silence_duration_ms = req_params.vad_min_silence_duration_ms;
    wparams.vad_params.max_speech_duration_s   = req_params.vad_max_speech_duration_s;
    wparams.vad_params.speech_pad_ms           = req_params.vad_speech_pad_ms;
    wparams.vad_params.samples_overlap         = req_params.vad_samples_overlap;

    progress_user_data user_data = { &req_params, 0 };
    if (wparams.print_progress) {
        wparams.progress_callback = progress_callback;
        wparams.progress_callback_user_data = &user_data;
    }

    if (whisper_full_parallel(ctx, wparams, pcmf32.data(), pcmf32.size(), req_params.n_processors) != 0) {
        fprintf(stderr, "%s: failed to process audio\n", prog_name);
        return make_error("failed to process audio");
    }

    std::string text;
    const int n_segments = whisper_full_n_segments(ctx);
    for (int i = 0; i < n_segments; ++i) {
        text += whisper_full_get_segment_text(ctx, i);
        text += "\n";
    }

    json response = {
        {"ok", true},
        {"response_format", req_params.response_format},
        {"text", trim_copy(text)},
    };

    if (req_params.response_format == k_format_text) {
        response["content_type"] = "text/plain; charset=utf-8";
        response["result"] = text;
    } else if (req_params.response_format == k_format_vjson) {
        response["content_type"] = "application/json";
        response["result"] = build_verbose_json(ctx, req_params, pcmf32.size());
    } else {
        response["content_type"] = "application/json";
        response["result"] = json{{"text", text}};
    }

    return response;
}

json load_model(
    struct whisper_context * & ctx,
    const whisper_context_params & cparams,
    const whisper_params & params,
    std::atomic<server_state> & state,
    const std::string & model_path) {

    if (model_path.empty()) {
        return make_error("missing model path");
    }
    if (!is_file_exist(model_path.c_str())) {
        return make_error("model not found");
    }

    state.store(SERVER_STATE_LOADING_MODEL);
    struct whisper_context * new_ctx = whisper_init_from_file_with_params(model_path.c_str(), cparams);
    if (new_ctx == nullptr) {
        state.store(SERVER_STATE_READY);
        return make_error("failed to initialize model");
    }

    whisper_ctx_init_openvino_encoder(new_ctx, nullptr, params.openvino_encode_device.c_str(), nullptr);

    if (ctx != nullptr) {
        whisper_free(ctx);
    }
    ctx = new_ctx;
    state.store(SERVER_STATE_READY);

    return json{{"ok", true}, {"status", "ok"}, {"model", model_path}};
}

int run_ipc_loop(
    struct whisper_context * & ctx,
    const char * prog_name,
    const whisper_context_params & cparams,
    const whisper_params & default_params,
    const server_params & sparams,
    std::atomic<server_state> & state,
    std::mutex & whisper_mutex) {

#if defined (_WIN32)
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif

    fprintf(stderr, "whisper-server-ipc listening on stdio\n");

    while (!shutdown_requested.load()) {
        std::string meta_frame;
        const auto meta_status = read_frame(stdin, meta_frame, sparams.ipc_max_frame_bytes);
        if (meta_status == frame_status::eof) {
            return 0;
        }
        if (meta_status != frame_status::ok) {
            return 2;
        }

        std::string audio_frame;
        const auto audio_status = read_frame(stdin, audio_frame, sparams.ipc_max_frame_bytes);
        if (audio_status != frame_status::ok) {
            return 2;
        }

        json req = json::object();
        if (!meta_frame.empty()) {
            try {
                req = json::parse(meta_frame);
            } catch (const std::exception & err) {
                json bad = make_error(std::string("invalid metadata JSON: ") + err.what());
                if (!write_frame(stdout, bad.dump(-1, ' ', false, json::error_handler_t::replace))) {
                    return 2;
                }
                continue;
            }
        }

        std::string op = "infer";
        if (req.contains("op") && req["op"].is_string()) {
            op = lower_copy(req["op"].get<std::string>());
        }

        bool should_exit = false;
        json resp;

        {
            std::lock_guard<std::mutex> lock(whisper_mutex);

            if (op == "infer") {
                whisper_params params = default_params;
                apply_request_params(req, params);

                std::string filename = "stdin";
                json_read_string(req, "filename", filename);
                resp = run_inference(ctx, prog_name, sparams, params, filename, audio_frame);
            } else if (op == "load") {
                std::string model_path;
                json_read_string(req, "model", model_path);
                if (model_path.empty()) {
                    json_read_string(req, "model_path", model_path);
                }
                resp = load_model(ctx, cparams, default_params, state, model_path);
            } else if (op == "health") {
                const auto st = state.load();
                resp = json{{"ok", st == SERVER_STATE_READY}, {"status", st == SERVER_STATE_READY ? "ok" : "loading model"}};
            } else if (op == "shutdown" || op == "exit") {
                resp = json{{"ok", true}, {"status", "shutdown"}};
                should_exit = true;
            } else {
                resp = make_error("unknown op: " + op);
            }
        }

        if (req.contains("request_id")) {
            resp["request_id"] = req["request_id"];
        }

        if (!write_frame(stdout, resp.dump(-1, ' ', false, json::error_handler_t::replace))) {
            return 2;
        }

        if (should_exit) {
            break;
        }
    }

    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    ggml_backend_load_all();

    whisper_params params;
    server_params sparams;
    std::mutex whisper_mutex;

    if (!parse_args(argc, argv, params, sparams)) {
        return 1;
    }

    if (params.language != "auto" && whisper_lang_id(params.language.c_str()) == -1) {
        fprintf(stderr, "error: unknown language '%s'\n", params.language.c_str());
        return 1;
    }

    if (sparams.ffmpeg_converter) {
        check_ffmpeg_availability();
    }

    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu    = params.use_gpu;
    cparams.gpu_device = params.gpu_device;
    cparams.flash_attn = params.flash_attn;

    if (!params.dtw.empty()) {
        cparams.dtw_token_timestamps = true;
        cparams.dtw_aheads_preset = WHISPER_AHEADS_NONE;
        if (params.dtw == "tiny") cparams.dtw_aheads_preset = WHISPER_AHEADS_TINY;
        if (params.dtw == "tiny.en") cparams.dtw_aheads_preset = WHISPER_AHEADS_TINY_EN;
        if (params.dtw == "base") cparams.dtw_aheads_preset = WHISPER_AHEADS_BASE;
        if (params.dtw == "base.en") cparams.dtw_aheads_preset = WHISPER_AHEADS_BASE_EN;
        if (params.dtw == "small") cparams.dtw_aheads_preset = WHISPER_AHEADS_SMALL;
        if (params.dtw == "small.en") cparams.dtw_aheads_preset = WHISPER_AHEADS_SMALL_EN;
        if (params.dtw == "medium") cparams.dtw_aheads_preset = WHISPER_AHEADS_MEDIUM;
        if (params.dtw == "medium.en") cparams.dtw_aheads_preset = WHISPER_AHEADS_MEDIUM_EN;
        if (params.dtw == "large.v1") cparams.dtw_aheads_preset = WHISPER_AHEADS_LARGE_V1;
        if (params.dtw == "large.v2") cparams.dtw_aheads_preset = WHISPER_AHEADS_LARGE_V2;
        if (params.dtw == "large.v3") cparams.dtw_aheads_preset = WHISPER_AHEADS_LARGE_V3;
        if (params.dtw == "large.v3.turbo") cparams.dtw_aheads_preset = WHISPER_AHEADS_LARGE_V3_TURBO;
        if (cparams.dtw_aheads_preset == WHISPER_AHEADS_NONE) {
            fprintf(stderr, "error: unknown DTW preset '%s'\n", params.dtw.c_str());
            return 3;
        }
    }

    std::atomic<server_state> state{SERVER_STATE_LOADING_MODEL};
    whisper_context * ctx = whisper_init_from_file_with_params(params.model.c_str(), cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "error: failed to initialize whisper context\n");
        return 3;
    }

    whisper_ctx_init_openvino_encoder(ctx, nullptr, params.openvino_encode_device.c_str(), nullptr);
    state.store(SERVER_STATE_READY);

    shutdown_handler = [&](int signal) {
        fprintf(stderr, "Caught signal %d, shutting down...\n", signal);
        shutdown_requested.store(true);
    };

#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset(&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        if (ctrl_type == CTRL_C_EVENT) {
            signal_handler(SIGINT);
            return true;
        }
        return false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    const whisper_params default_params = params;
    const int loop_ret = run_ipc_loop(ctx, argv[0], cparams, default_params, sparams, state, whisper_mutex);

    whisper_print_timings(ctx);
    whisper_free(ctx);

    return loop_ret;
}
