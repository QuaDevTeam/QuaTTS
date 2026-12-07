#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct QuattsDrama3Handle QuattsDrama3Handle;

typedef struct {
    int32_t semantic_begin;
    int32_t semantic_end;
    int32_t eos_id;
    int32_t num_hidden_layers;
    int32_t hidden_size;
    int32_t num_attention_heads;
    int32_t num_key_value_heads;
    int32_t head_dim;
    int32_t linear_num_key_heads;
    int32_t linear_num_value_heads;
    int32_t linear_key_head_dim;
    int32_t linear_value_head_dim;
    int32_t linear_conv_kernel_dim;
    int32_t num_experts;
    int32_t num_experts_per_tok;
    int32_t full_attention_interval;
    float rms_norm_eps;
    float rope_theta;
    float partial_rotary_factor;
    int32_t norm_topk_prob;
    // Tower config
    int32_t tower_dim;
    int32_t tower_n_head;
    int32_t tower_n_kv;
    int32_t tower_head_dim;
    int32_t tower_vocab_size;
    int32_t tower_num_codebooks;
    int32_t tower_shared_layers;
    int32_t tower_backbone_codebooks;
    float tower_norm_eps;
    float tower_rope_base;
    float tower_rotary_percent;
    int32_t max_prefix_cache_voices;
    const char* prefix_cache_dir; // optional directory for persistent `.qvoice` KV/GDN snapshots (NULL to disable/use env)
} QuattsDrama3Config;

typedef struct {
    const int32_t* frames_flat; // [num_rows, 1 + num_codebooks]
    size_t num_rows;
    size_t system_rows;
    uint64_t seed;
} QuattsLinePrompt;

typedef struct {
    float* pcm_f32;
    size_t num_samples;
    int32_t* codes_flat; // row-major [num_codebooks, num_frames]
    size_t num_frames;
    uint64_t seed;
} QuattsTakeResult;

typedef struct {
    QuattsTakeResult* takes;
    size_t num_takes;
    int32_t prefix_cache_hit;
    double elapsed_sec;
    double peak_memory_gb;
} QuattsBatchResult;

QuattsDrama3Handle* quatts_drama3_load(
    const char* model_dir,
    const QuattsDrama3Config* cfg,
    char* err_buf,
    size_t err_buf_len);

void quatts_drama3_free(QuattsDrama3Handle* handle);

int32_t quatts_drama3_encode_audio(
    QuattsDrama3Handle* handle,
    const float* pcm_44k,
    size_t num_samples,
    int32_t** out_codes_flat, // [num_codebooks, num_frames]
    size_t* out_num_frames,
    char* err_buf,
    size_t err_buf_len);

void quatts_drama3_free_codes(int32_t* codes_flat);

int32_t quatts_drama3_synthesize_batch(
    QuattsDrama3Handle* handle,
    const int32_t* frames_flat, // [num_rows, 1 + num_codebooks]
    size_t num_rows,
    size_t system_rows,
    const char* prefix_key,
    const uint64_t* seeds,
    size_t batch_size,
    size_t max_frames,
    float temperature,
    float top_p,
    int32_t top_k, // <= 0 means uncapped
    QuattsBatchResult* out_result,
    char* err_buf,
    size_t err_buf_len);

int32_t quatts_drama3_synthesize_multi_line(
    QuattsDrama3Handle* handle,
    const QuattsLinePrompt* lines,
    size_t num_lines,
    const char* prefix_key,
    size_t max_frames,
    float temperature,
    float top_p,
    int32_t top_k, // <= 0 means uncapped
    QuattsBatchResult* out_result,
    char* err_buf,
    size_t err_buf_len);

void quatts_drama3_free_batch(QuattsBatchResult* result);

void quatts_drama3_clear_prefix_cache(QuattsDrama3Handle* handle);

void quatts_drama3_memory_stats(
    double* out_active_gb,
    double* out_peak_gb);

#ifdef __cplusplus
}
#endif
