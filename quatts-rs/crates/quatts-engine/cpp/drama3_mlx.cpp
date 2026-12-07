// Native Apple Silicon MLX C++17 engine for Fish Audio Drama 3
// (Qwen3.5-MoE 40-layer backbone + 13-layer Temporal Audio Tower + Fish S1 DAC 44.1kHz)
// Supports:
//  - In-place 4-bit / 8-bit MLX quantized matmul & MoE gather_qmm (no FP16 unpacking)
//  - Custom Metal GatedDeltaNet recurrent kernel (B >= 1, T >= 1)
//  - `.qvoice` character KV-Prefix + GatedDeltaNet recurrent state LRU snapshot cache
//  - Shared-prefix Batched Best-of-N parallel decoding
//  - Chunked causal streaming Fish S1 DAC decoding + explicit Metal cache hygiene

#include "drama3_mlx.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <sys/sysctl.h>
#include <unordered_map>
#include <vector>

#include "mlx/mlx.h"

namespace fs = std::filesystem;
namespace mx = mlx::core;

namespace {

constexpr int RAS_WINDOW = 16;
constexpr float RAS_TEMPERATURE = 1.0f;
constexpr int RAS_TOP_K = 30;
constexpr float RAS_TOP_P = 0.95f;
constexpr float MIN_TEMPERATURE = 1e-5f;
constexpr int CODEBOOK_TOP_K = 30;
constexpr int PREFILL_CHUNK = 256;
constexpr int DECODE_FRAMES = 64;

void write_err(char* buf, size_t len, const std::string& msg) {
    if (!buf || len == 0) return;
    size_t n = std::min(len - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

inline mx::array silu(const mx::array& x) {
    return mx::multiply(x, mx::sigmoid(x));
}

inline mx::array swiglu_fused(const mx::array& gate, const mx::array& x) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        auto g = mx::multiply(in[0], mx::sigmoid(in[0]));
        return std::vector<mx::array>{mx::multiply(g, in[1])};
    }, true);
    return fn({gate, x})[0];
}

inline mx::array gated_out_fused(const mx::array& out, const mx::array& gate) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        return std::vector<mx::array>{mx::multiply(in[0], mx::sigmoid(in[1]))};
    }, true);
    return fn({out, gate})[0];
}

inline mx::array compute_g_fused(const mx::array& a_log, const mx::array& a, const mx::array& dt_bias) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        auto sum = mx::add(mx::astype(in[1], mx::float32), mx::astype(in[2], mx::float32));
        auto sp = mx::logaddexp(sum, mx::array(0.0f, mx::float32));
        auto g = mx::exp(mx::multiply(mx::negative(mx::exp(mx::astype(in[0], mx::float32))), sp));
        return std::vector<mx::array>{g};
    }, true);
    return fn({a_log, a, dt_bias})[0];
}

inline mx::array gdn_conv_s1_fused(const mx::array& conv_input, const mx::array& w_s1) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        auto acc = mx::sum(mx::multiply(in[0], in[1]), 1, true);
        return std::vector<mx::array>{mx::multiply(acc, mx::sigmoid(acc))};
    }, false);
    return fn({conv_input, w_s1})[0];
}

inline std::pair<mx::array, mx::array> gdn_qk_norm_fused(const mx::array& q, const mx::array& k) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        constexpr float inv_scale = 0.08838834764831845f; // 128^-0.5
        constexpr float inv_scale_sq = 1.0f / 128.0f;
        constexpr float rms_eps = 1e-6f * inv_scale_sq;
        auto qn = mx::multiply(mx::array(inv_scale_sq, in[0].dtype()),
                               mx::fast::rms_norm(in[0], std::nullopt, rms_eps));
        auto kn = mx::multiply(mx::array(inv_scale, in[1].dtype()),
                               mx::fast::rms_norm(in[1], std::nullopt, rms_eps));
        return std::vector<mx::array>{qn, kn};
    }, true);
    auto r = fn({q, k});
    return {r[0], r[1]};
}

inline std::pair<mx::array, mx::array> moe_route_top8_fused(const mx::array& logits) {
    auto route_impl = [](const std::vector<mx::array>& in) {
        auto gates = mx::softmax(in[0], -1, true);
        auto all_inds = mx::argpartition(gates, -8, -1);
        auto top_cols = mx::arange(248, 256, mx::int32);
        auto inds = mx::take(all_inds, top_cols, -1);
        auto scores = mx::take_along_axis(gates, inds, -1);
        scores = mx::divide(scores, mx::sum(scores, -1, true));
        return std::vector<mx::array>{inds, scores};
    };
    if (logits.ndim() == 3 && logits.shape(1) == 1) {
        static auto fn_s1 = mx::compile(route_impl, false);
        auto r = fn_s1({logits});
        return {r[0], r[1]};
    }
    auto r = route_impl({logits});
    return {r[0], r[1]};
}

inline mx::array moe_combine_shared_fused(
    const mx::array& expert_y,
    const mx::array& scores,
    const mx::array& sh_y,
    const mx::array& sh_gate_logits) {
    auto combine_impl = [](const std::vector<mx::array>& in) {
        auto y = mx::sum(mx::multiply(in[0], mx::expand_dims(in[1], -1)), -2);
        auto sh = mx::multiply(mx::sigmoid(in[3]), in[2]);
        return std::vector<mx::array>{mx::add(y, sh)};
    };
    if (sh_y.ndim() == 3 && sh_y.shape(1) == 1) {
        static auto fn_s1 = mx::compile(combine_impl, false);
        return fn_s1({expert_y, scores, sh_y, sh_gate_logits})[0];
    }
    return combine_impl({expert_y, scores, sh_y, sh_gate_logits})[0];
}

inline mx::array gelu_approx(const mx::array& x) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        constexpr float inv_sqrt2 = 0.7071067811865475244f;
        const auto& a = in[0];
        auto y = mx::multiply(
            mx::multiply(mx::array(0.5f, a.dtype()), a),
            mx::add(mx::array(1.0f, a.dtype()), mx::erf(mx::multiply(a, mx::array(inv_sqrt2, a.dtype())))));
        return std::vector<mx::array>{y};
    }, true);
    return fn({x})[0];
}

inline mx::array fp32_rms_norm(const mx::array& x, const mx::array& w, float eps) {
    static auto fn_1e6 = mx::compile([](const std::vector<mx::array>& in) {
        auto y = mx::fast::rms_norm(mx::astype(in[0], mx::float32), in[1], 1e-6f);
        return std::vector<mx::array>{mx::astype(y, in[0].dtype())};
    }, true);
    if (std::abs(eps - 1e-6f) < 1e-9f) {
        return fn_1e6({x, w})[0];
    }
    auto y = mx::fast::rms_norm(mx::astype(x, mx::float32), w, eps);
    return mx::astype(y, x.dtype());
}

inline std::pair<mx::array, mx::array> add_rms_norm_fused(
    const mx::array& a, const mx::array& b, const mx::array& w, float eps) {
    static auto fn_1e6 = mx::compile([](const std::vector<mx::array>& in) {
        auto h = mx::add(in[0], in[1]);
        auto hn = mx::astype(mx::fast::rms_norm(mx::astype(h, mx::float32), in[2], 1e-6f), h.dtype());
        return std::vector<mx::array>{h, hn};
    }, true);
    if (std::abs(eps - 1e-6f) < 1e-9f) {
        auto r = fn_1e6({a, b, w});
        return {r[0], r[1]};
    }
    auto h = mx::add(a, b);
    return {h, fp32_rms_norm(h, w, eps)};
}

inline mx::array rms_norm_gated(const mx::array& x, const mx::array& w, const mx::array& gate, float eps) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        auto xn = mx::fast::rms_norm(in[0], in[1], 1e-6f);
        auto gf = mx::astype(in[2], mx::float32);
        auto g = mx::multiply(gf, mx::sigmoid(gf));
        return std::vector<mx::array>{mx::astype(mx::multiply(g, mx::astype(xn, mx::float32)), in[0].dtype())};
    }, true);
    if (std::abs(eps - 1e-6f) < 1e-9f) {
        return fn({x, w, gate})[0];
    }
    auto xn = mx::fast::rms_norm(x, w, eps);
    auto g = silu(mx::astype(gate, mx::float32));
    return mx::astype(mx::multiply(g, mx::astype(xn, mx::float32)), x.dtype());
}

struct LinearWeight {
    bool quantized = false;
    mx::array weight{0.0f};
    std::optional<mx::array> scales;
    std::optional<mx::array> biases;
    std::optional<mx::array> bias;
    int group_size = 64;
    int bits = 8;

    mx::array forward(const mx::array& x) const {
        mx::array y = quantized
            ? mx::quantized_matmul(x, weight, *scales, biases, true, group_size, bits, "affine")
            : mx::matmul(x, mx::swapaxes(weight, -1, -2));
        if (bias.has_value()) {
            y = mx::add(y, *bias);
        }
        return y;
    }
};

struct SwitchLinearWeight {
    bool quantized = false;
    mx::array weight{0.0f};
    std::optional<mx::array> scales;
    std::optional<mx::array> biases;
    int group_size = 64;
    int bits = 4;

    mx::array forward(const mx::array& x, const mx::array& indices, bool sorted) const {
        if (quantized) {
            return mx::gather_qmm(
                x, weight, *scales, biases, std::nullopt, indices,
                true, group_size, bits, "affine", std::nullopt, sorted);
        } else {
            return mx::gather_mm(
                x, mx::swapaxes(weight, -1, -2), std::nullopt, indices, sorted);
        }
    }
};

const mx::array& must_get(const std::unordered_map<std::string, mx::array>& map, const std::string& key) {
    auto it = map.find(key);
    if (it == map.end()) {
        throw std::runtime_error("Missing tensor weight: " + key);
    }
    return it->second;
}

LinearWeight load_linear(const std::unordered_map<std::string, mx::array>& map, const std::string& prefix) {
    LinearWeight lw;
    lw.weight = must_get(map, prefix + ".weight");
    auto it_s = map.find(prefix + ".scales");
    if (it_s != map.end()) {
        lw.quantized = true;
        lw.scales = it_s->second;
        auto it_b = map.find(prefix + ".biases");
        if (it_b != map.end()) lw.biases = it_b->second;
        lw.group_size = 64;
        int num_groups = lw.scales->shape(-1);
        int packed_in = lw.weight.shape(-1);
        int in_dim = num_groups * lw.group_size;
        lw.bits = (packed_in * 32) / in_dim;
    }
    auto it_bias = map.find(prefix + ".bias");
    if (it_bias != map.end()) {
        lw.bias = it_bias->second;
    }
    return lw;
}

SwitchLinearWeight load_switch_linear(const std::unordered_map<std::string, mx::array>& map, const std::string& prefix) {
    SwitchLinearWeight sw;
    sw.weight = must_get(map, prefix + ".weight");
    auto it_s = map.find(prefix + ".scales");
    if (it_s != map.end()) {
        sw.quantized = true;
        sw.scales = it_s->second;
        auto it_b = map.find(prefix + ".biases");
        if (it_b != map.end()) sw.biases = it_b->second;
        sw.group_size = 64;
        int num_groups = sw.scales->shape(-1);
        int packed_in = sw.weight.shape(-1);
        int in_dim = num_groups * sw.group_size;
        sw.bits = (packed_in * 32) / in_dim;
    }
    return sw;
}

LinearWeight fuse_linears(const std::vector<LinearWeight>& parts) {
    LinearWeight out;
    out.quantized = parts[0].quantized;
    out.group_size = parts[0].group_size;
    out.bits = parts[0].bits;
    std::vector<mx::array> ws;
    ws.reserve(parts.size());
    for (const auto& p : parts) ws.push_back(p.weight);
    out.weight = mx::concatenate(ws, 0);
    if (out.quantized) {
        std::vector<mx::array> ss;
        ss.reserve(parts.size());
        for (const auto& p : parts) ss.push_back(*p.scales);
        out.scales = mx::concatenate(ss, 0);
        if (parts[0].biases.has_value()) {
            std::vector<mx::array> bs;
            bs.reserve(parts.size());
            for (const auto& p : parts) bs.push_back(*p.biases);
            out.biases = mx::concatenate(bs, 0);
        }
    }
    if (parts[0].bias.has_value()) {
        std::vector<mx::array> bi;
        bi.reserve(parts.size());
        for (const auto& p : parts) bi.push_back(*p.bias);
        out.bias = mx::concatenate(bi, 0);
    }
    return out;
}

SwitchLinearWeight fuse_switch_linears(const SwitchLinearWeight& a, const SwitchLinearWeight& b) {
    SwitchLinearWeight out;
    out.quantized = a.quantized;
    out.group_size = a.group_size;
    out.bits = a.bits;
    out.weight = mx::concatenate({a.weight, b.weight}, 1);
    if (out.quantized) {
        out.scales = mx::concatenate({*a.scales, *b.scales}, 1);
        if (a.biases.has_value() && b.biases.has_value()) {
            out.biases = mx::concatenate({*a.biases, *b.biases}, 1);
        }
    }
    return out;
}

void erase_linear_keys(std::unordered_map<std::string, mx::array>& map, const std::string& prefix) {
    map.erase(prefix + ".weight");
    map.erase(prefix + ".scales");
    map.erase(prefix + ".biases");
    map.erase(prefix + ".bias");
}

// ---- KVCache & Recurrent ArraysCache ---------------------------------------

struct KVCache {
    static constexpr int STEP = 256;
    std::optional<mx::array> keys;
    std::optional<mx::array> values;
    int offset = 0;
    // Heterogeneous cross-line batching metadata (unused / zero overhead when has_left_pad == false)
    bool has_left_pad = false;
    std::optional<mx::array> left_pads_arr;    // [B, 1, 1, 1] int32
    std::optional<mx::array> rope_offsets_arr; // [B] int32

    std::pair<mx::array, mx::array> update_and_fetch(const mx::array& k, const mx::array& v) {
        int prev = offset;
        int B = k.shape(0);
        int H = k.shape(1);
        int T = k.shape(2);
        int Dk = k.shape(3);
        int Dv = v.shape(3);

        if (!keys.has_value() || (prev + T) > keys->shape(2)) {
            int n_steps = (STEP + T - 1) / STEP;
            int alloc = n_steps * STEP;
            auto new_k = mx::zeros({B, H, alloc, Dk}, k.dtype());
            auto new_v = mx::zeros({B, H, alloc, Dv}, v.dtype());
            if (keys.has_value()) {
                if (prev % STEP != 0) {
                    keys = mx::slice(*keys, {0, 0, 0, 0}, {B, H, prev, Dk});
                    values = mx::slice(*values, {0, 0, 0, 0}, {B, H, prev, Dv});
                }
                keys = mx::concatenate({*keys, new_k}, 2);
                values = mx::concatenate({*values, new_v}, 2);
            } else {
                keys = new_k;
                values = new_v;
            }
        }
        offset += T;
        if (has_left_pad && rope_offsets_arr.has_value()) {
            rope_offsets_arr = mx::add(*rope_offsets_arr, mx::array(T, mx::int32));
        }
        keys = mx::slice_update(*keys, k, {0, 0, prev, 0}, {B, H, offset, Dk});
        values = mx::slice_update(*values, v, {0, 0, prev, 0}, {B, H, offset, Dv});
        return {
            mx::slice(*keys, {0, 0, 0, 0}, {B, H, offset, Dk}),
            mx::slice(*values, {0, 0, 0, 0}, {B, H, offset, Dv})
        };
    }

    mx::array build_left_pad_mask() const {
        auto cols = mx::reshape(mx::arange(offset, mx::int32), {1, 1, 1, offset});
        return mx::greater_equal(cols, *left_pads_arr); // [B, 1, 1, offset] bool
    }

    KVCache snapshot() const {
        KVCache c;
        c.offset = offset;
        if (keys.has_value() && offset > 0) {
            auto ks = keys->shape();
            auto vs = values->shape();
            c.keys = mx::contiguous(mx::slice(*keys, {0, 0, 0, 0}, {ks[0], ks[1], offset, ks[3]}));
            c.values = mx::contiguous(mx::slice(*values, {0, 0, 0, 0}, {vs[0], vs[1], offset, vs[3]}));
        }
        return c;
    }

    KVCache tile_batch(int batch_size) const {
        if (batch_size == 1) return snapshot();
        KVCache c;
        c.offset = offset;
        if (keys.has_value() && offset > 0) {
            auto ks = keys->shape();
            auto vs = values->shape();
            auto k_trim = mx::slice(*keys, {0, 0, 0, 0}, {ks[0], ks[1], offset, ks[3]});
            auto v_trim = mx::slice(*values, {0, 0, 0, 0}, {vs[0], vs[1], offset, vs[3]});
            c.keys = mx::repeat(k_trim, batch_size, 0);
            c.values = mx::repeat(v_trim, batch_size, 0);
        }
        return c;
    }

    static KVCache merge_batch(const std::vector<const KVCache*>& items) {
        int B = static_cast<int>(items.size());
        if (B == 1) return items[0]->snapshot();
        int max_off = 0;
        bool any_pad = false;
        for (const auto* it : items) max_off = std::max(max_off, it->offset);
        std::vector<int32_t> pads(B, 0);
        std::vector<int32_t> orig_offs(B, 0);
        for (int b = 0; b < B; ++b) {
            orig_offs[b] = items[b]->offset;
            pads[b] = max_off - items[b]->offset;
            if (pads[b] > 0) any_pad = true;
        }
        KVCache out;
        out.offset = max_off;
        if (max_off > 0 && items[0]->keys.has_value()) {
            std::vector<mx::array> ks, vs;
            ks.reserve(B);
            vs.reserve(B);
            for (int b = 0; b < B; ++b) {
                auto ksh = items[b]->keys->shape();
                auto vsh = items[b]->values->shape();
                auto kt = mx::slice(*items[b]->keys, {0, 0, 0, 0}, {1, ksh[1], items[b]->offset, ksh[3]});
                auto vt = mx::slice(*items[b]->values, {0, 0, 0, 0}, {1, vsh[1], items[b]->offset, vsh[3]});
                if (pads[b] > 0) {
                    kt = mx::pad(kt, {{0, 0}, {0, 0}, {pads[b], 0}, {0, 0}});
                    vt = mx::pad(vt, {{0, 0}, {0, 0}, {pads[b], 0}, {0, 0}});
                }
                ks.push_back(std::move(kt));
                vs.push_back(std::move(vt));
            }
            out.keys = mx::concatenate(ks, 0);
            out.values = mx::concatenate(vs, 0);
        }
        if (any_pad) {
            out.has_left_pad = true;
            out.left_pads_arr = mx::array(pads.data(), {B, 1, 1, 1}, mx::int32);
            out.rope_offsets_arr = mx::array(orig_offs.data(), {B}, mx::int32);
        }
        return out;
    }

    void collect_eval(std::vector<mx::array>& out) const {
        if (keys.has_value()) out.push_back(*keys);
        if (values.has_value()) out.push_back(*values);
        if (left_pads_arr.has_value()) out.push_back(*left_pads_arr);
        if (rope_offsets_arr.has_value()) out.push_back(*rope_offsets_arr);
    }
};

struct LayerCache {
    bool is_linear = false;
    KVCache kv;
    std::optional<mx::array> conv_state;
    std::optional<mx::array> ssm_state;

    LayerCache snapshot() const {
        LayerCache c;
        c.is_linear = is_linear;
        if (is_linear) {
            c.conv_state = conv_state;
            c.ssm_state = ssm_state;
        } else {
            c.kv = kv.snapshot();
        }
        return c;
    }

    LayerCache tile_batch(int batch_size) const {
        if (batch_size == 1) return snapshot();
        LayerCache c;
        c.is_linear = is_linear;
        if (is_linear) {
            if (conv_state.has_value()) c.conv_state = mx::repeat(*conv_state, batch_size, 0);
            if (ssm_state.has_value()) c.ssm_state = mx::repeat(*ssm_state, batch_size, 0);
        } else {
            c.kv = kv.tile_batch(batch_size);
        }
        return c;
    }

    static LayerCache merge_batch(const std::vector<const LayerCache*>& items) {
        if (items.size() == 1) return items[0]->snapshot();
        LayerCache c;
        c.is_linear = items[0]->is_linear;
        if (c.is_linear) {
            if (items[0]->conv_state.has_value()) {
                std::vector<mx::array> cs;
                cs.reserve(items.size());
                for (const auto* it : items) cs.push_back(*it->conv_state);
                c.conv_state = mx::concatenate(cs, 0);
            }
            if (items[0]->ssm_state.has_value()) {
                std::vector<mx::array> ss;
                ss.reserve(items.size());
                for (const auto* it : items) ss.push_back(*it->ssm_state);
                c.ssm_state = mx::concatenate(ss, 0);
            }
        } else {
            std::vector<const KVCache*> kvs;
            kvs.reserve(items.size());
            for (const auto* it : items) kvs.push_back(&it->kv);
            c.kv = KVCache::merge_batch(kvs);
        }
        return c;
    }

    void collect_eval(std::vector<mx::array>& out) const {
        if (is_linear) {
            if (conv_state.has_value()) out.push_back(*conv_state);
            if (ssm_state.has_value()) out.push_back(*ssm_state);
        } else {
            kv.collect_eval(out);
        }
    }
};

struct ModelCaches {
    std::vector<LayerCache> backbone;
    std::vector<KVCache> tower;

    ModelCaches snapshot() const {
        ModelCaches out;
        out.backbone.reserve(backbone.size());
        for (const auto& b : backbone) out.backbone.push_back(b.snapshot());
        out.tower.reserve(tower.size());
        for (const auto& t : tower) out.tower.push_back(t.snapshot());
        return out;
    }

    ModelCaches tile_batch(int batch_size) const {
        ModelCaches out;
        out.backbone.reserve(backbone.size());
        for (const auto& b : backbone) out.backbone.push_back(b.tile_batch(batch_size));
        out.tower.reserve(tower.size());
        for (const auto& t : tower) out.tower.push_back(t.tile_batch(batch_size));
        return out;
    }

    static ModelCaches merge_batch(const std::vector<const ModelCaches*>& items) {
        if (items.size() == 1) return items[0]->snapshot();
        ModelCaches out;
        size_t nb = items[0]->backbone.size();
        size_t nt = items[0]->tower.size();
        out.backbone.reserve(nb);
        for (size_t i = 0; i < nb; ++i) {
            std::vector<const LayerCache*> ls;
            ls.reserve(items.size());
            for (const auto* m : items) ls.push_back(&m->backbone[i]);
            out.backbone.push_back(LayerCache::merge_batch(ls));
        }
        out.tower.reserve(nt);
        for (size_t i = 0; i < nt; ++i) {
            std::vector<const KVCache*> ks;
            ks.reserve(items.size());
            for (const auto* m : items) ks.push_back(&m->tower[i]);
            out.tower.push_back(KVCache::merge_batch(ks));
        }
        return out;
    }

    void collect_eval(std::vector<mx::array>& out) const {
        for (const auto& b : backbone) b.collect_eval(out);
        for (const auto& t : tower) t.collect_eval(out);
    }

    void save_to_safetensors(const fs::path& path, const std::string& prefix_key) const {
        std::unordered_map<std::string, mx::array> tensors;
        for (size_t i = 0; i < backbone.size(); ++i) {
            const auto& b = backbone[i];
            std::string p = "b." + std::to_string(i);
            if (b.is_linear) {
                if (b.conv_state.has_value()) tensors.emplace(p + ".conv", *b.conv_state);
                if (b.ssm_state.has_value()) tensors.emplace(p + ".ssm", *b.ssm_state);
            } else if (b.kv.keys.has_value() && b.kv.offset > 0) {
                auto ks = b.kv.keys->shape();
                auto vs = b.kv.values->shape();
                tensors.emplace(p + ".k", mx::contiguous(mx::slice(*b.kv.keys, {0, 0, 0, 0}, {ks[0], ks[1], b.kv.offset, ks[3]})));
                tensors.emplace(p + ".v", mx::contiguous(mx::slice(*b.kv.values, {0, 0, 0, 0}, {vs[0], vs[1], b.kv.offset, vs[3]})));
            }
        }
        for (size_t i = 0; i < tower.size(); ++i) {
            const auto& t = tower[i];
            if (t.keys.has_value() && t.offset > 0) {
                auto ks = t.keys->shape();
                auto vs = t.values->shape();
                std::string p = "t." + std::to_string(i);
                tensors.emplace(p + ".k", mx::contiguous(mx::slice(*t.keys, {0, 0, 0, 0}, {ks[0], ks[1], t.offset, ks[3]})));
                tensors.emplace(p + ".v", mx::contiguous(mx::slice(*t.values, {0, 0, 0, 0}, {vs[0], vs[1], t.offset, vs[3]})));
            }
        }
        if (tensors.empty()) return;
        std::unordered_map<std::string, std::string> meta = {
            {"schema", "quatts_prefix_v1"},
            {"key", prefix_key},
            {"b_layers", std::to_string(backbone.size())},
            {"t_layers", std::to_string(tower.size())},
        };
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        // Must end with `.safetensors` so mx::save_safetensors does not append another suffix
        auto tmp = path.parent_path() / (path.stem().string() + ".tmp.safetensors");
        mx::save_safetensors(tmp.string(), std::move(tensors), std::move(meta));
        fs::rename(tmp, path, ec);
    }

    static std::optional<ModelCaches> load_from_safetensors(
        const fs::path& path,
        const std::string& expected_key,
        const std::vector<bool>& backbone_is_linear,
        size_t num_tower_layers) {
        if (!fs::exists(path)) return std::nullopt;
        try {
            auto [tensors, meta] = mx::load_safetensors(path.string());
            auto it_s = meta.find("schema");
            auto it_k = meta.find("key");
            if (it_s == meta.end() || it_s->second != "quatts_prefix_v1") return std::nullopt;
            if (it_k == meta.end() || it_k->second != expected_key) return std::nullopt;

            ModelCaches out;
            out.backbone.resize(backbone_is_linear.size());
            for (size_t i = 0; i < backbone_is_linear.size(); ++i) {
                auto& b = out.backbone[i];
                b.is_linear = backbone_is_linear[i];
                std::string p = "b." + std::to_string(i);
                if (b.is_linear) {
                    auto ic = tensors.find(p + ".conv");
                    auto is = tensors.find(p + ".ssm");
                    if (ic == tensors.end() || is == tensors.end()) return std::nullopt;
                    b.conv_state = std::move(ic->second);
                    b.ssm_state = std::move(is->second);
                } else {
                    auto ik = tensors.find(p + ".k");
                    auto iv = tensors.find(p + ".v");
                    if (ik == tensors.end() || iv == tensors.end()) return std::nullopt;
                    b.kv.offset = ik->second.shape(2);
                    b.kv.keys = std::move(ik->second);
                    b.kv.values = std::move(iv->second);
                }
            }
            out.tower.resize(num_tower_layers);
            for (size_t i = 0; i < num_tower_layers; ++i) {
                std::string p = "t." + std::to_string(i);
                auto ik = tensors.find(p + ".k");
                auto iv = tensors.find(p + ".v");
                if (ik != tensors.end() && iv != tensors.end()) {
                    out.tower[i].offset = ik->second.shape(2);
                    out.tower[i].keys = std::move(ik->second);
                    out.tower[i].values = std::move(iv->second);
                }
            }
            std::vector<mx::array> to_eval;
            out.collect_eval(to_eval);
            mx::eval(to_eval);
            return out;
        } catch (...) {
            return std::nullopt;
        }
    }
};

// Native MLX SIMD/chunked GatedDeltaNet via `mx::fast::gated_delta_update`
// replaces any hand-rolled Metal kernel with zero JIT overhead and native mask support.

// ---- Backbone Modules ------------------------------------------------------

struct SparseMoeBlock {
    LinearWeight gates_all;         // fused [gate (256); shared_expert_gate (1)]
    int num_experts = 256;
    SwitchLinearWeight sw_gate_up;  // fused [sw_gate (512); sw_up (512)] along axis 1
    SwitchLinearWeight sw_down;
    LinearWeight shared_gate_up;    // fused [shared_gate_proj (512); shared_up_proj (512)]
    LinearWeight shared_down_proj;
    int top_k = 8;
    bool norm_topk_prob = true;

    mx::array forward(const mx::array& x) const {
        // Fused router gate + shared expert gate projection (1 matmul instead of 2)
        auto g_both = mx::split(gates_all.forward(x), mx::Shape{num_experts}, -1);
        const auto& gate_logits = g_both[0];
        const auto& sh_g_logits = g_both[1];

        mx::array inds{0};
        mx::array scores{0.0f};
        if (top_k == 8 && norm_topk_prob && gate_logits.shape(-1) == 256) {
            auto routed = moe_route_top8_fused(gate_logits);
            inds = routed.first;
            scores = routed.second;
        } else {
            auto gates = mx::softmax(gate_logits, -1, true);
            auto all_inds = mx::argpartition(gates, -top_k, -1);
            auto sh = all_inds.shape();
            mx::Shape start(sh.size(), 0);
            start.back() = sh.back() - top_k;
            inds = mx::slice(all_inds, start, sh);
            scores = mx::take_along_axis(gates, inds, -1);
            if (norm_topk_prob) {
                scores = mx::divide(scores, mx::sum(scores, -1, true));
            }
        }

        // SwitchGLU with fused gate+up gather_qmm (1 gather_qmm instead of 2!)
        auto x_exp = mx::expand_dims(x, {-3, -2});
        bool do_sort = inds.size() >= 64;
        mx::array x_in = x_exp;
        mx::array idx = inds;
        std::optional<mx::array> inv_order;
        auto orig_inds_shape = inds.shape();

        if (do_sort) {
            int M = inds.shape(-1);
            auto flat_inds = mx::flatten(inds);
            auto order = mx::argsort(flat_inds);
            inv_order = mx::argsort(order);
            auto x_flat = mx::flatten(x_exp, 0, -3);
            x_in = mx::take(x_flat, mx::floor_divide(order, mx::array(M, order.dtype())), 0);
            idx = mx::take(flat_inds, order, 0);
        }

        auto x_gu = mx::split(sw_gate_up.forward(x_in, idx, do_sort), 2, -1);
        auto act = swiglu_fused(x_gu[0], x_gu[1]);
        auto y = sw_down.forward(act, idx, do_sort);

        if (do_sort) {
            y = mx::take(y, *inv_order, 0);
            mx::Shape unflat = orig_inds_shape;
            unflat.push_back(y.shape(-2));
            unflat.push_back(y.shape(-1));
            y = mx::reshape(y, unflat);
        }
        y = mx::squeeze(y, -2);

        // Gated shared expert (fused gate+up qmm + fused combine)
        auto sh_gu = mx::split(shared_gate_up.forward(x), 2, -1);
        auto sh_h = swiglu_fused(sh_gu[0], sh_gu[1]);
        auto sh_y = shared_down_proj.forward(sh_h);
        return moe_combine_shared_fused(y, scores, sh_y, sh_g_logits);
    }
};

struct GatedDeltaNetLayer {
    LinearWeight in_proj_qkvz; // fused [in_proj_qkv (8192); in_proj_z (4096)]
    LinearWeight in_proj_ba;   // fused [in_proj_b (32); in_proj_a (32)]
    LinearWeight out_proj;
    mx::array conv1d_weight{0.0f};
    mx::array conv1d_w_s1{0.0f}; // pre-transposed [1, 4, 8192] for fused S==1 decode
    mx::array dt_bias{0.0f};
    mx::array A_log{0.0f};
    mx::array norm_weight{0.0f};
    int num_k_heads = 16;
    int num_v_heads = 32;
    int head_k_dim = 128;
    int head_v_dim = 128;
    int conv_kernel = 4;
    float eps = 1e-6f;

    mx::array forward(
        const mx::array& inputs,
        LayerCache& cache) const {
        int B = inputs.shape(0);
        int S = inputs.shape(1);
        int key_dim = num_k_heads * head_k_dim;
        int val_dim = num_v_heads * head_v_dim;
        int conv_dim = key_dim * 2 + val_dim;

        auto qkvz = mx::split(in_proj_qkvz.forward(inputs), mx::Shape{conv_dim}, -1);
        const auto& qkv = qkvz[0];
        auto z = mx::reshape(qkvz[1], {B, S, num_v_heads, head_v_dim});
        auto ba = mx::split(in_proj_ba.forward(inputs), 2, -1);
        const auto& b = ba[0];
        const auto& a = ba[1];

        mx::array conv_state = cache.conv_state.has_value()
            ? *cache.conv_state
            : mx::zeros({B, conv_kernel - 1, conv_dim}, inputs.dtype());
        auto conv_input = mx::concatenate({conv_state, qkv}, 1);
        int n_keep = conv_kernel - 1;
        int total_c = conv_input.shape(1);
        cache.conv_state = mx::slice(conv_input, {0, total_c - n_keep, 0}, {B, total_c, conv_dim});

        mx::array conv_out = (S == 1)
            ? gdn_conv_s1_fused(conv_input, conv1d_w_s1)
            : silu(mx::conv1d(conv_input, conv1d_weight, 1, 0, 1, conv_dim));
        auto parts = mx::split(conv_out, mx::Shape{key_dim, 2 * key_dim}, -1);
        auto q_raw = mx::reshape(parts[0], {B, S, num_k_heads, head_k_dim});
        auto k_raw = mx::reshape(parts[1], {B, S, num_k_heads, head_k_dim});
        auto v = mx::reshape(parts[2], {B, S, num_v_heads, head_v_dim});

        auto [q, k] = gdn_qk_norm_fused(q_raw, k_raw);

        auto beta = mx::sigmoid(b);
        auto g = compute_g_fused(A_log, a, dt_bias);

        auto res = mx::fast::gated_delta_update(q, k, v, g, beta, cache.ssm_state);
        cache.ssm_state = res[1];
        auto out = rms_norm_gated(res[0], norm_weight, z, eps);
        return out_proj.forward(mx::reshape(out, {B, S, val_dim}));
    }
};

struct FullAttentionLayer {
    LinearWeight qkv_proj; // fused [q_proj (8192); k_proj (512); v_proj (512)]
    LinearWeight o_proj;
    mx::array q_norm{0.0f};
    mx::array k_norm{0.0f};
    int n_head = 16;
    int n_kv = 2;
    int head_dim = 256;
    int rotary_dims = 64;
    float rope_theta = 1e7f;
    float eps = 1e-6f;

    mx::array forward(const mx::array& x, KVCache& cache) const {
        int B = x.shape(0);
        int L = x.shape(1);
        int q_total = n_head * head_dim * 2;
        int kv_dim = n_kv * head_dim;
        auto qkv = mx::split(qkv_proj.forward(x), mx::Shape{q_total, q_total + kv_dim}, -1);
        auto q_out = mx::reshape(qkv[0], {B, L, n_head, head_dim * 2});
        auto qg = mx::split(q_out, 2, -1);
        auto q = qg[0];
        auto gate = mx::reshape(qg[1], {B, L, n_head * head_dim});

        auto k = mx::reshape(qkv[1], {B, L, n_kv, head_dim});
        auto v = mx::reshape(qkv[2], {B, L, n_kv, head_dim});

        q = mx::transpose(fp32_rms_norm(q, q_norm, eps), {0, 2, 1, 3});
        k = mx::transpose(fp32_rms_norm(k, k_norm, eps), {0, 2, 1, 3});
        v = mx::transpose(v, {0, 2, 1, 3});

        if (cache.has_left_pad && cache.rope_offsets_arr.has_value()) {
            q = mx::fast::rope(q, rotary_dims, false, rope_theta, 1.0f, *cache.rope_offsets_arr);
            k = mx::fast::rope(k, rotary_dims, false, rope_theta, 1.0f, *cache.rope_offsets_arr);
        } else {
            q = mx::fast::rope(q, rotary_dims, false, rope_theta, 1.0f, cache.offset);
            k = mx::fast::rope(k, rotary_dims, false, rope_theta, 1.0f, cache.offset);
        }

        auto [k_all, v_all] = cache.update_and_fetch(k, v);
        float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        mx::array out = (cache.has_left_pad && L == 1)
            ? mx::fast::scaled_dot_product_attention(q, k_all, v_all, scale, -1, "", cache.build_left_pad_mask())
            : mx::fast::scaled_dot_product_attention(q, k_all, v_all, scale, -1, L > 1 ? "causal" : "");
        out = mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {B, L, n_head * head_dim});
        return o_proj.forward(gated_out_fused(out, gate));
    }
};

struct BackboneLayer {
    bool is_linear = false;
    mx::array input_layernorm{0.0f};
    mx::array post_attention_layernorm{0.0f};
    std::optional<GatedDeltaNetLayer> linear_attn;
    std::optional<FullAttentionLayer> self_attn;
    SparseMoeBlock mlp;
    float eps = 1e-6f;

    mx::array forward(
        const mx::array& x,
        LayerCache& cache) const {
        auto h_in = fp32_rms_norm(x, input_layernorm, eps);
        auto r = is_linear
            ? linear_attn->forward(h_in, cache)
            : self_attn->forward(h_in, cache.kv);
        auto [h, h_post] = add_rms_norm_fused(x, r, post_attention_layernorm, eps);
        auto m = mlp.forward(h_post);
        return mx::add(h, m);
    }
};

// ---- Audio Tower (4 shared + 9 residual layers) ----------------------------

struct TowerLayer {
    mx::array embedding_weight{0.0f};
    mx::array enorm{0.0f};
    mx::array hnorm{0.0f};
    LinearWeight eh_proj;
    // TowerBlock
    mx::array attention_norm{0.0f};
    LinearWeight wqkv;
    LinearWeight wo;
    mx::array q_norm{0.0f};
    mx::array k_norm{0.0f};
    mx::array ffn_norm{0.0f};
    LinearWeight w13; // fused [w1 (6144); w3 (6144)]
    LinearWeight w2;
    mx::array final_layernorm{0.0f};

    int n_head = 16;
    int n_kv = 2;
    int head_dim = 256;
    int rotary_dims = 64;
    int vocab_size = 4096;
    float rope_base = 1e7f;
    float eps = 1e-6f;

    mx::array forward(
        const mx::array& hidden,
        const mx::array& codes,
        const mx::array& semantic,
        KVCache& cache,
        const std::optional<mx::array>& extra) const {
        mx::array eh_in{0.0f};
        if (hidden.shape(1) == 1 && std::abs(eps - 1e-6f) < 1e-9f && vocab_size == 4096) {
            if (extra.has_value()) {
                static auto fn_extra = mx::compile([](const std::vector<mx::array>& in) {
                    // in: [emb_w, codes, semantic, extra, hidden, enorm, hnorm]
                    auto clipped = mx::clip(in[1], mx::array(0, mx::int32), mx::array(4095, mx::int32));
                    auto e = mx::take(in[0], clipped, 0);
                    e = mx::where(mx::expand_dims(in[2], -1), e, mx::zeros_like(e));
                    e = mx::add(e, in[3]);
                    auto en = mx::astype(mx::fast::rms_norm(mx::astype(e, mx::float32), in[5], 1e-6f), e.dtype());
                    auto hn = mx::astype(mx::fast::rms_norm(mx::astype(in[4], mx::float32), in[6], 1e-6f), in[4].dtype());
                    return std::vector<mx::array>{mx::concatenate({en, hn}, -1)};
                }, false);
                eh_in = fn_extra({embedding_weight, codes, semantic, *extra, hidden, enorm, hnorm})[0];
            } else {
                static auto fn_plain = mx::compile([](const std::vector<mx::array>& in) {
                    // in: [emb_w, codes, semantic, hidden, enorm, hnorm]
                    auto clipped = mx::clip(in[1], mx::array(0, mx::int32), mx::array(4095, mx::int32));
                    auto e = mx::take(in[0], clipped, 0);
                    e = mx::where(mx::expand_dims(in[2], -1), e, mx::zeros_like(e));
                    auto en = mx::astype(mx::fast::rms_norm(mx::astype(e, mx::float32), in[4], 1e-6f), e.dtype());
                    auto hn = mx::astype(mx::fast::rms_norm(mx::astype(in[3], mx::float32), in[5], 1e-6f), in[3].dtype());
                    return std::vector<mx::array>{mx::concatenate({en, hn}, -1)};
                }, false);
                eh_in = fn_plain({embedding_weight, codes, semantic, hidden, enorm, hnorm})[0];
            }
        } else {
            auto clipped = mx::clip(codes, mx::array(0, mx::int32), mx::array(vocab_size - 1, mx::int32));
            auto e = mx::take(embedding_weight, clipped, 0);
            auto zero_e = mx::zeros_like(e);
            e = mx::where(mx::expand_dims(semantic, -1), e, zero_e);
            if (extra.has_value()) {
                e = mx::add(e, *extra);
            }
            eh_in = mx::concatenate({fp32_rms_norm(e, enorm, eps), fp32_rms_norm(hidden, hnorm, eps)}, -1);
        }
        auto mixed = eh_proj.forward(eh_in);

        // Attention
        auto x_attn = fp32_rms_norm(mixed, attention_norm, eps);
        int B = x_attn.shape(0);
        int T = x_attn.shape(1);
        int qw = n_head * head_dim;
        int kvw = n_kv * head_dim;
        auto qgkv = mx::split(wqkv.forward(x_attn), mx::Shape{qw, 2 * qw, 2 * qw + kvw}, -1);
        auto q = fp32_rms_norm(mx::reshape(qgkv[0], {B, T, n_head, head_dim}), q_norm, eps);
        auto gate = qgkv[1];
        auto k = fp32_rms_norm(mx::reshape(qgkv[2], {B, T, n_kv, head_dim}), k_norm, eps);
        auto v = mx::transpose(mx::reshape(qgkv[3], {B, T, n_kv, head_dim}), {0, 2, 1, 3});

        auto qt = mx::transpose(q, {0, 2, 1, 3});
        auto kt = mx::transpose(k, {0, 2, 1, 3});
        if (cache.has_left_pad && cache.rope_offsets_arr.has_value()) {
            qt = mx::astype(mx::fast::rope(mx::astype(qt, mx::float32), rotary_dims, true, rope_base, 1.0f, *cache.rope_offsets_arr), qt.dtype());
            kt = mx::astype(mx::fast::rope(mx::astype(kt, mx::float32), rotary_dims, true, rope_base, 1.0f, *cache.rope_offsets_arr), kt.dtype());
        } else {
            qt = mx::astype(mx::fast::rope(mx::astype(qt, mx::float32), rotary_dims, true, rope_base, 1.0f, cache.offset), qt.dtype());
            kt = mx::astype(mx::fast::rope(mx::astype(kt, mx::float32), rotary_dims, true, rope_base, 1.0f, cache.offset), kt.dtype());
        }

        auto [k_all, v_all] = cache.update_and_fetch(kt, v);
        float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        mx::array attn_out = (cache.has_left_pad && T == 1)
            ? mx::fast::scaled_dot_product_attention(qt, k_all, v_all, scale, -1, "", cache.build_left_pad_mask())
            : mx::fast::scaled_dot_product_attention(qt, k_all, v_all, scale, -1, T > 1 ? "causal" : "");
        attn_out = mx::reshape(mx::transpose(attn_out, {0, 2, 1, 3}), {B, T, qw});
        auto wo_out = wo.forward(gated_out_fused(attn_out, gate));

        // MLP with fused residual + norm and fused w1+w3 projection
        auto [h, fh] = add_rms_norm_fused(mixed, wo_out, ffn_norm, eps);
        auto w13_parts = mx::split(w13.forward(fh), 2, -1);
        auto mlp_out = w2.forward(swiglu_fused(w13_parts[0], w13_parts[1]));
        auto [_h2, out] = add_rms_norm_fused(h, mlp_out, final_layernorm, eps);
        return mx::astype(out, mixed.dtype());
    }
};

// ---- Fish S1 DAC 44.1 kHz Causal Streaming Codec (Native MLX NLC layout) ---

struct FoldedConv1d {
    mx::array weight_mlx{0.0f}; // [out, k, in/g]
    std::optional<mx::array> bias;
    int stride = 1;
    int dilation = 1;
    int groups = 1;
    int eff_kernel = 1;
    int pad_left = 0;

    // Input/output in native MLX NLC layout: [B, L, C] (zero swapaxes!)
    mx::array forward_plain(const mx::array& x_nlc) const {
        auto y = mx::conv1d(x_nlc, weight_mlx, stride, 0, dilation, groups);
        if (bias.has_value()) y = mx::add(y, *bias);
        return y;
    }

    mx::array forward_causal(const mx::array& x_nlc) const {
        int len = x_nlc.shape(1);
        double n_frames = static_cast<double>(len - eff_kernel + pad_left) / stride + 1.0;
        int ideal = (static_cast<int>(std::ceil(n_frames)) - 1) * stride + (eff_kernel - pad_left);
        int extra = std::max(0, ideal - len);
        auto xp = mx::pad(x_nlc, {{0, 0}, {pad_left, extra}, {0, 0}});
        return forward_plain(xp);
    }

    mx::array step_causal(const mx::array& x_nlc, std::optional<mx::array>& buf) const {
        mx::array inp = x_nlc;
        if (pad_left > 0) {
            if (!buf.has_value()) {
                inp = mx::pad(x_nlc, {{0, 0}, {pad_left, 0}, {0, 0}});
            } else {
                inp = mx::concatenate({*buf, x_nlc}, 1);
            }
            int tot = inp.shape(1);
            buf = mx::slice(inp, {0, tot - pad_left, 0}, {inp.shape(0), tot, inp.shape(2)});
        }
        return forward_plain(inp);
    }
};

struct FoldedConvTranspose1d {
    mx::array weight_mlx{0.0f}; // [out, k, in/g]
    std::optional<mx::array> bias;
    int stride = 1;
    int kernel_size = 1;

    // Input/output in native MLX NLC layout: [B, L, C] (zero swapaxes!)
    mx::array forward_raw(const mx::array& x_nlc) const {
        auto y = mx::conv_transpose1d(x_nlc, weight_mlx, stride, 0, 1, 0, 1);
        if (bias.has_value()) y = mx::add(y, *bias);
        return y;
    }

    mx::array step_causal(const mx::array& x_nlc, std::optional<mx::array>& overlap) const {
        auto y = forward_raw(x_nlc);
        int valid = x_nlc.shape(1) * stride;
        if (overlap.has_value()) {
            mx::array carry = bias.has_value() ? mx::subtract(*overlap, *bias) : *overlap;
            int n = carry.shape(1);
            auto head = mx::add(mx::slice(y, {0, 0, 0}, {y.shape(0), n, y.shape(2)}), carry);
            auto tail = mx::slice(y, {0, n, 0}, {y.shape(0), y.shape(1), y.shape(2)});
            y = mx::concatenate({head, tail}, 1);
        }
        if (y.shape(1) > valid) {
            overlap = mx::slice(y, {0, valid, 0}, {y.shape(0), y.shape(1), y.shape(2)});
        } else {
            overlap = std::nullopt;
        }
        return mx::slice(y, {0, 0, 0}, {y.shape(0), valid, y.shape(2)});
    }
};

mx::array fold_wn(const mx::array& wg, const mx::array& wv) {
    // Normalize across all axes except dim 0
    std::vector<int> axes;
    for (int i = 1; i < wv.ndim(); ++i) axes.push_back(i);
    auto norm = mx::sqrt(mx::sum(mx::square(wv), axes, true));
    return mx::divide(mx::multiply(wg, wv), norm);
}

FoldedConv1d load_wn_conv1d(
    const std::unordered_map<std::string, mx::array>& map,
    const std::string& prefix,
    int stride, int dilation, int groups) {
    FoldedConv1d c;
    c.stride = stride;
    c.dilation = dilation;
    c.groups = groups;
    mx::array w{0.0f};
    if (map.count(prefix + ".weight_g")) {
        w = fold_wn(must_get(map, prefix + ".weight_g"), must_get(map, prefix + ".weight_v"));
    } else if (map.count(prefix + ".conv.parametrizations.weight.original0")) {
        w = fold_wn(must_get(map, prefix + ".conv.parametrizations.weight.original0"),
                    must_get(map, prefix + ".conv.parametrizations.weight.original1"));
    } else if (map.count(prefix + ".parametrizations.weight.original0")) {
        w = fold_wn(must_get(map, prefix + ".parametrizations.weight.original0"),
                    must_get(map, prefix + ".parametrizations.weight.original1"));
    } else if (map.count(prefix + ".conv.weight")) {
        w = must_get(map, prefix + ".conv.weight");
    } else {
        w = must_get(map, prefix + ".weight");
    }
    int k = w.shape(2);
    c.eff_kernel = (k - 1) * dilation + 1;
    c.pad_left = c.eff_kernel - stride;
    c.weight_mlx = mx::transpose(w, {0, 2, 1});
    if (map.count(prefix + ".bias")) c.bias = must_get(map, prefix + ".bias");
    else if (map.count(prefix + ".conv.bias")) c.bias = must_get(map, prefix + ".conv.bias");
    return c;
}

FoldedConvTranspose1d load_wn_conv_t1d(
    const std::unordered_map<std::string, mx::array>& map,
    const std::string& prefix,
    int stride) {
    FoldedConvTranspose1d c;
    c.stride = stride;
    mx::array w{0.0f};
    if (map.count(prefix + ".weight_g")) {
        w = fold_wn(must_get(map, prefix + ".weight_g"), must_get(map, prefix + ".weight_v"));
    } else if (map.count(prefix + ".conv.parametrizations.weight.original0")) {
        w = fold_wn(must_get(map, prefix + ".conv.parametrizations.weight.original0"),
                    must_get(map, prefix + ".conv.parametrizations.weight.original1"));
    } else if (map.count(prefix + ".conv.weight")) {
        w = must_get(map, prefix + ".conv.weight");
    } else {
        w = must_get(map, prefix + ".weight");
    }
    c.kernel_size = w.shape(2);
    c.weight_mlx = mx::transpose(w, {1, 2, 0});
    if (map.count(prefix + ".bias")) c.bias = must_get(map, prefix + ".bias");
    else if (map.count(prefix + ".conv.bias")) c.bias = must_get(map, prefix + ".conv.bias");
    return c;
}

inline mx::array snake1d(const mx::array& x, const mx::array& alpha) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        const auto& a = in[0];
        const auto& al = in[1];
        auto s = mx::sin(mx::multiply(al, a));
        auto inv = mx::reciprocal(mx::add(al, mx::array(1e-9f, al.dtype())));
        return std::vector<mx::array>{mx::add(a, mx::multiply(inv, mx::square(s)))};
    }, true);
    return fn({x, alpha})[0];
}

struct DacResidualUnit {
    mx::array alpha0{0.0f}; // [1, 1, C] (NLC)
    FoldedConv1d conv1;
    mx::array alpha2{0.0f}; // [1, 1, C] (NLC)
    FoldedConv1d conv3;

    mx::array forward_causal(const mx::array& x) const {
        auto y = snake1d(x, alpha0);
        y = conv1.forward_causal(y);
        y = snake1d(y, alpha2);
        y = conv3.forward_causal(y);
        int pad = x.shape(1) - y.shape(1);
        mx::array xr = pad > 0 ? mx::slice(x, {0, 0, 0}, {x.shape(0), x.shape(1) - pad, x.shape(2)}) : x;
        return mx::add(xr, y);
    }

    mx::array step(const mx::array& x, std::optional<mx::array>& b1, std::optional<mx::array>& b3) const {
        auto y = snake1d(x, alpha0);
        y = conv1.step_causal(y, b1);
        y = snake1d(y, alpha2);
        y = conv3.step_causal(y, b3);
        return mx::add(x, y);
    }
};

struct DacConvNeXt {
    FoldedConv1d dwconv;
    mx::array norm_w{0.0f};
    mx::array norm_b{0.0f};
    LinearWeight pwconv1;
    LinearWeight pwconv2;
    mx::array gamma{0.0f};

    // Native NLC: zero swapaxes!
    mx::array pointwise(const mx::array& inp, const mx::array& x) const {
        auto h = mx::fast::layer_norm(x, norm_w, norm_b, 1e-6f);
        h = pwconv2.forward(gelu_approx(pwconv1.forward(h)));
        return mx::add(inp, mx::multiply(gamma, h));
    }

    mx::array forward_causal(const mx::array& x) const {
        return pointwise(x, dwconv.forward_causal(x));
    }

    mx::array step(const mx::array& x, std::optional<mx::array>& buf) const {
        return pointwise(x, dwconv.step_causal(x, buf));
    }
};

inline std::pair<mx::array, mx::array> rotary_pair_fused(
    const mx::array& x0, const mx::array& x1, const mx::array& f0, const mx::array& f1) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        auto o0 = mx::subtract(mx::multiply(in[0], in[2]), mx::multiply(in[1], in[3]));
        auto o1 = mx::add(mx::multiply(in[1], in[2]), mx::multiply(in[0], in[3]));
        return std::vector<mx::array>{o0, o1};
    }, true);
    auto r = fn({x0, x1, f0, f1});
    return {r[0], r[1]};
}

struct DacTransformerLayer {
    mx::array attn_norm{0.0f};
    LinearWeight wqkv;
    LinearWeight wo;
    mx::array attn_scale{0.0f};
    mx::array ffn_norm{0.0f};
    LinearWeight w13; // fused [w1; w3]
    LinearWeight w2;
    mx::array ffn_scale{0.0f};
    int n_head = 16;
    int head_dim = 64;

    static mx::array apply_rotary(const mx::array& x, const mx::array& freqs_cis) {
        auto sh = x.shape(); // [B, T, H, D]
        auto xs = mx::reshape(mx::astype(x, mx::float32), {sh[0], sh[1], sh[2], sh[3] / 2, 2});
        auto f = mx::reshape(freqs_cis, {1, sh[1], 1, sh[3] / 2, 2});
        auto x_parts = mx::split(xs, 2, -1);
        auto f_parts = mx::split(f, 2, -1);
        auto [o0, o1] = rotary_pair_fused(x_parts[0], x_parts[1], f_parts[0], f_parts[1]);
        return mx::astype(mx::reshape(mx::concatenate({o0, o1}, -1), sh), x.dtype());
    }

    mx::array attend(const mx::array& q, const mx::array& k, const mx::array& v, const mx::array& mask) const {
        int B = q.shape(0), T = q.shape(1);
        auto qt = mx::transpose(q, {0, 2, 1, 3});
        auto kt = mx::transpose(k, {0, 2, 1, 3});
        auto vt = mx::transpose(v, {0, 2, 1, 3});
        float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        auto y = mx::fast::scaled_dot_product_attention(qt, kt, vt, scale, -1, "", mask);
        return wo.forward(mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {B, T, n_head * head_dim}));
    }

    static mx::array tf_rms(const mx::array& x, const mx::array& w) {
        return mx::fast::rms_norm(x, w, 1e-5f);
    }

    mx::array forward(const mx::array& x, const mx::array& freqs, const mx::array& mask) const {
        int B = x.shape(0), T = x.shape(1);
        auto qkv = mx::split(wqkv.forward(tf_rms(x, attn_norm)), 3, -1);
        auto q = apply_rotary(mx::reshape(qkv[0], {B, T, n_head, head_dim}), freqs);
        auto k = apply_rotary(mx::reshape(qkv[1], {B, T, n_head, head_dim}), freqs);
        auto v = mx::reshape(qkv[2], {B, T, n_head, head_dim});
        auto h = mx::add(x, mx::multiply(attend(q, k, v, mask), attn_scale));
        auto fh = tf_rms(h, ffn_norm);
        auto w13_p = mx::split(w13.forward(fh), 2, -1);
        auto mlp = w2.forward(swiglu_fused(w13_p[0], w13_p[1]));
        return mx::add(h, mx::multiply(mlp, ffn_scale));
    }

    mx::array step(
        const mx::array& x,
        const mx::array& freqs,
        const mx::array& mask,
        std::optional<std::pair<mx::array, mx::array>>& kv,
        int window_size) const {
        int B = x.shape(0), T = x.shape(1);
        auto qkv = mx::split(wqkv.forward(tf_rms(x, attn_norm)), 3, -1);
        auto q = mx::reshape(qkv[0], {B, T, n_head, head_dim});
        auto k = mx::reshape(qkv[1], {B, T, n_head, head_dim});
        auto v = mx::reshape(qkv[2], {B, T, n_head, head_dim});
        if (kv.has_value()) {
            k = mx::concatenate({kv->first, k}, 1);
            v = mx::concatenate({kv->second, v}, 1);
        }
        int keep = window_size - 1;
        int tot = k.shape(1);
        int start = std::max(0, tot - keep);
        kv = {
            mx::slice(k, {0, start, 0, 0}, {B, tot, n_head, head_dim}),
            mx::slice(v, {0, start, 0, 0}, {B, tot, n_head, head_dim})
        };
        auto f_q = mx::slice(freqs, {freqs.shape(0) - T, 0, 0}, {freqs.shape(0), freqs.shape(1), freqs.shape(2)});
        q = apply_rotary(q, f_q);
        k = apply_rotary(k, freqs);
        auto h = mx::add(x, mx::multiply(attend(q, k, v, mask), attn_scale));
        auto fh = tf_rms(h, ffn_norm);
        auto w13_p = mx::split(w13.forward(fh), 2, -1);
        auto mlp = w2.forward(swiglu_fused(w13_p[0], w13_p[1]));
        return mx::add(h, mx::multiply(mlp, ffn_scale));
    }
};

struct DacWindowTransformer {
    std::vector<DacTransformerLayer> layers;
    mx::array norm_w{0.0f};
    mx::array freqs_cis{0.0f};
    int window_size = 128;
    int block_size = 4096;

    // Native NLC [B, T, C]: zero swapaxes!
    mx::array forward_nlc(mx::array x) const {
        int T = x.shape(1);
        auto freqs = mx::slice(freqs_cis, {0, 0, 0}, {T, freqs_cis.shape(1), 2});
        auto rows = mx::expand_dims(mx::arange(T, mx::int32), 1);
        auto cols = mx::expand_dims(mx::arange(T, mx::int32), 0);
        auto valid = mx::maximum(mx::subtract(rows, mx::array(window_size - 1, mx::int32)), mx::array(0, mx::int32));
        auto mask_b = mx::logical_and(mx::greater_equal(cols, valid), mx::less_equal(cols, rows));
        auto mask = mx::astype(
            mx::where(mask_b, mx::array(0.0f, mx::float32), mx::array(-1e9f, mx::float32)),
            x.dtype());
        mask = mx::reshape(mask, {1, 1, T, T});
        for (const auto& layer : layers) {
            x = layer.forward(x, freqs, mask);
        }
        return mx::fast::rms_norm(x, norm_w, 1e-5f);
    }

    struct StreamState {
        std::vector<std::optional<std::pair<mx::array, mx::array>>> caches;
        int position = 0;
    };

    mx::array step_nlc(mx::array x, StreamState& st) const {
        if (st.caches.size() != layers.size()) st.caches.resize(layers.size());
        int T = x.shape(1);
        int cached = st.caches[0].has_value() ? st.caches[0]->first.shape(1) : 0;
        int total = cached + T;
        int start = std::min(st.position - cached, block_size - total);
        st.position += T;
        auto rows = mx::expand_dims(mx::arange(cached, total, mx::int32), 1);
        auto cols = mx::expand_dims(mx::arange(0, total, mx::int32), 0);
        auto mask_b = mx::logical_and(
            mx::less_equal(cols, rows),
            mx::greater(cols, mx::subtract(rows, mx::array(window_size, mx::int32))));
        auto mask = mx::astype(
            mx::where(mask_b, mx::array(0.0f, mx::float32), mx::array(-1e9f, mx::float32)),
            x.dtype());
        mask = mx::reshape(mask, {1, 1, T, total});
        auto freqs = mx::slice(freqs_cis, {start, 0, 0}, {start + total, freqs_cis.shape(1), 2});
        for (size_t i = 0; i < layers.size(); ++i) {
            x = layers[i].step(x, freqs, mask, st.caches[i], window_size);
        }
        return mx::fast::rms_norm(x, norm_w, 1e-5f);
    }
};

struct DacVQ {
    FoldedConv1d in_proj;
    FoldedConv1d out_proj;
    mx::array codebook{0.0f}; // [vocab, 8]

    mx::array from_codes(const mx::array& ids) const {
        // ids: [B, T] -> [B, T, 8] (already NLC!) -> out_proj -> [B, T, 1024]
        auto emb = mx::take(codebook, ids, 0);
        return out_proj.forward_plain(emb);
    }

    std::pair<mx::array, mx::array> encode(const mx::array& z_nlc) const {
        auto z_e = in_proj.forward_plain(z_nlc); // [B, T, D]
        int B = z_e.shape(0), T = z_e.shape(1), D = z_e.shape(2);
        auto enc = mx::reshape(z_e, {B * T, D});
        auto enc_n = mx::divide(enc, mx::maximum(mx::sqrt(mx::sum(mx::square(enc), 1, true)), mx::array(1e-12f, enc.dtype())));
        auto cb_n = mx::divide(codebook, mx::maximum(mx::sqrt(mx::sum(mx::square(codebook), 1, true)), mx::array(1e-12f, codebook.dtype())));
        auto dist = mx::add(
            mx::subtract(mx::sum(mx::square(enc_n), 1, true),
                         mx::multiply(mx::array(2.0f, enc.dtype()), mx::matmul(enc_n, mx::transpose(cb_n)))),
            mx::transpose(mx::sum(mx::square(cb_n), 1, true)));
        auto ids = mx::reshape(mx::argmax(mx::negative(dist), 1), {B, T});
        auto z_q = from_codes(ids);
        return {z_q, ids};
    }
};

struct DacEncoderBlock {
    DacResidualUnit res0, res1, res2;
    mx::array snake_alpha{0.0f}; // [1, 1, C] (NLC)
    FoldedConv1d down_conv;
    std::optional<DacWindowTransformer> transformer;

    mx::array forward(const mx::array& x) const {
        auto h = res0.forward_causal(x);
        h = res1.forward_causal(h);
        h = res2.forward_causal(h);
        h = snake1d(h, snake_alpha);
        h = down_conv.forward_causal(h);
        if (transformer.has_value()) {
            h = transformer->forward_nlc(h);
        }
        return h;
    }
};

struct DacDecoderBlock {
    mx::array snake_alpha{0.0f}; // [1, 1, C] (NLC)
    FoldedConvTranspose1d up_conv;
    DacResidualUnit res0, res1, res2;

    struct StreamState {
        std::optional<mx::array> up_overlap;
        std::optional<mx::array> r0_b1, r0_b3;
        std::optional<mx::array> r1_b1, r1_b3;
        std::optional<mx::array> r2_b1, r2_b3;
    };

    mx::array step(const mx::array& x, StreamState& st) const {
        auto h = snake1d(x, snake_alpha);
        h = up_conv.step_causal(h, st.up_overlap);
        h = res0.step(h, st.r0_b1, st.r0_b3);
        h = res1.step(h, st.r1_b1, st.r1_b3);
        h = res2.step(h, st.r2_b1, st.r2_b3);
        return h;
    }
};

inline mx::array load_snake_alpha_nlc(
    const std::unordered_map<std::string, mx::array>& map, const std::string& key) {
    return mx::reshape(must_get(map, key), {1, 1, -1});
}

DacWindowTransformer load_dac_transformer(
    const std::unordered_map<std::string, mx::array>& map,
    const std::string& prefix,
    int n_layer, int n_head, int head_dim, int window_size, int block_size) {
    DacWindowTransformer tf;
    tf.window_size = window_size;
    tf.block_size = block_size;
    tf.norm_w = must_get(map, prefix + ".norm.weight");
    tf.freqs_cis = must_get(map, prefix + ".freqs_cis");
    tf.layers.resize(n_layer);
    for (int i = 0; i < n_layer; ++i) {
        std::string lp = prefix + ".layers." + std::to_string(i);
        auto& l = tf.layers[i];
        l.n_head = n_head;
        l.head_dim = head_dim;
        l.attn_norm = must_get(map, lp + ".attention_norm.weight");
        l.wqkv = load_linear(map, lp + ".attention.wqkv");
        l.wo = load_linear(map, lp + ".attention.wo");
        l.attn_scale = must_get(map, lp + ".attention_layer_scale.gamma");
        l.ffn_norm = must_get(map, lp + ".ffn_norm.weight");
        l.w13 = fuse_linears({
            load_linear(map, lp + ".feed_forward.w1"),
            load_linear(map, lp + ".feed_forward.w3"),
        });
        l.w2 = load_linear(map, lp + ".feed_forward.w2");
        l.ffn_scale = must_get(map, lp + ".ffn_layer_scale.gamma");
    }
    return tf;
}

DacResidualUnit load_res_unit(const std::unordered_map<std::string, mx::array>& map, const std::string& prefix, int dilation) {
    DacResidualUnit u;
    u.alpha0 = load_snake_alpha_nlc(map, prefix + ".block.0.alpha");
    u.conv1 = load_wn_conv1d(map, prefix + ".block.1", 1, dilation, 1);
    u.alpha2 = load_snake_alpha_nlc(map, prefix + ".block.2.alpha");
    u.conv3 = load_wn_conv1d(map, prefix + ".block.3", 1, 1, 1);
    return u;
}

DacConvNeXt load_convnext(const std::unordered_map<std::string, mx::array>& map, const std::string& prefix, int dim) {
    DacConvNeXt b;
    b.dwconv = load_wn_conv1d(map, prefix + ".dwconv", 1, 1, dim);
    b.norm_w = must_get(map, prefix + ".norm.weight");
    b.norm_b = must_get(map, prefix + ".norm.bias");
    b.pwconv1 = load_linear(map, prefix + ".pwconv1");
    b.pwconv2 = load_linear(map, prefix + ".pwconv2");
    b.gamma = must_get(map, prefix + ".gamma");
    return b;
}

struct FishS1Dac {
    static constexpr int SAMPLE_RATE = 44100;
    static constexpr int FRAME_LENGTH = 2048; // 512 * 4

    // Encoder
    FoldedConv1d enc_in;
    std::vector<DacEncoderBlock> enc_blocks;
    mx::array enc_out_snake{0.0f};
    FoldedConv1d enc_out_conv;
    FoldedConv1d q_down0, q_down1;
    DacConvNeXt q_down_cn0, q_down_cn1;
    DacWindowTransformer q_pre;

    // Quantizers (1 semantic + 9 residual)
    DacVQ sem_vq;
    std::vector<DacVQ> res_vqs;

    // Decoder
    DacWindowTransformer q_post;
    FoldedConvTranspose1d q_up0, q_up1;
    DacConvNeXt q_up_cn0, q_up_cn1;
    FoldedConv1d dec_in;
    std::vector<DacDecoderBlock> dec_blocks;
    mx::array dec_out_snake{0.0f};
    FoldedConv1d dec_out_conv;

    void load(const std::string& codec_path) {
        auto [raw_map, _meta] = mx::load_safetensors(codec_path);

        // Encoder
        enc_in = load_wn_conv1d(raw_map, "encoder.block.0", 1, 1, 1);
        const int enc_strides[4] = {2, 4, 8, 8};
        enc_blocks.resize(4);
        for (int i = 0; i < 4; ++i) {
            std::string bp = "encoder.block." + std::to_string(i + 1);
            auto& eb = enc_blocks[i];
            eb.res0 = load_res_unit(raw_map, bp + ".block.0", 1);
            eb.res1 = load_res_unit(raw_map, bp + ".block.1", 3);
            eb.res2 = load_res_unit(raw_map, bp + ".block.2", 9);
            eb.snake_alpha = load_snake_alpha_nlc(raw_map, bp + ".block.3.alpha");
            eb.down_conv = load_wn_conv1d(raw_map, bp + ".block.4", enc_strides[i], 1, 1);
            if (i == 3) {
                eb.transformer = load_dac_transformer(raw_map, bp + ".block.5", 4, 16, 64, 512, 16384);
            }
        }
        enc_out_snake = load_snake_alpha_nlc(raw_map, "encoder.block.5.alpha");
        enc_out_conv = load_wn_conv1d(raw_map, "encoder.block.6", 1, 1, 1);

        q_down0 = load_wn_conv1d(raw_map, "quantizer.downsample.0.0", 2, 1, 1);
        q_down_cn0 = load_convnext(raw_map, "quantizer.downsample.0.1", 1024);
        q_down1 = load_wn_conv1d(raw_map, "quantizer.downsample.1.0", 2, 1, 1);
        q_down_cn1 = load_convnext(raw_map, "quantizer.downsample.1.1", 1024);
        q_pre = load_dac_transformer(raw_map, "quantizer.pre_module", 8, 16, 64, 128, 4096);

        // Quantizers
        auto load_vq = [&](const std::string& p) {
            DacVQ vq;
            vq.in_proj = load_wn_conv1d(raw_map, p + ".in_proj", 1, 1, 1);
            vq.out_proj = load_wn_conv1d(raw_map, p + ".out_proj", 1, 1, 1);
            vq.codebook = must_get(raw_map, p + ".codebook.weight");
            return vq;
        };
        sem_vq = load_vq("quantizer.semantic_quantizer.quantizers.0");
        res_vqs.resize(9);
        for (int i = 0; i < 9; ++i) {
            res_vqs[i] = load_vq("quantizer.quantizer.quantizers." + std::to_string(i));
        }

        // Decoder
        q_post = load_dac_transformer(raw_map, "quantizer.post_module", 8, 16, 64, 128, 4096);
        q_up0 = load_wn_conv_t1d(raw_map, "quantizer.upsample.0.0", 2);
        q_up_cn0 = load_convnext(raw_map, "quantizer.upsample.0.1", 1024);
        q_up1 = load_wn_conv_t1d(raw_map, "quantizer.upsample.1.0", 2);
        q_up_cn1 = load_convnext(raw_map, "quantizer.upsample.1.1", 1024);

        dec_in = load_wn_conv1d(raw_map, "decoder.model.0", 1, 1, 1);
        const int dec_strides[4] = {8, 8, 4, 2};
        dec_blocks.resize(4);
        for (int i = 0; i < 4; ++i) {
            std::string bp = "decoder.model." + std::to_string(i + 1);
            auto& db = dec_blocks[i];
            db.snake_alpha = load_snake_alpha_nlc(raw_map, bp + ".block.0.alpha");
            db.up_conv = load_wn_conv_t1d(raw_map, bp + ".block.1", dec_strides[i]);
            db.res0 = load_res_unit(raw_map, bp + ".block.2", 1);
            db.res1 = load_res_unit(raw_map, bp + ".block.3", 3);
            db.res2 = load_res_unit(raw_map, bp + ".block.4", 9);
        }
        dec_out_snake = load_snake_alpha_nlc(raw_map, "decoder.model.5.alpha");
        dec_out_conv = load_wn_conv1d(raw_map, "decoder.model.6", 1, 1, 1);

        // Materialize all folded conv weights, NLC alphas, and fused DAC transformer w13 immediately
        std::vector<mx::array> to_eval = {
            enc_in.weight_mlx, enc_out_snake, enc_out_conv.weight_mlx, q_down0.weight_mlx, q_down1.weight_mlx,
            q_up0.weight_mlx, q_up1.weight_mlx, dec_in.weight_mlx, dec_out_snake, dec_out_conv.weight_mlx,
            sem_vq.in_proj.weight_mlx, sem_vq.out_proj.weight_mlx
        };
        auto push_tf = [&](const DacWindowTransformer& tf) {
            for (const auto& l : tf.layers) to_eval.push_back(l.w13.weight);
        };
        push_tf(q_pre);
        push_tf(q_post);
        for (const auto& eb : enc_blocks) {
            to_eval.push_back(eb.snake_alpha);
            to_eval.push_back(eb.down_conv.weight_mlx);
            if (eb.transformer) push_tf(*eb.transformer);
        }
        for (const auto& db : dec_blocks) {
            to_eval.push_back(db.snake_alpha);
            to_eval.push_back(db.up_conv.weight_mlx);
            to_eval.push_back(db.res0.alpha0); to_eval.push_back(db.res0.alpha2);
            to_eval.push_back(db.res1.alpha0); to_eval.push_back(db.res1.alpha2);
            to_eval.push_back(db.res2.alpha0); to_eval.push_back(db.res2.alpha2);
        }
        for (const auto& vq : res_vqs) {
            to_eval.push_back(vq.in_proj.weight_mlx);
            to_eval.push_back(vq.out_proj.weight_mlx);
        }
        mx::eval(to_eval);
    }

    // Encode mono 44.1kHz float PCM -> [10, frames] int32 (native NLC)
    mx::array encode(const float* pcm, size_t n_samples) const {
        auto x = mx::array(pcm, {1, static_cast<int>(n_samples), 1}, mx::float32);
        int right_pad = static_cast<int>(std::ceil(static_cast<double>(n_samples) / FRAME_LENGTH)) * FRAME_LENGTH
            - static_cast<int>(n_samples);
        if (right_pad > 0) {
            x = mx::pad(x, {{0, 0}, {0, right_pad}, {0, 0}});
        }
        auto z = enc_in.forward_causal(x);
        for (const auto& eb : enc_blocks) z = eb.forward(z);
        z = enc_out_conv.forward_causal(snake1d(z, enc_out_snake));
        z = q_down_cn0.forward_causal(q_down0.forward_causal(z));
        z = q_down_cn1.forward_causal(q_down1.forward_causal(z));
        z = q_pre.forward_nlc(z);

        auto [sem_zq, sem_ids] = sem_vq.encode(z);
        auto residual = mx::subtract(z, sem_zq);
        std::vector<mx::array> all_ids;
        all_ids.push_back(sem_ids);
        for (const auto& rvq : res_vqs) {
            auto [rq, rids] = rvq.encode(residual);
            residual = mx::subtract(residual, rq);
            all_ids.push_back(rids);
        }
        auto stacked = mx::astype(mx::stack(all_ids, 1), mx::int32); // [1, 10, frames]
        auto out = mx::squeeze(stacked, 0);
        mx::eval(out);
        mx::clear_cache();
        return out;
    }

    // Decode a single trajectory `[10 * num_frames]` (codebook-major) in streaming 64-frame chunks.
    // Runs 100% in native MLX NLC layout (zero swapaxes!) and fits Apple Silicon SLC/L2 cache.
    std::vector<float> decode_codes(const int32_t* codes_cb_major, size_t num_frames) const {
        std::vector<float> pcm;
        if (num_frames == 0) return pcm;

        DacWindowTransformer::StreamState post_st;
        std::optional<mx::array> up0_ov, up0_cn_buf, up1_ov, up1_cn_buf;
        std::optional<mx::array> dec_in_buf, dec_out_buf;
        std::vector<DacDecoderBlock::StreamState> db_sts(dec_blocks.size());

        pcm.reserve(num_frames * FRAME_LENGTH);
        for (size_t begin = 0; begin < num_frames; begin += DECODE_FRAMES) {
            int chunk = static_cast<int>(std::min<size_t>(DECODE_FRAMES, num_frames - begin));
            std::vector<int32_t> piece_buf(10 * chunk);
            for (int cb = 0; cb < 10; ++cb) {
                std::memcpy(
                    &piece_buf[cb * chunk],
                    &codes_cb_major[cb * num_frames + begin],
                    chunk * sizeof(int32_t));
            }
            auto indices = mx::array(piece_buf.data(), {1, 10, chunk}, mx::int32);
            auto c0 = mx::clip(mx::squeeze(mx::slice(indices, {0, 0, 0}, {1, 1, chunk}), 1),
                               mx::array(0, mx::int32), mx::array(4095, mx::int32));
            auto z_q = sem_vq.from_codes(c0);
            for (int i = 0; i < 9; ++i) {
                auto ci = mx::clip(mx::squeeze(mx::slice(indices, {0, i + 1, 0}, {1, i + 2, chunk}), 1),
                                   mx::array(0, mx::int32), mx::array(1023, mx::int32));
                z_q = mx::add(z_q, res_vqs[i].from_codes(ci));
            }
            z_q = q_post.step_nlc(z_q, post_st);
            z_q = q_up_cn0.step(q_up0.step_causal(z_q, up0_ov), up0_cn_buf);
            z_q = q_up_cn1.step(q_up1.step_causal(z_q, up1_ov), up1_cn_buf);

            auto h = dec_in.step_causal(z_q, dec_in_buf);
            for (size_t i = 0; i < dec_blocks.size(); ++i) {
                h = dec_blocks[i].step(h, db_sts[i]);
            }
            h = mx::tanh(dec_out_conv.step_causal(snake1d(h, dec_out_snake), dec_out_buf));
            auto wav = mx::contiguous(mx::astype(mx::reshape(h, {-1}), mx::float32));
            mx::eval(wav);
            const float* ptr = wav.data<float>();
            pcm.insert(pcm.end(), ptr, ptr + wav.size());
        }
        return pcm;
    }
};

// ---- Sampling Helper (exact port of drama3.py::sample_top_k_top_p) ---------

mx::array sample_top_k_top_p(
    const mx::array& logits, // [B, V]
    float temperature,
    int top_k,
    float top_p,
    bool keep_crossing,
    const mx::array& rng_key) {
    float temp = std::max(temperature, MIN_TEMPERATURE);
    int V = logits.shape(-1);
    int k = (top_k <= 0) ? V : std::min(top_k, V);

    auto run_sample = [&](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        const auto& lg = in[0];
        const auto& t_arr = in[1];
        const auto& p_arr = in[2];
        const auto& key = in[3];
        auto x = mx::divide(mx::astype(lg, mx::float32), t_arr);
        x = mx::subtract(x, mx::max(x, -1, true));
        int B = x.shape(0);
        mx::array ids{0};
        mx::array values{0.0f};
        if (k < V) {
            auto part = mx::argpartition(mx::negative(x), k - 1, -1);
            ids = mx::slice(part, {0, 0}, {B, k});
            values = mx::take_along_axis(x, ids, -1);
            auto order = mx::argsort(mx::negative(values), -1);
            values = mx::take_along_axis(values, order, -1);
            ids = mx::take_along_axis(ids, order, -1);
        } else {
            ids = mx::argsort(mx::negative(x), -1);
            values = mx::take_along_axis(x, ids, -1);
        }
        auto probs = mx::exp(mx::subtract(values, mx::logsumexp(x, -1, true)));
        auto passed = mx::cumsum(probs, -1, false, !keep_crossing);
        auto ar = mx::greater(mx::arange(k, mx::int32), mx::array(0, mx::int32));
        auto dropped = mx::logical_and(mx::greater(passed, p_arr), ar);
        auto filtered = mx::where(dropped, mx::array(-INFINITY, mx::float32), values);
        auto choice = mx::random::categorical(filtered, -1, key);
        return {mx::squeeze(mx::take_along_axis(ids, mx::expand_dims(choice, -1), -1), -1)};
    };

    // Compiled fast paths for all 3 hot Drama 3 sampling shapes:
    // (1) Codebooks: V=4096, k=30, keep_crossing=false (9x/frame)
    // (2) Main primary: V=4097, k=4097, keep_crossing=true (1x/frame)
    // (3) Main RAS retry: V=4097, k=30, keep_crossing=true (1x/frame)
    if (V == 4096 && k == CODEBOOK_TOP_K && !keep_crossing) {
        static auto fn_cb = mx::compile([](const std::vector<mx::array>& in) -> std::vector<mx::array> {
            const auto& lg = in[0];
            auto x = mx::divide(mx::astype(lg, mx::float32), in[1]);
            x = mx::subtract(x, mx::max(x, -1, true));
            int B = x.shape(0);
            auto part = mx::argpartition(mx::negative(x), CODEBOOK_TOP_K - 1, -1);
            auto ids = mx::slice(part, {0, 0}, {B, CODEBOOK_TOP_K});
            auto values = mx::take_along_axis(x, ids, -1);
            auto order = mx::argsort(mx::negative(values), -1);
            values = mx::take_along_axis(values, order, -1);
            ids = mx::take_along_axis(ids, order, -1);
            auto probs = mx::exp(mx::subtract(values, mx::logsumexp(x, -1, true)));
            auto passed = mx::cumsum(probs, -1, false, true);
            auto ar = mx::greater(mx::arange(CODEBOOK_TOP_K, mx::int32), mx::array(0, mx::int32));
            auto dropped = mx::logical_and(mx::greater(passed, in[2]), ar);
            auto filtered = mx::where(dropped, mx::array(-INFINITY, mx::float32), values);
            auto choice = mx::random::categorical(filtered, -1, in[3]);
            return {mx::squeeze(mx::take_along_axis(ids, mx::expand_dims(choice, -1), -1), -1)};
        }, false);
        return fn_cb({logits, mx::array(temp, mx::float32), mx::array(top_p, mx::float32), rng_key})[0];
    }
    if (V == 4097 && k == 4097 && keep_crossing) {
        static auto fn_main = mx::compile([](const std::vector<mx::array>& in) -> std::vector<mx::array> {
            const auto& lg = in[0];
            auto x = mx::divide(mx::astype(lg, mx::float32), in[1]);
            x = mx::subtract(x, mx::max(x, -1, true));
            auto ids = mx::argsort(mx::negative(x), -1);
            auto values = mx::take_along_axis(x, ids, -1);
            auto probs = mx::exp(mx::subtract(values, mx::logsumexp(x, -1, true)));
            auto passed = mx::cumsum(probs, -1, false, false);
            auto ar = mx::greater(mx::arange(4097, mx::int32), mx::array(0, mx::int32));
            auto dropped = mx::logical_and(mx::greater(passed, in[2]), ar);
            auto filtered = mx::where(dropped, mx::array(-INFINITY, mx::float32), values);
            auto choice = mx::random::categorical(filtered, -1, in[3]);
            return {mx::squeeze(mx::take_along_axis(ids, mx::expand_dims(choice, -1), -1), -1)};
        }, false);
        return fn_main({logits, mx::array(temp, mx::float32), mx::array(top_p, mx::float32), rng_key})[0];
    }
    if (V == 4097 && k == RAS_TOP_K && keep_crossing) {
        static auto fn_ras = mx::compile([](const std::vector<mx::array>& in) -> std::vector<mx::array> {
            const auto& lg = in[0];
            auto x = mx::divide(mx::astype(lg, mx::float32), in[1]);
            x = mx::subtract(x, mx::max(x, -1, true));
            int B = x.shape(0);
            auto part = mx::argpartition(mx::negative(x), RAS_TOP_K - 1, -1);
            auto ids = mx::slice(part, {0, 0}, {B, RAS_TOP_K});
            auto values = mx::take_along_axis(x, ids, -1);
            auto order = mx::argsort(mx::negative(values), -1);
            values = mx::take_along_axis(values, order, -1);
            ids = mx::take_along_axis(ids, order, -1);
            auto probs = mx::exp(mx::subtract(values, mx::logsumexp(x, -1, true)));
            auto passed = mx::cumsum(probs, -1, false, false);
            auto ar = mx::greater(mx::arange(RAS_TOP_K, mx::int32), mx::array(0, mx::int32));
            auto dropped = mx::logical_and(mx::greater(passed, in[2]), ar);
            auto filtered = mx::where(dropped, mx::array(-INFINITY, mx::float32), values);
            auto choice = mx::random::categorical(filtered, -1, in[3]);
            return {mx::squeeze(mx::take_along_axis(ids, mx::expand_dims(choice, -1), -1), -1)};
        }, false);
        return fn_ras({logits, mx::array(temp, mx::float32), mx::array(top_p, mx::float32), rng_key})[0];
    }
    return run_sample({logits, mx::array(temp, mx::float32), mx::array(top_p, mx::float32), rng_key})[0];
}

// ---- Multi-Level Prefix Cache (RAM LRU + Persistent Disk KV + Re-Roll Line Cache)

std::string fnv1a_64_hex(const void* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

struct VoicePrefixLRU {
    size_t capacity = 6;
    fs::path disk_dir;
    std::list<std::pair<std::string, ModelCaches>> items;
    std::unordered_map<std::string, decltype(items)::iterator> index;

    fs::path disk_path_for(const std::string& key) const {
        return disk_dir / ("prefix_" + fnv1a_64_hex(key.data(), key.size()) + ".safetensors");
    }

    std::optional<ModelCaches> get_copy(
        const std::string& key,
        const std::vector<bool>& backbone_is_linear,
        size_t num_tower_layers) {
        auto it = index.find(key);
        if (it != index.end()) {
            items.splice(items.begin(), items, it->second);
            return it->second->second.snapshot();
        }
        if (!disk_dir.empty()) {
            auto loaded = ModelCaches::load_from_safetensors(
                disk_path_for(key), key, backbone_is_linear, num_tower_layers);
            if (loaded.has_value()) {
                put_ram(key, loaded->snapshot());
                return loaded;
            }
        }
        return std::nullopt;
    }

    void put_ram(const std::string& key, ModelCaches snapshot) {
        if (capacity == 0) return;
        auto it = index.find(key);
        if (it != index.end()) {
            items.erase(it->second);
            index.erase(it);
        }
        items.emplace_front(key, std::move(snapshot));
        index[key] = items.begin();
        while (items.size() > capacity) {
            auto last = std::prev(items.end());
            index.erase(last->first);
            items.pop_back();
        }
    }

    void put(const std::string& key, ModelCaches snapshot) {
        if (!disk_dir.empty()) {
            try {
                snapshot.save_to_safetensors(disk_path_for(key), key);
            } catch (...) {
                // Non-fatal: RAM cache still succeeds even if disk cache directory is read-only
            }
        }
        put_ram(key, std::move(snapshot));
    }

    void clear() {
        items.clear();
        index.clear();
    }
};

struct CachedLinePrefix {
    ModelCaches caches;
    mx::array hidden_b1{0.0f};
};

struct LinePrefixLRU {
    size_t capacity = 4;
    std::list<std::pair<std::string, CachedLinePrefix>> items;
    std::unordered_map<std::string, decltype(items)::iterator> index;

    std::optional<CachedLinePrefix> get_copy(const std::string& key) {
        auto it = index.find(key);
        if (it == index.end()) return std::nullopt;
        items.splice(items.begin(), items, it->second);
        CachedLinePrefix copy;
        copy.caches = it->second->second.caches.snapshot();
        copy.hidden_b1 = it->second->second.hidden_b1;
        return copy;
    }

    void put(const std::string& key, CachedLinePrefix entry) {
        if (capacity == 0) return;
        auto it = index.find(key);
        if (it != index.end()) {
            items.erase(it->second);
            index.erase(it);
        }
        items.emplace_front(key, std::move(entry));
        index[key] = items.begin();
        while (items.size() > capacity) {
            auto last = std::prev(items.end());
            index.erase(last->first);
            items.pop_back();
        }
    }

    void clear() {
        items.clear();
        index.clear();
    }
};

} // namespace

struct QuattsDrama3Handle {
    std::mutex mu;
    QuattsDrama3Config cfg;

    // Backbone
    mx::array embed_tokens{0.0f};
    std::vector<BackboneLayer> layers;
    mx::array final_norm{0.0f};
    LinearWeight semantic_head;
    mx::array candidate_ids{0};

    // Tower
    mx::array codebook_embeddings{0.0f};
    std::vector<TowerLayer> shared_layers;
    std::vector<TowerLayer> residual_layers;
    std::vector<LinearWeight> codebook_heads;

    // Codec
    FishS1Dac codec;

    // Multi-level prefix caches:
    //  1) `.qvoice` system prefix cache (RAM LRU + optional persistent safetensors disk store)
    //  2) Re-Roll line-level prefix cache (skips BOTH system + user prefill on repeated rerolls!)
    VoicePrefixLRU prefix_cache;
    LinePrefixLRU line_cache;
    std::vector<bool> backbone_is_linear;

    mx::array is_semantic(const mx::array& tokens) const {
        return mx::logical_and(
            mx::greater_equal(tokens, mx::array(cfg.semantic_begin, mx::int32)),
            mx::less_equal(tokens, mx::array(cfg.semantic_end, mx::int32)));
    }

    mx::array embedding_sum(const mx::array& frames, int first, int end) const {
        // frames: [B, T, 11]
        auto sh = frames.shape();
        auto slice_f = mx::slice(frames, {0, 0, 1 + first}, {sh[0], sh[1], 1 + end});
        auto offsets = mx::multiply(mx::arange(first, end, mx::int32), mx::array(cfg.tower_vocab_size, mx::int32));
        auto rows = mx::add(slice_f, offsets);
        return mx::sum(mx::take(codebook_embeddings, rows, 0), -2);
    }

    mx::array embed_backbone(const mx::array& frames) const {
        auto sh = frames.shape();
        auto main_tok = mx::squeeze(mx::slice(frames, {0, 0, 0}, {sh[0], sh[1], 1}), -1);
        auto text = mx::take(embed_tokens, main_tok, 0);
        int count = cfg.tower_backbone_codebooks;
        float inv_scale = 1.0f / std::sqrt(static_cast<float>(1 + count));
        auto mixed = mx::multiply(
            mx::add(text, embedding_sum(frames, 1, 1 + count)),
            mx::array(inv_scale, text.dtype()));
        auto sem = mx::expand_dims(is_semantic(main_tok), -1);
        return mx::where(sem, mixed, text);
    }

    mx::array backbone_forward(const mx::array& frames, std::vector<LayerCache>& b_cache) const {
        auto x = embed_backbone(frames);
        if (layers.empty()) {
            return fp32_rms_norm(x, final_norm, cfg.rms_norm_eps);
        }
        auto h_in = fp32_rms_norm(x, layers[0].input_layernorm, layers[0].eps);
        for (size_t i = 0; i < layers.size(); ++i) {
            auto r = layers[i].is_linear
                ? layers[i].linear_attn->forward(h_in, b_cache[i])
                : layers[i].self_attn->forward(h_in, b_cache[i].kv);
            auto [h, h_post] = add_rms_norm_fused(x, r, layers[i].post_attention_layernorm, layers[i].eps);
            auto m = layers[i].mlp.forward(h_post);
            const auto& next_w = (i + 1 < layers.size()) ? layers[i + 1].input_layernorm : final_norm;
            float next_eps = (i + 1 < layers.size()) ? layers[i + 1].eps : cfg.rms_norm_eps;
            auto [x_next, h_next] = add_rms_norm_fused(h, m, next_w, next_eps);
            x = std::move(x_next);
            h_in = std::move(h_next);
        }
        return h_in;
    }

    mx::array tower_enrich(
        mx::array hidden,
        const mx::array& c0,
        const mx::array& semantic,
        const mx::array& frames,
        std::vector<KVCache>& t_cache) const {
        auto unseen = embedding_sum(frames, 1 + cfg.tower_backbone_codebooks, cfg.tower_num_codebooks);
        auto sh = frames.shape();
        auto main_tok = mx::squeeze(mx::slice(frames, {0, 0, 0}, {sh[0], sh[1], 1}), -1);
        unseen = mx::where(mx::expand_dims(is_semantic(main_tok), -1), unseen, mx::zeros_like(unseen));
        for (size_t i = 0; i < shared_layers.size(); ++i) {
            std::optional<mx::array> extra = (i == 0) ? std::make_optional(unseen) : std::nullopt;
            hidden = shared_layers[i].forward(hidden, c0, semantic, t_cache[i], extra);
        }
        return hidden;
    }

    void tower_prefill(
        mx::array hidden,
        const mx::array& frames,
        const mx::array& next_frames,
        std::vector<KVCache>& t_cache) const {
        auto sh = next_frames.shape();
        auto next_main = mx::squeeze(mx::slice(next_frames, {0, 0, 0}, {sh[0], sh[1], 1}), -1);
        auto next_c0 = mx::squeeze(mx::slice(next_frames, {0, 0, 1}, {sh[0], sh[1], 2}), -1);
        auto sem = is_semantic(next_main);
        hidden = tower_enrich(hidden, next_c0, sem, frames, t_cache);
        size_t off = shared_layers.size();
        for (size_t i = 0; i < residual_layers.size(); ++i) {
            auto codes = mx::squeeze(mx::slice(next_frames, {0, 0, static_cast<int>(i + 1)},
                                               {sh[0], sh[1], static_cast<int>(i + 2)}), -1);
            hidden = residual_layers[i].forward(hidden, codes, sem, t_cache[off + i], std::nullopt);
        }
    }

    mx::array prefill_range(
        const mx::array& frames_b1, // [1, T, 11]
        ModelCaches& caches,
        int start,
        int stop) const {
        int last = frames_b1.shape(1) - 1;
        int W = frames_b1.shape(2);
        std::optional<mx::array> hidden;
        for (int begin = start; begin < stop; begin += PREFILL_CHUNK) {
            int end = std::min(begin + PREFILL_CHUNK, stop);
            auto f_chunk = mx::slice(frames_b1, {0, begin, 0}, {1, end, W});
            hidden = backbone_forward(f_chunk, caches.backbone);
            int labelled = std::min(end, last);
            if (labelled > begin) {
                int len = labelled - begin;
                auto h_sub = mx::slice(*hidden, {0, 0, 0}, {1, len, hidden->shape(2)});
                auto f_cur = mx::slice(frames_b1, {0, begin, 0}, {1, labelled, W});
                auto f_nxt = mx::slice(frames_b1, {0, begin + 1, 0}, {1, labelled + 1, W});
                tower_prefill(h_sub, f_cur, f_nxt, caches.tower);
            }
            std::vector<mx::array> to_eval = {*hidden};
            caches.collect_eval(to_eval);
            mx::eval(to_eval);
        }
        int ht = hidden->shape(1);
        return mx::slice(*hidden, {0, ht - 1, 0}, {1, ht, hidden->shape(2)});
    }

    ModelCaches make_empty_caches() const {
        ModelCaches c;
        c.backbone.resize(layers.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            c.backbone[i].is_linear = layers[i].is_linear;
        }
        c.tower.resize(shared_layers.size() + residual_layers.size());
        return c;
    }

    struct StepOut {
        mx::array new_frame;   // [B, 1, 11]
        mx::array next_hidden; // [B, 1, D]
        mx::array history;     // [B, RAS_WINDOW]
        mx::array main_tok;    // [B]
    };

    StepOut decode_step(
        const mx::array& hidden,  // [B, 1, D]
        const mx::array& frame,   // [B, 1, 11]
        const mx::array& history, // [B, RAS_WINDOW]
        ModelCaches& caches,
        float temperature,
        int top_k,
        float top_p,
        const mx::array& step_keys) const {
        int B = hidden.shape(0);
        // step_keys: [num_draws, 2] split from caller
        auto h0 = mx::squeeze(hidden, 1); // [B, D]
        auto logits = mx::astype(semantic_head.forward(h0), mx::float32);
        auto first_idx = sample_top_k_top_p(logits, temperature, top_k, top_p, true, mx::take(step_keys, mx::array(0, mx::int32), 0));
        auto retry_idx = sample_top_k_top_p(logits, RAS_TEMPERATURE, RAS_TOP_K, RAS_TOP_P, true, mx::take(step_keys, mx::array(1, mx::int32), 0));
        auto first = mx::take(candidate_ids, first_idx, 0);
        auto retry = mx::take(candidate_ids, retry_idx, 0);

        auto repeated = mx::any(mx::equal(history, mx::expand_dims(first, -1)), -1);
        auto main_tok = mx::where(mx::logical_and(repeated, is_semantic(first)), retry, first);
        auto c0 = mx::clip(mx::subtract(main_tok, mx::array(cfg.semantic_begin, mx::int32)),
                           mx::array(0, mx::int32), mx::array(cfg.tower_vocab_size - 1, mx::int32));
        auto sem = mx::expand_dims(is_semantic(main_tok), -1); // [B, 1]
        int head_top_k = (top_k <= 0) ? CODEBOOK_TOP_K : std::min(top_k, CODEBOOK_TOP_K);

        auto t_hidden = tower_enrich(hidden, mx::expand_dims(c0, -1), sem, frame, caches.tower);
        std::vector<mx::array> codes;
        codes.reserve(cfg.tower_num_codebooks);
        codes.push_back(mx::expand_dims(c0, -1)); // [B, 1]
        size_t off = shared_layers.size();
        for (size_t i = 0; i < residual_layers.size(); ++i) {
            t_hidden = residual_layers[i].forward(t_hidden, codes.back(), sem, caches.tower[off + i], std::nullopt);
            auto h_logits = codebook_heads[i].forward(mx::squeeze(t_hidden, 1));
            auto draw_key = mx::take(step_keys, mx::array(static_cast<int>(2 + i), mx::int32), 0);
            auto sampled = sample_top_k_top_p(h_logits, temperature, head_top_k, top_p, false, draw_key);
            codes.push_back(mx::expand_dims(sampled, -1));
        }

        std::vector<mx::array> frame_cols;
        frame_cols.reserve(1 + cfg.tower_num_codebooks);
        frame_cols.push_back(mx::expand_dims(main_tok, -1));
        for (const auto& c : codes) frame_cols.push_back(c);
        auto new_frame = mx::astype(mx::expand_dims(mx::concatenate(frame_cols, -1), 1), mx::int32); // [B, 1, 11]

        auto next_hidden = backbone_forward(new_frame, caches.backbone);
        auto hist_tail = mx::slice(history, {0, 1}, {B, RAS_WINDOW});
        auto next_history = mx::concatenate({hist_tail, mx::expand_dims(main_tok, -1)}, 1);
        return {new_frame, next_hidden, next_history, main_tok};
    }
};

extern "C" {

QuattsDrama3Handle* quatts_drama3_load(
    const char* model_dir,
    const QuattsDrama3Config* cfg,
    char* err_buf,
    size_t err_buf_len) {
    try {
        auto h = std::make_unique<QuattsDrama3Handle>();
        h->cfg = *cfg;
        h->prefix_cache.capacity = static_cast<size_t>(std::max(0, cfg->max_prefix_cache_voices));
        h->line_cache.capacity = std::min<size_t>(4, std::max<size_t>(1, h->prefix_cache.capacity));
        if (cfg->prefix_cache_dir && cfg->prefix_cache_dir[0] != '\0') {
            h->prefix_cache.disk_dir = fs::path(cfg->prefix_cache_dir);
        } else if (const char* env_dir = std::getenv("QUATTS_PREFIX_CACHE_DIR"); env_dir && env_dir[0] != '\0') {
            h->prefix_cache.disk_dir = fs::path(env_dir);
        }
        h->backbone_is_linear.resize(cfg->num_hidden_layers);
        for (int i = 0; i < cfg->num_hidden_layers; ++i) {
            h->backbone_is_linear[i] = ((i + 1) % cfg->full_attention_interval) != 0;
        }

        // Collect all model-*.safetensors shards in sorted order
        std::vector<fs::path> shards;
        for (const auto& entry : fs::directory_iterator(model_dir)) {
            auto fname = entry.path().filename().string();
            if (fname.rfind("model", 0) == 0 && entry.path().extension() == ".safetensors") {
                shards.push_back(entry.path());
            }
        }
        std::sort(shards.begin(), shards.end());
        if (shards.empty()) {
            write_err(err_buf, err_buf_len, "No model*.safetensors found in model_dir");
            return nullptr;
        }

        // Configure adaptive Metal wired memory limit BEFORE evaluating model weights
        // (respects host unified memory budget across 24GB/32GB/48GB/64GB/128GB Macs)
        if (mx::metal::is_available()) {
            uint64_t mem_bytes = 0;
            size_t len = sizeof(mem_bytes);
            if (sysctlbyname("hw.memsize", &mem_bytes, &len, nullptr, 0) == 0 && mem_bytes > 0) {
                size_t target = std::min<size_t>((static_cast<size_t>(mem_bytes) * 60) / 100, 38ULL << 30);
                if (target > (4ULL << 30)) {
                    mx::set_wired_limit(target);
                }
            }
        }

        std::unordered_map<std::string, mx::array> wmap;
        for (const auto& shard : shards) {
            auto [part, _m] = mx::load_safetensors(shard.string());
            for (auto& kv : part) {
                wmap.emplace(std::move(kv.first), std::move(kv.second));
            }
        }

        // Backbone weights
        h->embed_tokens = must_get(wmap, "backbone.model.embed_tokens.weight");
        h->final_norm = must_get(wmap, "backbone.model.norm.weight");
        h->semantic_head = load_linear(wmap, "semantic_head");

        int band = cfg->semantic_end - cfg->semantic_begin + 1;
        h->candidate_ids = mx::concatenate({
            mx::arange(cfg->semantic_begin, cfg->semantic_end + 1, mx::int32),
            mx::array({cfg->eos_id}, {1}, mx::int32)
        });
        mx::eval(h->candidate_ids);

        std::vector<mx::array> fused_to_eval;
        auto push_lin = [&](const LinearWeight& lw) {
            fused_to_eval.push_back(lw.weight);
            if (lw.scales) fused_to_eval.push_back(*lw.scales);
            if (lw.biases) fused_to_eval.push_back(*lw.biases);
            if (lw.bias) fused_to_eval.push_back(*lw.bias);
        };
        auto push_sw = [&](const SwitchLinearWeight& sw) {
            fused_to_eval.push_back(sw.weight);
            if (sw.scales) fused_to_eval.push_back(*sw.scales);
            if (sw.biases) fused_to_eval.push_back(*sw.biases);
        };

        h->layers.resize(cfg->num_hidden_layers);
        for (int i = 0; i < cfg->num_hidden_layers; ++i) {
            std::string lp = "backbone.model.layers." + std::to_string(i);
            auto& layer = h->layers[i];
            layer.is_linear = ((i + 1) % cfg->full_attention_interval) != 0;
            layer.eps = cfg->rms_norm_eps;
            layer.input_layernorm = must_get(wmap, lp + ".input_layernorm.weight");
            layer.post_attention_layernorm = must_get(wmap, lp + ".post_attention_layernorm.weight");

            if (layer.is_linear) {
                GatedDeltaNetLayer gdn;
                gdn.in_proj_qkvz = fuse_linears({
                    load_linear(wmap, lp + ".linear_attn.in_proj_qkv"),
                    load_linear(wmap, lp + ".linear_attn.in_proj_z"),
                });
                erase_linear_keys(wmap, lp + ".linear_attn.in_proj_qkv");
                erase_linear_keys(wmap, lp + ".linear_attn.in_proj_z");
                gdn.in_proj_ba = fuse_linears({
                    load_linear(wmap, lp + ".linear_attn.in_proj_b"),
                    load_linear(wmap, lp + ".linear_attn.in_proj_a"),
                });
                erase_linear_keys(wmap, lp + ".linear_attn.in_proj_b");
                erase_linear_keys(wmap, lp + ".linear_attn.in_proj_a");
                gdn.out_proj = load_linear(wmap, lp + ".linear_attn.out_proj");
                gdn.conv1d_weight = must_get(wmap, lp + ".linear_attn.conv1d.weight");
                gdn.conv1d_w_s1 = mx::contiguous(mx::transpose(gdn.conv1d_weight, {2, 1, 0})); // [1, 4, 8192]
                gdn.dt_bias = must_get(wmap, lp + ".linear_attn.dt_bias");
                gdn.A_log = must_get(wmap, lp + ".linear_attn.A_log");
                gdn.norm_weight = must_get(wmap, lp + ".linear_attn.norm.weight");
                gdn.num_k_heads = cfg->linear_num_key_heads;
                gdn.num_v_heads = cfg->linear_num_value_heads;
                gdn.head_k_dim = cfg->linear_key_head_dim;
                gdn.head_v_dim = cfg->linear_value_head_dim;
                gdn.conv_kernel = cfg->linear_conv_kernel_dim;
                gdn.eps = cfg->rms_norm_eps;
                push_lin(gdn.in_proj_qkvz);
                push_lin(gdn.in_proj_ba);
                fused_to_eval.push_back(gdn.conv1d_w_s1);
                layer.linear_attn = std::move(gdn);
            } else {
                FullAttentionLayer fa;
                fa.qkv_proj = fuse_linears({
                    load_linear(wmap, lp + ".self_attn.q_proj"),
                    load_linear(wmap, lp + ".self_attn.k_proj"),
                    load_linear(wmap, lp + ".self_attn.v_proj"),
                });
                erase_linear_keys(wmap, lp + ".self_attn.q_proj");
                erase_linear_keys(wmap, lp + ".self_attn.k_proj");
                erase_linear_keys(wmap, lp + ".self_attn.v_proj");
                fa.o_proj = load_linear(wmap, lp + ".self_attn.o_proj");
                fa.q_norm = must_get(wmap, lp + ".self_attn.q_norm.weight");
                fa.k_norm = must_get(wmap, lp + ".self_attn.k_norm.weight");
                fa.n_head = cfg->num_attention_heads;
                fa.n_kv = cfg->num_key_value_heads;
                fa.head_dim = cfg->head_dim;
                fa.rotary_dims = static_cast<int>(cfg->head_dim * cfg->partial_rotary_factor);
                fa.rope_theta = cfg->rope_theta;
                fa.eps = cfg->rms_norm_eps;
                push_lin(fa.qkv_proj);
                layer.self_attn = std::move(fa);
            }

            layer.mlp.top_k = cfg->num_experts_per_tok;
            layer.mlp.norm_topk_prob = cfg->norm_topk_prob != 0;
            auto g_lin = load_linear(wmap, lp + ".mlp.gate");
            layer.mlp.num_experts = g_lin.weight.shape(0);
            layer.mlp.gates_all = fuse_linears({
                g_lin,
                load_linear(wmap, lp + ".mlp.shared_expert_gate"),
            });
            erase_linear_keys(wmap, lp + ".mlp.gate");
            erase_linear_keys(wmap, lp + ".mlp.shared_expert_gate");

            layer.mlp.sw_gate_up = fuse_switch_linears(
                load_switch_linear(wmap, lp + ".mlp.switch_mlp.gate_proj"),
                load_switch_linear(wmap, lp + ".mlp.switch_mlp.up_proj"));
            erase_linear_keys(wmap, lp + ".mlp.switch_mlp.gate_proj");
            erase_linear_keys(wmap, lp + ".mlp.switch_mlp.up_proj");
            layer.mlp.sw_down = load_switch_linear(wmap, lp + ".mlp.switch_mlp.down_proj");

            layer.mlp.shared_gate_up = fuse_linears({
                load_linear(wmap, lp + ".mlp.shared_expert.gate_proj"),
                load_linear(wmap, lp + ".mlp.shared_expert.up_proj"),
            });
            erase_linear_keys(wmap, lp + ".mlp.shared_expert.gate_proj");
            erase_linear_keys(wmap, lp + ".mlp.shared_expert.up_proj");
            layer.mlp.shared_down_proj = load_linear(wmap, lp + ".mlp.shared_expert.down_proj");

            push_lin(layer.mlp.gates_all);
            push_sw(layer.mlp.sw_gate_up);
            push_lin(layer.mlp.shared_gate_up);

            // Periodically materialize fused switch weights and drop originals so peak load RAM stays flat
            if ((i + 1) % 8 == 0) {
                mx::eval(fused_to_eval);
                fused_to_eval.clear();
                mx::clear_cache();
            }
        }

        // Tower weights
        h->codebook_embeddings = must_get(wmap, "tower.codebook_embeddings.weight");
        auto load_tower_layer = [&](const std::string& p, bool enrichment) {
            TowerLayer tl;
            tl.n_head = cfg->tower_n_head;
            tl.n_kv = cfg->tower_n_kv;
            tl.head_dim = cfg->tower_head_dim;
            tl.rotary_dims = static_cast<int>(cfg->tower_head_dim * cfg->tower_rotary_percent);
            tl.vocab_size = cfg->tower_vocab_size;
            tl.rope_base = cfg->tower_rope_base;
            tl.eps = cfg->tower_norm_eps;
            tl.embedding_weight = must_get(
                wmap, enrichment ? (p + ".semantic_embedding.weight") : (p + ".codebook_embedding.weight"));
            tl.enorm = must_get(wmap, p + ".enorm.weight");
            tl.hnorm = must_get(wmap, p + ".hnorm.weight");
            tl.eh_proj = load_linear(wmap, p + ".eh_proj");
            tl.attention_norm = must_get(wmap, p + ".transformer_layer.attention_norm.weight");
            tl.wqkv = load_linear(wmap, p + ".transformer_layer.attention.wqkv");
            tl.wo = load_linear(wmap, p + ".transformer_layer.attention.wo");
            tl.q_norm = must_get(wmap, p + ".transformer_layer.attention.q_norm.weight");
            tl.k_norm = must_get(wmap, p + ".transformer_layer.attention.k_norm.weight");
            tl.ffn_norm = must_get(wmap, p + ".transformer_layer.ffn_norm.weight");
            tl.w13 = fuse_linears({
                load_linear(wmap, p + ".transformer_layer.feed_forward.w1"),
                load_linear(wmap, p + ".transformer_layer.feed_forward.w3"),
            });
            erase_linear_keys(wmap, p + ".transformer_layer.feed_forward.w1");
            erase_linear_keys(wmap, p + ".transformer_layer.feed_forward.w3");
            tl.w2 = load_linear(wmap, p + ".transformer_layer.feed_forward.w2");
            tl.final_layernorm = must_get(wmap, p + ".final_layernorm.weight");
            push_lin(tl.w13);
            return tl;
        };

        h->shared_layers.reserve(cfg->tower_shared_layers);
        for (int i = 0; i < cfg->tower_shared_layers; ++i) {
            h->shared_layers.push_back(load_tower_layer("tower.shared_layers." + std::to_string(i), true));
        }
        int n_res = cfg->tower_num_codebooks - 1;
        h->residual_layers.reserve(n_res);
        h->codebook_heads.reserve(n_res);
        for (int i = 0; i < n_res; ++i) {
            h->residual_layers.push_back(load_tower_layer("tower.residual_layers." + std::to_string(i), false));
            h->codebook_heads.push_back(load_linear(wmap, "tower.codebook_heads." + std::to_string(i)));
        }

        // Load Fish S1 DAC codec
        auto codec_path = fs::path(model_dir) / "codec.safetensors";
        if (!fs::exists(codec_path)) {
            write_err(err_buf, err_buf_len, "Missing codec.safetensors in model_dir");
            return nullptr;
        }
        h->codec.load(codec_path.string());

        // Evaluate all remaining loaded & fused weights cleanly
        std::vector<mx::array> all_w;
        all_w.reserve(wmap.size() + fused_to_eval.size());
        for (auto& kv : wmap) all_w.push_back(kv.second);
        for (auto& fw : fused_to_eval) all_w.push_back(fw);
        mx::eval(all_w);
        fused_to_eval.clear();
        wmap.clear();
        mx::clear_cache();

        (void)band;
        return h.release();
    } catch (const std::exception& e) {
        write_err(err_buf, err_buf_len, e.what());
        return nullptr;
    }
}

void quatts_drama3_free(QuattsDrama3Handle* handle) {
    delete handle;
    mx::clear_cache();
}

int32_t quatts_drama3_encode_audio(
    QuattsDrama3Handle* handle,
    const float* pcm_44k,
    size_t num_samples,
    int32_t** out_codes_flat,
    size_t* out_num_frames,
    char* err_buf,
    size_t err_buf_len) {
    if (!handle || !pcm_44k || num_samples == 0) {
        write_err(err_buf, err_buf_len, "Invalid arguments to encode_audio");
        return -1;
    }
    try {
        std::lock_guard<std::mutex> lock(handle->mu);
        auto codes = mx::contiguous(handle->codec.encode(pcm_44k, num_samples)); // [10, frames]
        mx::eval(codes);
        size_t n_cb = static_cast<size_t>(codes.shape(0));
        size_t n_fr = static_cast<size_t>(codes.shape(1));
        int32_t* buf = static_cast<int32_t*>(std::malloc(n_cb * n_fr * sizeof(int32_t)));
        std::memcpy(buf, codes.data<int32_t>(), n_cb * n_fr * sizeof(int32_t));
        *out_codes_flat = buf;
        *out_num_frames = n_fr;
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

void quatts_drama3_free_codes(int32_t* codes_flat) {
    std::free(codes_flat);
}

namespace {

void run_batched_decode_and_dac(
    QuattsDrama3Handle* handle,
    ModelCaches& live_caches,
    const mx::array& hidden,
    const mx::array& last_frame,
    const mx::array& history,
    const std::vector<uint64_t>& seeds,
    size_t max_frames,
    float temperature,
    float top_p,
    int32_t top_k,
    bool cache_hit,
    bool line_hit,
    std::chrono::steady_clock::time_point t0,
    std::chrono::steady_clock::time_point t_after_prefill,
    QuattsBatchResult* out_result) {
    int B = static_cast<int>(seeds.size());
    int W = 1 + handle->cfg.tower_num_codebooks;

    uint64_t mixed_seed = seeds[0];
    for (size_t i = 1; i < seeds.size(); ++i) {
        mixed_seed ^= seeds[i] * 0x9E3779B97F4A7C15ULL + (i << 6);
    }
    auto rng_key = mx::random::key(mixed_seed);
    int draws_per_step = 2 + (handle->cfg.tower_num_codebooks - 1);

    auto next_step_keys = [&]() {
        auto split_pair = mx::random::split(rng_key);
        rng_key = split_pair.first;
        return mx::random::split(split_pair.second, draws_per_step);
    };

    // Async pipelined batched autoregressive decode loop
    auto pending = handle->decode_step(
        hidden, last_frame, history, live_caches,
        temperature, top_k, top_p, next_step_keys());
    mx::async_eval({pending.new_frame, pending.next_hidden, pending.history, pending.main_tok});

    std::vector<bool> finished(B, false);
    std::vector<mx::array> all_step_frames;
    all_step_frames.reserve(max_frames);
    std::vector<std::vector<int32_t>> step_main_tokens;
    step_main_tokens.reserve(max_frames);
    int remaining = B;

    for (size_t step = 0; step < max_frames && remaining > 0; ++step) {
        auto cur = std::move(pending);
        if (step + 1 < max_frames) {
            pending = handle->decode_step(
                cur.next_hidden, cur.new_frame, cur.history, live_caches,
                temperature, top_k, top_p, next_step_keys());
            mx::async_eval({pending.new_frame, pending.next_hidden, pending.history, pending.main_tok});
        }

        mx::eval(cur.main_tok);
        const int32_t* main_ptr = cur.main_tok.data<int32_t>();
        std::vector<int32_t> toks(main_ptr, main_ptr + B);
        for (int b = 0; b < B; ++b) {
            if (!finished[b] && toks[b] == handle->cfg.eos_id) {
                finished[b] = true;
                --remaining;
            }
        }
        all_step_frames.push_back(cur.new_frame);
        step_main_tokens.push_back(std::move(toks));
    }

    // Release decode caches before bulk frame readback & DAC decoding
    live_caches = ModelCaches{};

    int n_cb = handle->cfg.tower_num_codebooks;
    std::vector<std::vector<int32_t>> per_take_frames(B);
    if (!all_step_frames.empty()) {
        auto stacked = mx::contiguous(mx::concatenate(all_step_frames, 1)); // [B, S, 11]
        mx::eval(stacked);
        const int32_t* flat = stacked.data<int32_t>();
        size_t S = all_step_frames.size();
        for (int b = 0; b < B; ++b) {
            std::optional<std::vector<int32_t>> held;
            bool hit_eos = false;
            for (size_t s = 0; s < S; ++s) {
                int32_t tok = step_main_tokens[s][b];
                if (tok == handle->cfg.eos_id) {
                    hit_eos = true;
                    break;
                }
                if (held.has_value()) {
                    per_take_frames[b].insert(per_take_frames[b].end(), held->begin(), held->end());
                    held = std::nullopt;
                }
                const int32_t* row = flat + (b * S + s) * W + 1;
                if (tok == handle->cfg.semantic_begin) {
                    held = std::vector<int32_t>(row, row + n_cb);
                } else {
                    per_take_frames[b].insert(per_take_frames[b].end(), row, row + n_cb);
                }
            }
            if (!hit_eos && held.has_value()) {
                per_take_frames[b].insert(per_take_frames[b].end(), held->begin(), held->end());
            }
        }
    }
    mx::clear_cache();

    auto t_after_ar = std::chrono::steady_clock::now();

    // Cache-resident B=1 native NLC streaming Fish S1 DAC decode per take
    auto* takes = static_cast<QuattsTakeResult*>(std::calloc(seeds.size(), sizeof(QuattsTakeResult)));
    for (int b = 0; b < B; ++b) {
        size_t n_fr = per_take_frames[b].size() / n_cb;
        std::vector<int32_t> codes_cb(n_cb * n_fr);
        for (size_t f = 0; f < n_fr; ++f) {
            for (int cb = 0; cb < n_cb; ++cb) {
                codes_cb[cb * n_fr + f] = per_take_frames[b][f * n_cb + cb];
            }
        }
        auto pcm = handle->codec.decode_codes(codes_cb.data(), n_fr);
        takes[b].seed = seeds[b];
        takes[b].num_frames = n_fr;
        takes[b].num_samples = pcm.size();
        if (!pcm.empty()) {
            takes[b].pcm_f32 = static_cast<float*>(std::malloc(pcm.size() * sizeof(float)));
            std::memcpy(takes[b].pcm_f32, pcm.data(), pcm.size() * sizeof(float));
        }
        if (!codes_cb.empty()) {
            takes[b].codes_flat = static_cast<int32_t*>(std::malloc(codes_cb.size() * sizeof(int32_t)));
            std::memcpy(takes[b].codes_flat, codes_cb.data(), codes_cb.size() * sizeof(int32_t));
        }
    }
    mx::clear_cache();

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    if (std::getenv("QUATTS_PROFILE") != nullptr) {
        double pre_ms = std::chrono::duration<double, std::milli>(t_after_prefill - t0).count();
        double ar_ms = std::chrono::duration<double, std::milli>(t_after_ar - t_after_prefill).count();
        double dac_ms = std::chrono::duration<double, std::milli>(t1 - t_after_ar).count();
        size_t steps = all_step_frames.size();
        std::fprintf(stderr,
            "[QUATTS_PROFILE] B=%d hit=%d line_hit=%d steps=%zu | prefill=%.1fms | ar=%.1fms (%.2fms/step) | dac=%.1fms | total=%.1fms\n",
            B, cache_hit ? 1 : 0, line_hit ? 1 : 0, steps, pre_ms, ar_ms,
            steps ? (ar_ms / steps) : 0.0, dac_ms, elapsed * 1000.0);
    }

    out_result->takes = takes;
    out_result->num_takes = seeds.size();
    out_result->prefix_cache_hit = cache_hit ? 1 : 0;
    out_result->elapsed_sec = elapsed;
    out_result->peak_memory_gb = static_cast<double>(mx::get_peak_memory()) / 1e9;
}

} // namespace

int32_t quatts_drama3_synthesize_batch(
    QuattsDrama3Handle* handle,
    const int32_t* frames_flat,
    size_t num_rows,
    size_t system_rows,
    const char* prefix_key,
    const uint64_t* seeds,
    size_t batch_size,
    size_t max_frames,
    float temperature,
    float top_p,
    int32_t top_k,
    QuattsBatchResult* out_result,
    char* err_buf,
    size_t err_buf_len) {
    if (!handle || !frames_flat || num_rows < 2 || batch_size == 0 || !seeds || !out_result) {
        write_err(err_buf, err_buf_len, "Invalid arguments to synthesize_batch");
        return -1;
    }
    try {
        std::lock_guard<std::mutex> lock(handle->mu);
        auto t0 = std::chrono::steady_clock::now();

        int W = 1 + handle->cfg.tower_num_codebooks;
        int T = static_cast<int>(num_rows);
        int sys_rows = static_cast<int>(system_rows);
        int B = static_cast<int>(batch_size);

        auto frames = mx::array(frames_flat, {1, T, W}, mx::int32);
        std::string pkey = prefix_key ? std::string(prefix_key) : "";
        std::string lkey = pkey + "|" + fnv1a_64_hex(frames_flat, num_rows * W * sizeof(int32_t));

        bool cache_hit = false;
        bool line_hit = false;
        ModelCaches caches;
        mx::array hidden_b1{0.0f};

        // Level-2 fast path: Re-Roll line-level cache hit skips BOTH system AND user prefill!
        auto lhit = handle->line_cache.get_copy(lkey);
        if (lhit.has_value()) {
            caches = std::move(lhit->caches);
            hidden_b1 = std::move(lhit->hidden_b1);
            cache_hit = true;
            line_hit = true;
        } else {
            // Level-1: `.qvoice` system prefix cache (RAM LRU -> optional persistent disk safetensors)
            if (!pkey.empty()) {
                auto hit = handle->prefix_cache.get_copy(
                    pkey, handle->backbone_is_linear, handle->shared_layers.size() + handle->residual_layers.size());
                if (hit.has_value()) {
                    caches = std::move(*hit);
                    cache_hit = true;
                }
            }
            if (!cache_hit) {
                caches = handle->make_empty_caches();
                handle->prefill_range(frames, caches, 0, sys_rows);
                if (!pkey.empty()) {
                    handle->prefix_cache.put(pkey, caches.snapshot());
                }
            }
            // Prefill user prompt ONCE at B=1 and store in Re-Roll line cache
            hidden_b1 = handle->prefill_range(frames, caches, sys_rows, T);
            CachedLinePrefix entry;
            entry.caches = caches.snapshot();
            entry.hidden_b1 = hidden_b1;
            handle->line_cache.put(lkey, std::move(entry));
        }
        auto t_after_prefill = std::chrono::steady_clock::now();

        // Tile state from B=1 -> B=batch_size for shared-prefix Batch Best-of-N
        ModelCaches live_caches = (B > 1) ? caches.tile_batch(B) : std::move(caches);
        auto hidden = (B > 1) ? mx::repeat(hidden_b1, B, 0) : hidden_b1;
        auto last_frame_b1 = mx::slice(frames, {0, T - 1, 0}, {1, T, W});
        auto last_frame = (B > 1) ? mx::repeat(last_frame_b1, B, 0) : last_frame_b1;

        int hist_start = std::max(0, T - RAS_WINDOW);
        auto hist_1d = mx::squeeze(mx::slice(frames, {0, hist_start, 0}, {1, T, 1}), -1);
        if (hist_1d.shape(1) < RAS_WINDOW) {
            hist_1d = mx::pad(hist_1d, {{0, 0}, {RAS_WINDOW - hist_1d.shape(1), 0}});
        }
        auto history = (B > 1) ? mx::repeat(hist_1d, B, 0) : hist_1d;

        std::vector<uint64_t> seed_vec(seeds, seeds + batch_size);
        run_batched_decode_and_dac(
            handle, live_caches, hidden, last_frame, history,
            seed_vec, max_frames, temperature, top_p, top_k,
            cache_hit, line_hit, t0, t_after_prefill, out_result);
        return 0;
    } catch (const std::exception& e) {
        mx::clear_cache();
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

int32_t quatts_drama3_synthesize_multi_line(
    QuattsDrama3Handle* handle,
    const QuattsLinePrompt* lines,
    size_t num_lines,
    const char* prefix_key,
    size_t max_frames,
    float temperature,
    float top_p,
    int32_t top_k,
    QuattsBatchResult* out_result,
    char* err_buf,
    size_t err_buf_len) {
    if (!handle || !lines || num_lines == 0 || !out_result) {
        write_err(err_buf, err_buf_len, "Invalid arguments to synthesize_multi_line");
        return -1;
    }
    if (num_lines == 1) {
        uint64_t seed = lines[0].seed;
        return quatts_drama3_synthesize_batch(
            handle, lines[0].frames_flat, lines[0].num_rows, lines[0].system_rows,
            prefix_key, &seed, 1, max_frames, temperature, top_p, top_k,
            out_result, err_buf, err_buf_len);
    }
    try {
        std::lock_guard<std::mutex> lock(handle->mu);
        auto t0 = std::chrono::steady_clock::now();

        int W = 1 + handle->cfg.tower_num_codebooks;
        int B = static_cast<int>(num_lines);
        std::string pkey = prefix_key ? std::string(prefix_key) : "";

        // 1. Load or prefill shared `.qvoice` system prefix ONCE at B=1
        bool cache_hit = false;
        ModelCaches base_sys;
        if (!pkey.empty()) {
            auto hit = handle->prefix_cache.get_copy(
                pkey, handle->backbone_is_linear, handle->shared_layers.size() + handle->residual_layers.size());
            if (hit.has_value()) {
                base_sys = std::move(*hit);
                cache_hit = true;
            }
        }
        if (!cache_hit) {
            int T0 = static_cast<int>(lines[0].num_rows);
            int sys0 = static_cast<int>(lines[0].system_rows);
            auto f0 = mx::array(lines[0].frames_flat, {1, T0, W}, mx::int32);
            base_sys = handle->make_empty_caches();
            handle->prefill_range(f0, base_sys, 0, sys0);
            if (!pkey.empty()) {
                handle->prefix_cache.put(pkey, base_sys.snapshot());
            }
        }

        // 2. Prefill each line's short user turn (using Re-Roll line cache when available)
        std::vector<ModelCaches> per_line_caches(B);
        std::vector<mx::array> hiddens, last_frames, histories;
        std::vector<uint64_t> seed_vec;
        hiddens.reserve(B);
        last_frames.reserve(B);
        histories.reserve(B);
        seed_vec.reserve(B);

        for (int b = 0; b < B; ++b) {
            if (!lines[b].frames_flat || lines[b].num_rows < 2) {
                write_err(err_buf, err_buf_len, "Invalid line prompt inside synthesize_multi_line");
                return -1;
            }
            int T = static_cast<int>(lines[b].num_rows);
            int sys_rows = static_cast<int>(lines[b].system_rows);
            auto frames = mx::array(lines[b].frames_flat, {1, T, W}, mx::int32);
            std::string lkey = pkey + "|" + fnv1a_64_hex(lines[b].frames_flat, lines[b].num_rows * W * sizeof(int32_t));

            auto lhit = handle->line_cache.get_copy(lkey);
            mx::array hb{0.0f};
            if (lhit.has_value()) {
                per_line_caches[b] = std::move(lhit->caches);
                hb = std::move(lhit->hidden_b1);
            } else {
                per_line_caches[b] = base_sys.snapshot();
                hb = handle->prefill_range(frames, per_line_caches[b], sys_rows, T);
            }
            hiddens.push_back(std::move(hb));
            last_frames.push_back(mx::slice(frames, {0, T - 1, 0}, {1, T, W}));

            int hist_start = std::max(0, T - RAS_WINDOW);
            auto hist_1d = mx::squeeze(mx::slice(frames, {0, hist_start, 0}, {1, T, 1}), -1);
            if (hist_1d.shape(1) < RAS_WINDOW) {
                hist_1d = mx::pad(hist_1d, {{0, 0}, {RAS_WINDOW - hist_1d.shape(1), 0}});
            }
            histories.push_back(std::move(hist_1d));
            seed_vec.push_back(lines[b].seed);
        }

        // 3. Merge heterogeneous-length line caches into ONE batched ModelCaches
        std::vector<const ModelCaches*> ptrs;
        ptrs.reserve(B);
        for (int b = 0; b < B; ++b) ptrs.push_back(&per_line_caches[b]);
        ModelCaches live_caches = ModelCaches::merge_batch(ptrs);
        per_line_caches.clear();

        auto hidden = mx::concatenate(hiddens, 0);
        auto last_frame = mx::concatenate(last_frames, 0);
        auto history = mx::concatenate(histories, 0);
        auto t_after_prefill = std::chrono::steady_clock::now();

        run_batched_decode_and_dac(
            handle, live_caches, hidden, last_frame, history,
            seed_vec, max_frames, temperature, top_p, top_k,
            cache_hit, false, t0, t_after_prefill, out_result);
        return 0;
    } catch (const std::exception& e) {
        mx::clear_cache();
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

void quatts_drama3_free_batch(QuattsBatchResult* result) {
    if (!result || !result->takes) return;
    for (size_t i = 0; i < result->num_takes; ++i) {
        std::free(result->takes[i].pcm_f32);
        std::free(result->takes[i].codes_flat);
    }
    std::free(result->takes);
    result->takes = nullptr;
    result->num_takes = 0;
}

void quatts_drama3_clear_prefix_cache(QuattsDrama3Handle* handle) {
    if (!handle) return;
    std::lock_guard<std::mutex> lock(handle->mu);
    handle->prefix_cache.clear();
    handle->line_cache.clear();
    mx::clear_cache();
}

void quatts_drama3_memory_stats(double* out_active_gb, double* out_peak_gb) {
    if (out_active_gb) *out_active_gb = static_cast<double>(mx::get_active_memory()) / 1e9;
    if (out_peak_gb) *out_peak_gb = static_cast<double>(mx::get_peak_memory()) / 1e9;
}

} // extern "C"
