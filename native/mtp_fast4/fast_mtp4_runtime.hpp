// Copyright (c) 2026 onwx-open-source contributors. Apache-2.0 License.
#pragma once

/// \file fast_mtp4_runtime.hpp
/// \brief Shared single-hw_context control-packet switch hub and direct ELF writer
///        for the 4-row Qwen3.5-9B NPU MTP engine (delta, attn, lm, mtp).

#include "common/npu/qwen3_5vl_launch.hpp"
#include "npu_utils/npu_utils.hpp"
#include "utils/debug_utils.hpp"
#include "utils/utils.hpp"

#if !defined(FLM_USE_HRX)
#include "launch/txn/elf.hpp"
#endif

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace q38npu {

/// Attach aie2p-launchlib's direct TXN->ELF writer to avoid aiebu's ~4.5 ms
/// per-pass assembly latency and stdout noise. Set ONWX_MTP_USE_AIEBU=1 to A/B.
inline void attach_fast_elf_writer(npu_app& app) {
#if !defined(FLM_USE_HRX)
    const char* use_aiebu = std::getenv("ONWX_MTP_USE_AIEBU");
    if (!use_aiebu || std::strcmp(use_aiebu, "1") != 0) {
        app.set_elf_writer([](const uint32_t* w, size_t n) {
            return launch::txn::to_elf(std::vector<uint32_t>(w, w + n));
        });
    }
#else
    (void)app;
#endif
}

/// Manages qwen3_5_mtp.switches on the shared deltanet_layer_4 hw_context.
/// Contract (identical to qwen3_5vl_launch):
///   Outside any submitted runlist, the NPU array rests in `delta` (base xclbin).
///   Every runlist starts with `cold_delta`, performs warm transitions among
///   {delta, attn, lm, mtp}, and transitions back to `delta` before returning.
struct mtp_switch_hub {
    npu_app_manager* base_mgr = nullptr;
    qwen3_5vl_launch sw{
        {
            "cold_delta",
            "delta_then_attn", "attn_then_delta",
            "delta_then_lm",   "lm_then_delta",
            "attn_then_lm",    "lm_then_attn",
            "delta_then_mtp",  "mtp_then_delta",
            "lm_then_mtp",     "mtp_then_lm",
            "attn_then_mtp",   "mtp_then_attn",
        },
        "ONWX_MTP"
    };

    bool active() const { return sw.ready && base_mgr != nullptr; }

    bool init(npu_app_manager* delta_mgr, const std::string& xclbin_dir, bool preemption) {
        base_mgr = nullptr;
        if (!delta_mgr || preemption) return false;
        const std::string sw_file = utils::path_join(xclbin_dir, "qwen3_5_mtp.switches");
        if (sw.ensure(delta_mgr, sw_file)) {
            base_mgr = delta_mgr;
            DEBUG_BLOCK(1,
                header_print("onwx-mtp", "loaded qwen3_5_mtp.switches: delta/attn/lm/mtp share one hw_context");
            );
            return true;
        }
        return false;
    }

#if !defined(FLM_USE_HRX)
    xrt::runlist build_guest_runlist(const char* to_guest, xrt::run&& run, const char* back_to_delta) {
        if (!active()) throw std::runtime_error("mtp_switch_hub: not active");
        xrt::runlist rl = base_mgr->create_runlist();
        rl.add(sw.make_run("cold_delta"));
        rl.add(sw.make_run(to_guest));
        rl.add(std::move(run));
        rl.add(sw.make_run(back_to_delta));
        return rl;
    }

    void run_guest_single(const char* to_guest, xrt::run&& run, const char* back_to_delta, const char* where) {
        qwen3_5vl_array_lock lock(true);
        xrt::runlist rl = build_guest_runlist(to_guest, std::move(run), back_to_delta);
        rl.execute();
        flm::npu::wait_for_completion(rl, where);
    }

    void run_base_single(xrt::run&& run, const char* where) {
        if (!active()) throw std::runtime_error("mtp_switch_hub: not active");
        qwen3_5vl_array_lock lock(true);
        xrt::runlist rl = base_mgr->create_runlist();
        rl.add(sw.make_run("cold_delta"));
        rl.add(std::move(run));
        rl.execute();
        flm::npu::wait_for_completion(rl, where);
    }
#endif
};

} // namespace q38npu
