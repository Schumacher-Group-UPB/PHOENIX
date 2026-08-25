#pragma once

#ifdef SFML_RENDER

#include <map>
#include <string>

namespace PHOENIX::Gui {

struct GuiContext;

// "Benchmarking" window: per-kernel timing breakdown fed by the TimeIt
// instrumentation (through the backend BenchmarkExport aggregator).
//
// Layout: control bar (enable / record window / export filter / sample window /
// export) -> KPI strip -> sortable kernel table (optionally grouped) with a
// regression-reference column -> per-kernel histogram / trend detail.
class BenchmarkWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

   private:
    enum class SortCol { Name, Percent, Mean, Min, Max, Std, CV, Calls, Total, Bytes, GBs, PctPeak, Delta };
    enum class DetailMode { Histogram, Trend };

    int  hist_window_   = 256;
    bool grouped_       = true;
    std::string selected_name_; // kernel whose detail (histogram/trend) is shown
    DetailMode detail_mode_ = DetailMode::Histogram;

    // Regression reference: name -> mean_us at capture time.
    std::map<std::string, double> reference_;
    // Achieved GB/s at the moment the reference was captured. Snapshotting this
    // alongside the times is what turns the existing baseline button into a
    // cross-BACKEND comparison: capture on CUDA, restart on Vulkan, and the
    // delta says whether the kernels got slower or only the submits did.
    std::map<std::string, double> reference_gbs_;
    bool has_reference_ = false;

    std::string export_status_; // result message of the last manual export
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
