#pragma once

#ifdef SFML_RENDER

namespace PHOENIX::Gui {

struct GuiContext;

// "Kymograph" window: space-time heatmaps of tracked line cuts, with
// optional k-space (spatial FFT) and spectrogram (temporal FFT) panels.
class TrackedCutsWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

   private:
    int   hist_window_    = 256;
    float fft_interval_s_ = 1.0f; // wall-clock seconds between FFT recomputes
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
