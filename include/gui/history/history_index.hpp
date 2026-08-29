#pragma once

#ifdef SFML_RENDER

#include <future>
#include <map>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "system/filehandler.hpp"

namespace PHOENIX {
class FileHandler;
}

namespace PHOENIX::Gui {

struct HistoryFrame {
    std::string key;         // e.g. "wavefunction_plus"
    double      t  = 0;      // simulation time from the file header
    int         Nc = 0, Nr = 0;
    double      Lx = 0, Ly = 0, dx = 0, dy = 0;
    std::string path;        // full path to the .txt file
};

// Lazy index over PHOENIX history-matrix .txt files (the timeoutput/ subfolder).
// scan() reads only the header line of every file (cheap); matrix data is loaded
// on demand via loadFrame(). Kept independent of the viewer UI so A2's
// diff/derivative/multi-frame work can reuse the same data layer.
class HistoryIndex {
   public:
    // Scan a directory for history matrices; clears previous contents.
    // Returns the number of frames found (0 when the dir is missing/empty).
    int scan( const std::string& dir );

    const std::vector<HistoryFrame>& frames() const { return frames_; }

    // Sorted unique matrix keys (e.g. "wavefunction_plus", "reservoir_plus").
    [[nodiscard]] std::vector<std::string> keys() const;

    int frameCount( const std::string& key ) const;
    // index into the key's frames (sorted by time). Returns nullptr on invalid index.
    [[nodiscard]] const HistoryFrame* frameAt( const std::string& key, int index ) const;

    // Load a frame's full complex data (Nc*Nr complex values: the real block
    // followed by the imaginary block). Returns false on read failure.
    [[nodiscard]] bool loadFrame( const FileHandler& fh, const HistoryFrame& f, std::vector<Type::complex>& out ) const;

    // Asynchronous equivalents: thin forwarders to FileHandler's read pool that
    // compute Nc*Nr from the frame (so the loader never re-parses the header)
    // and apply the kMaxFrameElements guard. requestFrame never blocks; the
    // returned shared future becomes ready when the read completes. Prefetched
    // paths already cached or in flight are ignored.
    [[nodiscard]] std::shared_future<std::shared_ptr<const FileHandler::LoadResult>>
        requestFrame( const FileHandler& fh, const HistoryFrame& f ) const;
    void prefetchFrames( const FileHandler& fh, const std::vector<const HistoryFrame*>& fs ) const;

   private:
    std::vector<HistoryFrame> frames_;                    // sorted by (key, t)
    std::map<std::string, size_t> key_offsets_;           // key -> first frame index
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
