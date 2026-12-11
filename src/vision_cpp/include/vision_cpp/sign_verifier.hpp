// Verifies that a detected "sign" really says STOP by running OCR on the sign crop.
//
// IGVC Self-Drive: every sign is red and the same size, only the printed word differs
// (STOP vs. decoys such as SOUP / IGVC), so the word is the only usable signal.
//
// Design
//   * Detections of the sign class are tracked across frames (IoU association).
//   * Once a track's box is tall enough in the *camera* image, its crop is handed to a worker
//     thread that runs Tesseract. The image thread never waits for OCR.
//   * Every OCR read is one vote (STOP / other word / unreadable). A track is published only after
//     `confirm_votes` STOP reads that outnumber the "other word" reads.
//   * process() never removes detections: it reports a SignStatus per detection and the caller
//     publishes confirmed ones as stop_sign and everything else as unknown.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "vision_cpp/model_helpers.hpp"  // Detection {x1,y1,x2,y2,score,label}

namespace vision_cpp {

enum class SignStatus : uint8_t {
  NotSign,  // detection of another class
  Pending,  // sign not (yet) read: too small / too few votes
  Decoy,    // read as some other word (SOUP, IGVC, ...)
  Stop,     // read as the target word
};

struct SignVerifierConfig {
  int sign_class = -1;                                       // detection label of the generic sign class
  std::string target_word = "STOP";
  std::vector<std::string> negative_words{"SOUP", "IGVC"};   // known decoys: used to break ties on garbled reads
  std::string tessdata_path;                                 // "" -> TESSDATA_PREFIX / system default
  int min_crop_px = 20;        // box height (camera pixels) needed before OCR is attempted
  int ocr_every_n = 2;         // frames between reads of a still-undecided track (x4 once decided)
  int confirm_votes = 2;       // STOP reads needed (and they must outnumber the others)
  int reject_votes = 2;        // other-word reads needed to mark a track as a decoy
  int min_word_conf = 40;      // Tesseract mean confidence (0..100) below which a read is ignored
  int max_edit = 1;            // tolerated edit distance to the target word (OCR slips like STO / ST0P)
  int track_ttl = 20;          // frames a track survives without a matching detection
  float track_iou = 0.2f;      // IoU needed to continue a track
  bool verbose = false;           // log every OCR read
  std::string debug_dir;          // if set, dump crops + preprocessed images + reads here
  int debug_max_files = 400;
  std::function<void(const std::string&)> log;
};

class SignVerifier {
 public:
  explicit SignVerifier(SignVerifierConfig cfg);  // throws std::runtime_error if Tesseract cannot start
  ~SignVerifier();
  SignVerifier(const SignVerifier&) = delete;
  SignVerifier& operator=(const SignVerifier&) = delete;

  // `dets` are in model-input coordinates (model_w x model_h); `img` is the raw camera frame
  // (w x h, `stride` bytes per row, `channels` = 3 or 4). Valid only for the duration of the call.
  // `status` is resized to dets.size() and holds the verdict for each detection (same order).
  void process(const std::vector<Detection>& dets, std::vector<SignStatus>& status, const uint8_t* img, int w, int h, int stride, int channels,
               bool bgr, int model_w, int model_h);

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace vision_cpp
