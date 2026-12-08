#include "vision_cpp/sign_verifier.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <thread>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <tesseract/baseapi.h>

namespace vision_cpp {
namespace {

enum class Vote { None, Stop, Other };
enum class Verdict { Pending, Stop, Other };

const char* verdict_name(Verdict v) { return v == Verdict::Stop ? "STOP" : v == Verdict::Other ? "decoy" : "pending"; }

int levenshtein(const std::string& a, const std::string& b) {
  std::vector<int> prev(b.size() + 1), cur(b.size() + 1);
  for (size_t j = 0; j <= b.size(); ++j) prev[j] = static_cast<int>(j);
  for (size_t i = 1; i <= a.size(); ++i) {
    cur[0] = static_cast<int>(i);
    for (size_t j = 1; j <= b.size(); ++j)
      cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1)});
    std::swap(prev, cur);
  }
  return prev[b.size()];
}

std::string to_upper_letters(const char* raw) {
  std::string s;
  if (!raw) return s;
  for (const char* p = raw; *p; ++p) {
    const unsigned char c = static_cast<unsigned char>(*p);
    if (std::isalpha(c)) s.push_back(static_cast<char>(std::toupper(c)));
  }
  return s;
}

float iou(float ax1, float ay1, float ax2, float ay2, float bx1, float by1, float bx2, float by2) {
  const float iw = std::min(ax2, bx2) - std::max(ax1, bx1), ih = std::min(ay2, by2) - std::max(ay1, by1);
  if (iw <= 0.f || ih <= 0.f) return 0.f;
  const float inter = iw * ih;
  const float uni = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
  return uni > 0.f ? inter / uni : 0.f;
}

// Sign crop (BGR) -> black text on white, ready for Tesseract; empty if no text-like blobs were found.
//   Red background has a low min(B,G,R), the white lettering a high one, so min-channel gives a clean
//   contrast that is independent of how saturated / bright the red is.
cv::Mat prepare_for_ocr(const cv::Mat& bgr) {
  if (bgr.cols < 8 || bgr.rows < 8) return {};
  // Keep the centre of the sign: drops the white rim and the pole / background around the octagon.
  const int mx = static_cast<int>(bgr.cols * 0.12), my = static_cast<int>(bgr.rows * 0.18);
  const cv::Rect inner(mx, my, bgr.cols - 2 * mx, bgr.rows - 2 * my);
  if (inner.width < 6 || inner.height < 6) return {};

  std::vector<cv::Mat> ch;
  cv::split(bgr(inner), ch);
  cv::Mat g;
  cv::min(ch[0], ch[1], g);
  cv::min(g, ch[2], g);

  const double target_h = 100.0, f = target_h / g.rows;
  cv::resize(g, g, cv::Size(), f, f, f > 1.0 ? cv::INTER_CUBIC : cv::INTER_AREA);
  cv::GaussianBlur(g, g, cv::Size(3, 3), 0);

  cv::Mat bw;
  cv::threshold(g, bw, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);  // white = bright = lettering
  if (cv::countNonZero(bw) > bw.total() / 2) cv::bitwise_not(bw, bw);  // lettering must be the minority

  // Drop blobs touching the crop border (rim / background) and specks.
  cv::Mat labels, stats, cent;
  const int n = cv::connectedComponentsWithStats(bw, labels, stats, cent, 8, CV_32S);
  const int min_area = std::max(20, static_cast<int>(bw.total() * 0.003));
  std::vector<uchar> keep(static_cast<size_t>(n), 0);
  for (int i = 1; i < n; ++i) {
    const int x = stats.at<int>(i, cv::CC_STAT_LEFT), y = stats.at<int>(i, cv::CC_STAT_TOP);
    const int w = stats.at<int>(i, cv::CC_STAT_WIDTH), h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
    const int a = stats.at<int>(i, cv::CC_STAT_AREA);
    const bool touches = x <= 0 || y <= 0 || x + w >= bw.cols || y + h >= bw.rows;
    keep[static_cast<size_t>(i)] = (!touches && a >= min_area) ? 255 : 0;
  }
  cv::Mat text(bw.size(), CV_8UC1, cv::Scalar(0));
  for (int r = 0; r < labels.rows; ++r) {
    const int* lr = labels.ptr<int>(r);
    uchar* tr = text.ptr<uchar>(r);
    for (int c = 0; c < labels.cols; ++c) tr[c] = keep[static_cast<size_t>(lr[c])];
  }
  if (cv::countNonZero(text) == 0) return {};

  cv::Rect box = cv::boundingRect(text);
  const int pad = 6;
  box.x = std::max(0, box.x - pad); box.y = std::max(0, box.y - pad);
  box.width = std::min(text.cols - box.x, box.width + 2 * pad);
  box.height = std::min(text.rows - box.y, box.height + 2 * pad);
  cv::Mat out;
  cv::bitwise_not(text(box), out);  // black text on white
  cv::copyMakeBorder(out, out, 16, 16, 16, 16, cv::BORDER_CONSTANT, cv::Scalar(255));
  return out;
}

}  // namespace

// -------------------------------------------------------------------------------------------------
struct SignVerifier::Impl {
  struct Track {
    int id = 0;
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    int64_t last_seen = 0, last_ocr = INT64_MIN / 2;
    int stop = 0, other = 0;
    Verdict v = Verdict::Pending;
  };
  struct Job { int id = 0; cv::Mat crop; int64_t frame = 0; };
  struct Result { int id = 0; Vote vote = Vote::None; std::string word; int conf = 0; };

  SignVerifierConfig cfg;
  tesseract::TessBaseAPI api;
  std::vector<Track> tracks;
  int next_id = 1;
  int64_t frame = 0;

  std::mutex m;
  std::condition_variable cond;
  Job job;
  bool has_job = false, quit = false;
  std::atomic<bool> busy{false};
  std::vector<Result> results;
  std::thread th;
  int dumped = 0;

  explicit Impl(SignVerifierConfig c) : cfg(std::move(c)) {
    for (auto& w : cfg.negative_words) w = to_upper_letters(w.c_str());
    cfg.target_word = to_upper_letters(cfg.target_word.c_str());
    setenv("OMP_THREAD_LIMIT", "1", 0);  // Tesseract's OpenMP would fight with the real-time image thread
    if (api.Init(cfg.tessdata_path.empty() ? nullptr : cfg.tessdata_path.c_str(), "eng", tesseract::OEM_LSTM_ONLY) != 0)
      throw std::runtime_error("Tesseract init failed (apt install tesseract-ocr-eng, or set sign_tessdata_path)");
    api.SetPageSegMode(tesseract::PSM_SINGLE_LINE);
    api.SetVariable("tessedit_char_whitelist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ");
    api.SetVariable("load_system_dawg", "0");  // no dictionary: IGVC / SOUP must not be "corrected"
    api.SetVariable("load_freq_dawg", "0");
    api.SetVariable("user_defined_dpi", "300");
    th = std::thread([this] { worker(); });
  }

  ~Impl() {
    { std::lock_guard<std::mutex> lk(m); quit = true; }
    cond.notify_all();
    if (th.joinable()) th.join();
    api.End();
  }

  void say(const std::string& s) const { if (cfg.log) cfg.log(s); }

  Vote classify(const std::string& w, int conf) const {
    if (w.size() < 2 || conf < cfg.min_word_conf) return Vote::None;
    const int dT = levenshtein(w, cfg.target_word);
    int dN = INT_MAX;
    for (const auto& n : cfg.negative_words) dN = std::min(dN, levenshtein(w, n));
    if (dT == 0) return Vote::Stop;
    if (dN == 0) return Vote::Other;
    if (dT <= cfg.max_edit && dT < dN) return Vote::Stop;   // slip, and clearly closer to STOP than to any decoy
    if (dN <= cfg.max_edit && dN < dT) return Vote::Other;
    if (dT > cfg.max_edit && w.size() >= 3) return Vote::Other;  // a confident read of some other word
    return Vote::None;                                          // ambiguous: no vote either way
  }

  Verdict verdict(const Track& t) const {
    if (t.stop >= cfg.confirm_votes && t.stop > t.other) return Verdict::Stop;
    if (t.other >= cfg.reject_votes && t.other > t.stop) return Verdict::Other;
    return Verdict::Pending;
  }

  void worker() {
    for (;;) {
      Job j;
      {
        std::unique_lock<std::mutex> lk(m);
        cond.wait(lk, [this] { return quit || has_job; });
        if (quit) return;
        j = std::move(job);
        has_job = false;
      }
      Result r;
      r.id = j.id;
      cv::Mat prep = prepare_for_ocr(j.crop);
      if (!prep.empty()) {
        api.SetImage(prep.data, prep.cols, prep.rows, 1, static_cast<int>(prep.step));
        std::unique_ptr<char[]> txt(api.GetUTF8Text());
        r.word = to_upper_letters(txt.get());
        r.conf = api.MeanTextConf();
        r.vote = classify(r.word, r.conf);
        api.Clear();
      }
      if (!cfg.debug_dir.empty() && dumped < cfg.debug_max_files) {
        const std::string base = cfg.debug_dir + "/t" + std::to_string(j.id) + "_f" + std::to_string(j.frame) + "_" +
                                 (r.word.empty() ? "none" : r.word) + "_c" + std::to_string(r.conf);
        cv::imwrite(base + "_crop.png", j.crop);
        if (!prep.empty()) cv::imwrite(base + "_ocr.png", prep);
        ++dumped;
      }
      {
        std::lock_guard<std::mutex> lk(m);
        results.push_back(std::move(r));
      }
      busy.store(false, std::memory_order_release);
    }
  }

  Track* find(int id) {
    for (auto& t : tracks) if (t.id == id) return &t;
    return nullptr;
  }

  void drain() {
    std::vector<Result> rs;
    { std::lock_guard<std::mutex> lk(m); rs.swap(results); }
    for (const auto& r : rs) {
      Track* t = find(r.id);
      if (!t) continue;
      if (r.vote == Vote::Stop) ++t->stop;
      else if (r.vote == Vote::Other) ++t->other;
      if (cfg.verbose)
        say("[sign] track " + std::to_string(t->id) + " read '" + r.word + "' conf " + std::to_string(r.conf) +
            " -> " + (r.vote == Vote::Stop ? "stop" : r.vote == Vote::Other ? "other" : "no vote") + " (stop " +
            std::to_string(t->stop) + " / other " + std::to_string(t->other) + ")");
      const Verdict nv = verdict(*t);
      if (nv != t->v) {
        say("[sign] track " + std::to_string(t->id) + ": " + verdict_name(t->v) + " -> " + verdict_name(nv) +
            " (stop " + std::to_string(t->stop) + " / other " + std::to_string(t->other) + ")");
        t->v = nv;
      }
    }
  }
};

// -------------------------------------------------------------------------------------------------
SignVerifier::SignVerifier(SignVerifierConfig cfg) : p_(std::make_unique<Impl>(std::move(cfg))) {}
SignVerifier::~SignVerifier() = default;

void SignVerifier::process(const std::vector<Detection>& dets, std::vector<SignStatus>& status, const uint8_t* img, int w, int h, int stride, int ch,
                           bool bgr, int mw, int mh) {
  Impl& s = *p_;
  ++s.frame;
  s.drain();

  const float sx = static_cast<float>(w) / mw, sy = static_cast<float>(h) / mh;
  std::vector<int> det_track(dets.size(), -1);
  std::vector<char> matched(s.tracks.size(), 0);

  // ---- associate sign detections with tracks ------------------------------------------------------
  for (size_t i = 0; i < dets.size(); ++i) {
    const Detection& d = dets[i];
    if (d.label != s.cfg.sign_class) continue;
    int best = -1;
    float best_iou = s.cfg.track_iou;
    for (size_t k = 0; k < s.tracks.size(); ++k) {
      if (matched[k]) continue;
      const auto& t = s.tracks[k];
      const float v = iou(d.x1, d.y1, d.x2, d.y2, t.x1, t.y1, t.x2, t.y2);
      if (v >= best_iou) { best_iou = v; best = static_cast<int>(k); }
    }
    if (best < 0) {
      Impl::Track t;
      t.id = s.next_id++;
      s.tracks.push_back(t);
      matched.push_back(0);
      best = static_cast<int>(s.tracks.size()) - 1;
    }
    auto& t = s.tracks[static_cast<size_t>(best)];
    matched[static_cast<size_t>(best)] = 1;
    t.x1 = d.x1; t.y1 = d.y1; t.x2 = d.x2; t.y2 = d.y2;
    t.last_seen = s.frame;
    det_track[i] = best;
  }

  // ---- hand one crop to the OCR worker (undecided + tallest first) --------------------------------
  if (!s.busy.load(std::memory_order_acquire)) {
    int pick = -1;
    float pick_score = -1.f;
    for (size_t i = 0; i < dets.size(); ++i) {
      if (det_track[i] < 0) continue;
      const auto& t = s.tracks[static_cast<size_t>(det_track[i])];
      const float hpx = (t.y2 - t.y1) * sy;
      if (hpx < s.cfg.min_crop_px) continue;
      const int interval = t.v == Verdict::Pending ? s.cfg.ocr_every_n : s.cfg.ocr_every_n * 4;
      if (s.frame - t.last_ocr < interval) continue;
      const float score = hpx + (t.v == Verdict::Pending ? 1e6f : 0.f);
      if (score > pick_score) { pick_score = score; pick = static_cast<int>(i); }
    }
    if (pick >= 0) {
      auto& t = s.tracks[static_cast<size_t>(det_track[static_cast<size_t>(pick)])];
      const float bw = (t.x2 - t.x1) * sx, bh = (t.y2 - t.y1) * sy;
      const int px = static_cast<int>(bw * 0.06f), py = static_cast<int>(bh * 0.06f);
      const int x1 = std::max(0, static_cast<int>(t.x1 * sx) - px), y1 = std::max(0, static_cast<int>(t.y1 * sy) - py);
      const int x2 = std::min(w, static_cast<int>(t.x2 * sx) + px), y2 = std::min(h, static_cast<int>(t.y2 * sy) + py);
      if (x2 - x1 >= 8 && y2 - y1 >= 8) {
        const cv::Mat src(h, w, CV_8UC(ch), const_cast<uint8_t*>(img), static_cast<size_t>(stride));
        cv::Mat crop = src(cv::Rect(x1, y1, x2 - x1, y2 - y1)).clone();  // copy: `img` dies after this call
        if (ch == 4) cv::cvtColor(crop, crop, bgr ? cv::COLOR_BGRA2BGR : cv::COLOR_RGBA2BGR);
        else if (!bgr) cv::cvtColor(crop, crop, cv::COLOR_RGB2BGR);
        t.last_ocr = s.frame;
        s.busy.store(true, std::memory_order_release);  // before the job is visible: the worker clears it
        {
          std::lock_guard<std::mutex> lk(s.m);
          s.job.id = t.id;
          s.job.crop = std::move(crop);
          s.job.frame = s.frame;
          s.has_job = true;
        }
        s.cond.notify_one();
      }
    }
  }

  // ---- report a status for every detection (nothing is removed) -----------------------------------
  status.assign(dets.size(), SignStatus::NotSign);
  for (size_t i = 0; i < dets.size(); ++i) {
    if (det_track[i] < 0) continue;
    const Verdict v = s.tracks[static_cast<size_t>(det_track[i])].v;
    status[i] = v == Verdict::Stop ? SignStatus::Stop : v == Verdict::Other ? SignStatus::Decoy : SignStatus::Pending;
  }

  // ---- expire stale tracks ------------------------------------------------------------------------
  s.tracks.erase(std::remove_if(s.tracks.begin(), s.tracks.end(),
                                [&](const Impl::Track& t) { return s.frame - t.last_seen > s.cfg.track_ttl; }),
                 s.tracks.end());
}

}  // namespace vision_cpp
