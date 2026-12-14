// Along-slope transport of multiscale features. Distances and directions are
// continuous, never snapped to D8.
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>
using namespace std;
template <class Function> void parallel_rows(int n, Function fn) {
  vector<thread> threads;
  for (int i = 0; i < 5; i++)
    threads.emplace_back([&, i]() { fn(n * i / 5, n * (i + 1) / 5); });
  for (auto &thread : threads)
    thread.join();
}
inline float interp(int n, const float *f, float x, float y) {
  int i = (int)x, j = (int)y;
  const float *p = f + n * j + i;
  x -= i;
  y -= j;
  return ((p[1] - p[0]) * x + p[0]) * (1 - y) +
         ((p[1 + n] - p[n]) * x + p[n]) * y;
}
extern "C" void transport(int n, const float *band, const float *gx,
                          const float *gy, float *out, int length, float up,
                          float step) {
  auto sweep = [&](int lo, int hi) {
    for (int j = lo; j < hi; j++)
      for (int i = 0; i < n; i++) {
        int k = n * j + i;
        float sx = gx[k], sy = gy[k], w = 1.f, v = band[k];
        if (sx * sx + sy * sy < .025f) {
          out[k] = v;
          continue;
        }
        for (float sign : {1.f, -1.f}) {
          float x = i, y = j, dx = sx, dy = sy;
          for (int a = 1; a <= length; a++) {
            float s = sign * step / sqrt(.006f + dx * dx + dy * dy);
            x += dx * s;
            y += dy * s;
            if (x < 1 || y < 1 || x > n - 2 || y > n - 2)
              break;
            float u = interp(n, gx, x, y), r = interp(n, gy, x, y);
            if (u * sx + r * sy < .025f || u * dx + r * dy < .025f)
              break;
            float t = a / (length + 1.f),
                  weight = (1 - t * t) * (sign > 0.f ? up : 1.f);
            v += weight * interp(n, band, x, y);
            w += weight;
            dx = .72f * dx + .28f * u;
            dy = .72f * dy + .28f * r;
          }
        }
        out[k] = v / w;
      }
  };
  parallel_rows(n, sweep);
}
