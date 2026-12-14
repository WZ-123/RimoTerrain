// Continuous traces on a smoothed surface. Deposit path length, weighted by
// each path's remaining travel. Designed to sculpture minor ribs, not a
// water-system bake.
#include <algorithm>
#include <cmath>
#include <stdint.h>
#include <thread>
#include <vector>
using namespace std;
static float sample(int n, const float *h, int p, float x, float y) {
  return (h[p] + x * (h[p + 1] - h[p])) * (1 - y) +
         (h[p + n] + x * (h[p + n + 1] - h[p + n])) * y;
}
static float nextf(uint32_t &u) {
  u ^= u << 13;
  u ^= u >> 17;
  u ^= u << 5;
  return u * 2.3283064e-10f;
}
extern "C" void runoff(int n, const float *gx, const float *gy, float *out,
                       int hops, float inertia, int seed) {
  int channels = 4;
  vector<vector<float>> layers(channels, vector<float>(n * n));
  auto task = [&](int who) {
    uint32_t state = 754013u + 7127u * who + seed * 901u;
    auto &img = layers[who];
    for (int j = who; j < n; j += channels)
      for (int i = 0; i < n; i++) {
        float x = i + nextf(state) - .5f, y = j + nextf(state) - .5f, dx = 0,
              dy = 0;
        float factor = .8f + .4f * nextf(state);
        int size = int(hops * (.7f + .6f * nextf(state)));
        for (int m = 0; m < size; m++) {
          if (x < 1 || y < 1 || x > n - 2 || y > n - 2)
            break;
          int r = (int)y, c = (int)x, p = r * n + c;
          float u = x - c, v = y - r;
          float a = -sample(n, gx, p, u, v), b = -sample(n, gy, p, u, v);
          float length = sqrtf(a * a + b * b);
          if (length < .078f || (a * dx + b * dy) < -.03f)
            break;
          float t = (1 - inertia) / length;
          dx = dx * inertia + a * t;
          dy = dy * inertia + b * t;
          float step = 1.24f / sqrtf(.00001f + dx * dx + dy * dy);
          float w = factor * (1.f - float(m) / size);
          img[p] += (1 - u) * (1 - v) * w;
          img[p + 1] += u * (1 - v) * w;
          img[p + n] += (1 - u) * v * w;
          img[p + n + 1] += u * v * w;
          x += step * dx;
          y += step * dy;
        }
      }
  };
  vector<thread> threads;
  for (int i = 0; i < channels; i++)
    threads.emplace_back(task, i);
  for (auto &thread : threads)
    thread.join();
  for (int i = 0; i < n * n; i++)
    out[i] = layers[0][i] + layers[1][i] + layers[2][i] + layers[3][i];
}
