// Anisotropic short ridges. A larger buttress orients the next smaller set of
// ribs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>
using namespace std;
static float rand1(uint32_t &u) {
  u ^= u << 13;
  u ^= u >> 17;
  u ^= u << 5;
  return u * 2.3283064e-10f;
}
struct Kernel {
  float x, y, kx, ky, phase;
};
extern "C" void ribs(int n, float *dx, float *dy, float *out, float scale,
                     int seed, float turn) {
  int s = int(ceil(n / scale)) + 6;
  vector<Kernel> grid(s * s);
  for (int j = 0; j < s; j++)
    for (int i = 0; i < s; i++) {
      uint32_t st =
          83492791u * (j + 81) + 120130889u * (i + 5001) + seed * 174439u;
      rand1(st);
      rand1(st);
      float x = i - 3 + .9f * rand1(st), y = j - 3 + .9f * rand1(st);
      int id =
          clamp(int(x * scale), 0, n - 1) + n * clamp(int(y * scale), 0, n - 1);
      float a = atan2f(dy[id], dx[id]) + turn * (rand1(st) - .5f);
      float k = 6.2831853f * (.68f + .63f * rand1(st));
      grid[j * s + i] = {x, y, -k * sinf(a), k * cosf(a),
                         6.2831853f * rand1(st)};
    }
  vector<thread> jobs;
  for (int p = 0; p < 5; p++)
    jobs.emplace_back([&, p] {
      for (int j = n * p / 5; j < n * (p + 1) / 5; j++)
        for (int i = 0; i < n; i++) {
          float x = i / scale, y = j / scale;
          int xi = int(x) + 3, yj = int(y) + 3;
          float a = 0, r = 0;
          for (int v = yj - 2; v <= yj + 2; v++)
            for (int u = xi - 2; u <= xi + 2; u++) {
              auto &b = grid[u + v * s];
              float du = x - b.x, dv = y - b.y;
              float dist = du * du + dv * dv;
              if (dist >= 3.70f)
                continue;
              float w = 1.f - dist / 3.70f;
              w *= w;
              w *= w;
              w *= w;
              float ph = du * b.kx + dv * b.ky + b.phase;
              a += w * cosf(ph);
              r += w * w;
            }
          out[i + j * n] = a / sqrtf(r + .025f);
        }
    });
  for (auto &tr : jobs)
    tr.join();
}
