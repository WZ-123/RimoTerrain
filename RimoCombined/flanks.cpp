// Accumulate roughness along downhill paths. Mean-free in both directions, not
// a hydrology solver.
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>
extern "C" void align(int n, const float *field, const float *gx,
                      const float *gy, float *result, int length) {
  auto lookup = [=](const float *v, float x, float y) {
    x = std::clamp(x, 0.f, (float)n - 1.0005f);
    y = std::clamp(y, 0.f, (float)n - 1.0005f);
    int i = (int)x, j = (int)y;
    x -= i;
    y -= j;
    auto a = v + i + j * n;
    return (a[0] * (1.f - x) + a[1] * x) * (1.f - y) +
           (a[n] * (1.f - x) + a[n + 1] * x) * y;
  };
  auto run = [&](int begin, int end) {
    for (int j = begin; j < end; j++)
      for (int i = 0; i < n; i++) {
        int p = j * n + i;
        float v = field[p], weights = 1.f;
        for (float sign : {-1.f, 1.f}) {
          float x = i, y = j, u = gx[p], w = gy[p], weight = 1.f;
          for (int k = 1; k <= length; k++) {
            float l = sign / std::sqrt(.01f + u * u + w * w);
            x += u * l;
            y += w * l;
            float ux = lookup(gx, x, y), uy = lookup(gy, x, y);
            if (ux * u + uy * w < 0)
              break;
            u = .72f * u + .28f * ux;
            w = .72f * w + .28f * uy;
            weight = 1.f - float(k * k) / float((length + 1) * (length + 1));
            v += lookup(field, x, y) * weight;
            weights += weight;
          }
        }
        result[p] = v / weights;
      }
  };
  std::vector<std::thread> jobs;
  for (int i = 0; i < 5; i++)
    jobs.emplace_back(run, i * n / 5, (i + 1) * n / 5);
  for (auto &q : jobs)
    q.join();
}
