// Descending flood. Close a summit at the highest connection to taller terrain
// or the edge. Eight neighbours. An edge connection counts as an escape, giving
// a lower bound on prominence.
#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>
extern "C" void peaks(int n, const float *z, float *out) {
  const int count = n * n;
  std::vector<int> order(count), parent(count + 1, -1);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [=](int a, int b) {
    return z[a] > z[b] || (z[a] == z[b] && a < b);
  });
  auto root = [&](int p) {
    while (p != parent[p]) {
      parent[p] = parent[parent[p]];
      p = parent[p];
    }
    return p;
  };
  parent[count] = count;
  for (auto p : order) {
    const int i = p % n, j = p / n;
    bool edge = !i || !j || i == n - 1 || j == n - 1;
    int a = parent[p] = edge ? count : p;
    for (int y = std::max(0, j - 1); y <= std::min(n - 1, j + 1); y++)
      for (int x = std::max(0, i - 1); x <= std::min(n - 1, i + 1); x++) {
        int q = x + y * n;
        if (parent[q] < 0)
          continue;
        int b = root(q);
        if (a == b)
          continue;
        if (b == count || (a != count && z[a] < z[b]))
          std::swap(a, b);
        parent[b] = a;
        out[b] = z[b] - z[p];
      }
  }
}
