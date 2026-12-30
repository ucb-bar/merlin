#include <queue>
#include <stdexcept>
namespace hls {
template <class T> class stream {
  std::queue<T> q;

public:
  void write(T x) { q.push(x); }
  bool empty() const { return q.empty(); }
  T read() {
    if (q.empty())
      throw std::runtime_error("empty stream");
    T x = q.front();
    q.pop();
    return x;
  }
  void read(T &x) { x = read(); }
  bool read_nb(T &x) {
    if (q.empty())
      return false;
    x = read();
    return true;
  }
};
} // namespace hls
