#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <shared_mutex>
#include "engine.hpp"
namespace py = pybind11;
typedef py::array_t<float, py::array::c_style | py::array::forcecast> F;
typedef py::array_t<int64_t, py::array::c_style | py::array::forcecast> I;

struct Core {                       // many searches at once, or one change at a time
  sw::Index ix; mutable std::shared_mutex mu;
  Core() {}
  void train(F x, F basis, int links, int bits) { py::gil_scoped_release r; std::unique_lock<std::shared_mutex> g(mu); ix.train(x.data(), x.shape(0), int(x.shape(1)), links, int(basis.shape(0)), bits, basis.data()); }
  I add(F x, int threads) { I ids(x.shape(0)); auto* o = ids.mutable_data(); { py::gil_scoped_release r; std::unique_lock<std::shared_mutex> g(mu); ix.add(x.data(), uint32_t(x.shape(0)), threads, 2, o); } return ids; }
  py::tuple search(F q, int k, float slack, py::object filter, int threads, bool exact) const {
    py::ssize_t n = q.shape(0); I ids({n, py::ssize_t(k)}); F ds({n, py::ssize_t(k)}); py::array_t<uint8_t, py::array::c_style | py::array::forcecast> f; const uint8_t* allow = nullptr;
    if (!filter.is_none()) { f = filter.cast<decltype(f)>(); allow = f.data(); }
    auto* a = ids.mutable_data(); auto* b = ds.mutable_data(); { py::gil_scoped_release r; std::shared_lock<std::shared_mutex> g(mu);
      if (allow && f.size() != (py::ssize_t(ix.n) + 7) / 8) throw std::invalid_argument("the filter must have one entry per slot, see len() and slots");
      if (!ix.live) { std::fill(a, a + n * k, -1); std::fill(b, b + n * k, INFINITY); } else ix.search(q.data(), int(n), k, slack, a, b, threads, 3, allow, exact ? 2 : 1); }
    return py::make_tuple(ids, ds); }
  int remove(I ids) { std::unique_lock<std::shared_mutex> g(mu); int c = 0; for (py::ssize_t i = 0; i < ids.size(); i++) { int64_t u = ids.data()[i]; c += u >= 0 && u < int64_t(ix.n) && ix.remove(uint32_t(u)); } return c; }
  size_t compact(int threads) { py::gil_scoped_release r; std::unique_lock<std::shared_mutex> g(mu); return ix.compact(threads); }
  size_t repair() { py::gil_scoped_release r; std::unique_lock<std::shared_mutex> g(mu); return ix.adopt(); }   // how many vectors no search could reach, now linked in
  void save(const std::string& p) { py::gil_scoped_release r; std::unique_lock<std::shared_mutex> g(mu); ix.save(p); }
  void load(const std::string& p) { py::gil_scoped_release r; std::unique_lock<std::shared_mutex> g(mu); ix.load(p); }
};
PYBIND11_MODULE(_core, m) {
  m.attr("kernel") =
#if SW_AVX512
    "avx512";
#elif SW_AVX2
    "avx2";
#elif defined(__ARM_NEON)
    "neon";
#else
    "portable";
#endif
  py::class_<Core>(m, "Core", py::module_local()).def(py::init<>()).def("train", &Core::train).def("add", &Core::add).def("search", &Core::search).def("remove", &Core::remove).def("compact", &Core::compact).def("repair", &Core::repair).def("save", &Core::save).def("load", &Core::load)
    .def_property_readonly("live", [](const Core& c) { return c.ix.live; }).def_property_readonly("slots", [](const Core& c) { return c.ix.n; }).def_property_readonly("dim", [](const Core& c) { return c.ix.d; })
    .def_property_readonly("sketch", [](const Core& c) { return py::make_tuple(c.ix.H, c.ix.bits); }).def_property_readonly("bytes_per_vector", [](const Core& c) { return c.ix.B + c.ix.H + (c.ix.lossless ? 0 : c.ix.dp) + c.ix.R * 4 + 9; });
}
