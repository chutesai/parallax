// Isolated dispatch of MLX 0.32.2's existing precompiled affine NN NAX kernel.
// No custom matrix arithmetic, global decode, packed transpose, or CPU fallback.
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <mlx/array.h>
#include <mlx/primitives.h>
#include <mlx/backend/metal/device.h>
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace nb = nanobind;
namespace mx = mlx::core;

namespace {
std::string metallib_path() {
  Dl_info image{};
  if (!dladdr(reinterpret_cast<const void*>(&metallib_path), &image) || !image.dli_fname)
    throw std::runtime_error("DirectNN cannot locate its installed module");
  auto path = std::filesystem::path(image.dli_fname).parent_path() / "mlx.metallib";
  if (std::filesystem::is_symlink(path) || !std::filesystem::is_regular_file(path))
    throw std::runtime_error("DirectNN installed mlx.metallib is missing or unsafe");
  return path.string();
}

class DirectNN final : public mx::Primitive {
 public:
  explicit DirectNN(mx::Stream stream) : Primitive(stream) {}
  const char* name() const override { return "SparknetDirectNNNAX"; }
  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("DirectNN requires an M5-class Metal device");
  }
  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    const auto& x=inputs[0]; const auto& w=inputs[1];
    const auto& scales=inputs[2]; const auto& biases=inputs[3];
    for (const auto& a:inputs) {
      if (!a.flags().row_contiguous)
        throw std::invalid_argument("DirectNN requires evaluated row-contiguous inputs");
    }
    auto& out=outputs[0];
    int E=x.shape(0), M=x.shape(1), K=x.shape(2), N=w.shape(2)*16;
    // Installed metallib ships NN BM64 only. Its load_safe/store_safe masks
    // also handle M<32 (subgroups beyond M issue no global reads/writes).
    int bm=64;
    auto& device=mx::metal::device(stream().device);
    // Missing NAX precompiled entry is an explicit failure, never a fallback.
    std::string name="affine_qmm_n_nax_bfloat16_t_gs_64_b_2_bm"+
      std::to_string(bm)+"_bn64_bk64_wm2_wn2_batch_"+(E>1?"1":"0");
    auto* lib=device.get_library("sparknet_existing_mlx0322", metallib_path());
    auto* kernel=device.get_kernel(name,lib);
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto& enc=mx::metal::get_command_encoder(stream());
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(w,0); enc.set_input_array(scales,1);
    enc.set_input_array(biases,2); enc.set_input_array(x,3);
    enc.set_output_array(out,4);
    enc.set_bytes(K,5); enc.set_bytes(N,6); enc.set_bytes(M,7);
    if(E>1) {
      int nd=1;
      enc.set_bytes(nd,8); enc.set_vector_bytes(x.shape(),9);
      enc.set_vector_bytes(x.strides(),10); enc.set_bytes(nd,11);
      enc.set_vector_bytes(w.shape(),12); enc.set_vector_bytes(w.strides(),13);
      enc.set_vector_bytes(scales.strides(),14); enc.set_vector_bytes(biases.strides(),15);
    }
    enc.dispatch_threadgroups(MTL::Size(N/64,(M+bm-1)/bm,E),MTL::Size(32,2,2));
  }
};

mx::array direct_nn(const mx::array& x,const mx::array& w,
                    const mx::array& scales,const mx::array& biases,
                    const mx::Stream& stream) {
  if(stream.device.type!=mx::Device::gpu)
    throw std::invalid_argument("DirectNN stream must be GPU");
  if(x.ndim()!=3 || w.ndim()!=3 || scales.ndim()!=3 || biases.ndim()!=3)
    throw std::invalid_argument("DirectNN expects rank-three [E,M,K] operands");
  if(x.dtype()!=mx::bfloat16 || w.dtype()!=mx::uint32 ||
     scales.dtype()!=mx::bfloat16 || biases.dtype()!=mx::bfloat16)
    throw std::invalid_argument("DirectNN requires BF16 x/scales/biases and uint32 words");
  int E=x.shape(0),M=x.shape(1),K=x.shape(2),N=w.shape(2)*16;
  if(E<=0 || M<=0 || K<=0 || N<=0 || K%64 || N%64 ||
     w.shape(0)!=E || w.shape(1)!=K ||
     scales.shape()!=mx::Shape{E,K,N/64} || biases.shape()!=scales.shape())
    throw std::invalid_argument("DirectNN shape mismatch or K/N not divisible by64");
  return mx::array({E,M,N},mx::bfloat16,std::make_shared<DirectNN>(stream),
                   {x,w,scales,biases});
}
}

NB_MODULE(_nax_direct_nn,m) {
  m.def("metallib_path", &metallib_path);
  m.def("apply",&direct_nn,nb::arg("x"),nb::arg("words"),nb::arg("scales"),
        nb::arg("biases"),nb::arg("stream"));
  m.attr("recipe")="MLX0.32.2 affine2bit group64 NN NAX BF16/F32/BF16";
}
