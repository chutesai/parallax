// Private prevalidated-index binding to the installed MLX NN NAX gather kernel.
// No arithmetic source, bank gather, decode, transpose, host index read or sync.
#include <nanobind/nanobind.h>
#include <mlx/array.h>
#include <mlx/primitives.h>
#include <mlx/backend/metal/device.h>
#include <numeric>
#include <stdexcept>
#include <string>
#include "source.h"
namespace nb=nanobind;namespace mx=mlx::core;
namespace {
class IndexedNN final:public mx::Primitive{
 public:explicit IndexedNN(mx::Stream s):Primitive(s){}
 const char* name()const override{return "SparknetIndexedNNNAX";}
 void eval_cpu(const std::vector<mx::array>&,std::vector<mx::array>&)override{throw std::runtime_error("IndexedNN is GPU-only");}
 void eval_gpu(const std::vector<mx::array>& in,std::vector<mx::array>& out)override{
  for(int i:{0,1,4,5})if(!in[i].flags().row_contiguous)throw std::invalid_argument("Row-contiguous words/x/index vectors required");
  for(int i:{2,3})if(in[i].strides()[2]!=1||in[i].strides()[1]!=size_t(in[i].shape(2))||in[i].strides()[0]<0)throw std::invalid_argument("Scale/bias matrix rows must be contiguous; nonnegative batch stride may be zero");
  const auto& x=in[0];const auto& w=in[1];const auto& scales=in[2];const auto& biases=in[3];
  const auto& rhs=in[4];const auto& lhs=in[5];const auto& reduced=in[6];const auto& adapter_b=in[7];const auto& m=in[8];auto& y=out[0];
  int E=x.shape(0),M=x.shape(1),K=x.shape(2),N=w.shape(2)*16,nd=1,R=reduced.shape(2);
  auto& dev=mx::metal::device(stream().device);
  mx::CompileOptions options; options.math_mode=mx::MathMode::Safe;
  auto* lib=dev.get_library(std::string("sparknet_indexed_nn_join_")+shader_hash,options,[]{return std::string(shader_source);});
  auto* kernel=dev.get_kernel("sparknet_indexed_nn_join",lib);
  y.set_data(mx::allocator::malloc(y.nbytes()));auto& enc=mx::metal::get_command_encoder(stream());enc.set_compute_pipeline_state(kernel);
  enc.set_input_array(w,0);enc.set_input_array(scales,1);enc.set_input_array(biases,2);enc.set_input_array(x,3);
  enc.set_input_array(lhs,4);enc.set_input_array(rhs,5);enc.set_output_array(y,6);
  enc.set_bytes(K,7);enc.set_bytes(N,8);enc.set_bytes(M,9);
  enc.set_bytes(nd,10);enc.set_vector_bytes(x.shape(),11);enc.set_vector_bytes(x.strides(),12);
  enc.set_bytes(nd,13);enc.set_vector_bytes(w.shape(),14);enc.set_vector_bytes(w.strides(),15);
  enc.set_vector_bytes(scales.strides(),16);enc.set_vector_bytes(biases.strides(),17);
  enc.set_bytes(nd,18);enc.set_vector_bytes(rhs.shape(),19);
  enc.set_vector_bytes(lhs.strides(),20);enc.set_vector_bytes(rhs.strides(),21);
  enc.set_input_array(reduced,22);enc.set_input_array(adapter_b,23);enc.set_input_array(m,24);enc.set_bytes(R,25);
  enc.dispatch_threadgroups(MTL::Size(N/64,(M+63)/64,E),MTL::Size(32,2,2));
 }
};
mx::array apply(const mx::array& x,const mx::array& w,const mx::array& scales,const mx::array& biases,const mx::array& rhs,const mx::array& reduced,const mx::array& adapter_b,const mx::array& m,const mx::Stream& s){
 if(s.device.type!=mx::Device::gpu)throw std::invalid_argument("GPU stream required");
 if(x.ndim()!=3||w.ndim()!=3||scales.ndim()!=3||biases.ndim()!=3||rhs.ndim()!=1)throw std::invalid_argument("Rank3 operands, rank1 IDs required");
 if(x.dtype()!=mx::bfloat16||w.dtype()!=mx::uint32||scales.dtype()!=mx::bfloat16||biases.dtype()!=mx::bfloat16||(rhs.dtype()!=mx::uint32&&rhs.dtype()!=mx::int32))throw std::invalid_argument("BF16 inputs/scales/bias, uint32 words, int32/uint32 prevalidated IDs required");
 int E=x.shape(0),M=x.shape(1),K=x.shape(2),N=w.shape(2)*16;
 if(E<1||E>32||M<64||M>4096||w.shape(0)<=0||w.shape(1)!=K||rhs.shape(0)!=E||!(K%64==0&&N%64==0)||scales.shape()!=mx::Shape{w.shape(0),K,N/64}||biases.shape()!=scales.shape())throw std::invalid_argument("Only E1..32, M64..4096, actual2048/2304, positive full-bank layout admitted");
 int R=reduced.shape(2);
 if(reduced.dtype()!=mx::bfloat16||adapter_b.dtype()!=mx::bfloat16||m.dtype()!=mx::bfloat16||R<16||R>256||R%16||reduced.shape()!=mx::Shape{E,M,R}||adapter_b.shape()!=mx::Shape{E,N,R}||m.shape()!=mx::Shape{E,M,N}||!reduced.flags().row_contiguous||!adapter_b.flags().row_contiguous||!m.flags().row_contiguous)throw std::invalid_argument("Invalid contiguous LoRA/m operands");
 // Trusted private caller supplies validated CPU Plan IDs in [0,w.shape(0)).
 // Do not inspect a GPU array on host; invalid values violate this private API.
 // Identity lhs is CPU-known and tiny; its constructor copies E integers.
 std::vector<uint32_t> ids(E);std::iota(ids.begin(),ids.end(),0);
 mx::array lhs(ids.begin(),{E},mx::uint32);
 return mx::array({E,M,N},mx::bfloat16,std::make_shared<IndexedNN>(s),{x,w,scales,biases,rhs,lhs,reduced,adapter_b,m});
}
}
NB_MODULE(_nax_indexed_nn_join,m){m.def("apply",&apply,nb::arg("x"),nb::arg("full_words"),nb::arg("full_scales"),nb::arg("full_biases"),nb::arg("rhs_ids"),nb::arg("reduced"),nb::arg("adapter_b"),nb::arg("m"),nb::arg("stream"));m.attr("recipe")="Precompiled MLX affine gather NN NAX BM64/BK64/BN64 BF16; private prevalidated IDs";}
