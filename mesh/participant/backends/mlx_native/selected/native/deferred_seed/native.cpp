// An explicitly one-use, late-bound VJP seed. Bind adds the real cotangent as
// an ordinary graph input before any gradient evaluation. MLX schedules its
// producer/dependencies normally; no host readback or synchronization needed.
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <mlx/array.h>
#include <mlx/primitives.h>
#include <stdexcept>
namespace nb=nanobind;namespace mx=mlx::core;
struct Slot { bool bound=false; bool consumed=false; };
class DeferredSeed final:public mx::Primitive {
 std::shared_ptr<Slot> slot;
 public:DeferredSeed(mx::Stream s,std::shared_ptr<Slot> p):Primitive(s),slot(p){}
 const char* name()const override{return "StructuralDeferredCotangent";}
 void eval_cpu(const std::vector<mx::array>& in,std::vector<mx::array>& out)override{deliver(in,out);}
 void eval_gpu(const std::vector<mx::array>& in,std::vector<mx::array>& out)override{deliver(in,out);}
 void deliver(const std::vector<mx::array>& in,std::vector<mx::array>& out){
  if(!slot->bound||slot->consumed||in.size()!=1)throw std::runtime_error("Unbound/already consumed cotangent");
  out[0].copy_shared_buffer(in[0]);slot->consumed=true;
 }
};
class Seed {
 std::shared_ptr<Slot> slot;
 mx::array value;
 public:Seed(const mx::array& shape_like,const mx::Stream& stream):slot(std::make_shared<Slot>()),value(shape_like.shape(),shape_like.dtype(),std::make_shared<DeferredSeed>(stream,slot),{}){}
 mx::array array()const{return value;}
 void bind(const mx::array& a){
  if(slot->bound||slot->consumed)throw std::runtime_error("Cotangent bound more than once");
  if(a.shape()!=value.shape()||a.dtype()!=value.dtype())throw std::invalid_argument("Seed shape/dtype mismatch");
  if(value.status()!=mx::array::Status::unscheduled)throw std::invalid_argument("Seed already scheduled");
  value.inputs().push_back(a);
  slot->bound=true;
 }
};
NB_MODULE(_deferred_seed,m){nb::class_<Seed>(m,"Seed").def(nb::init<const mx::array&,const mx::Stream&>()).def("array",&Seed::array).def("bind",&Seed::bind);}
