 uint tid=thread_position_in_threadgroup.x;
 uint warp=tid/32,lane=tid%32;
 uint row0=threadgroup_position_in_grid.x*4;
 threadgroup float partials[64];
 threadgroup float radii[4];
 float cached[16];
 float totals[4];
 for(uint j=0;j<4;++j)totals[j]=0.f;
 for(uint j=0;j<4;++j){
  uint row=row0+j;
  for(uint k=0;k<4;++k){
   uint d=tid*4+k;
   float x=(row<ROWS)?values[row*2048+d]:0.f;
   cached[j*4+k]=x;
   float square=x*x;
   totals[j]=square+totals[j];
  }
 }
 for(uint j=0;j<4;++j){
  totals[j]=simd_sum(totals[j]);
  if(lane==0)partials[warp*4+j]=totals[j];
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint j=0;j<4;++j){
  float v=(tid<16)?partials[tid*4+j]:0.f;
  float total=simd_sum(v);
  if(tid==0){
   float mean=total*0.00048828125f;
   float den=mean+1e-6f;
   float rad=metal::precise::rsqrt(den);
   radii[j]=rad;
   if(row0+j<ROWS){denominator[row0+j]=den;radius[row0+j]=rad;}
  }
 }
 // All first-phase shared reads and radius writes precede score consumption.
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint j=0;j<4;++j)totals[j]=0.f;
 for(uint j=0;j<4;++j){
  for(uint k=0;k<4;++k){
   uint d=tid*4+k;
   float normalized=cached[j*4+k]*radii[j];
   float term=normalized*q[d];
   totals[j]=term+totals[j];
  }
 }
 for(uint j=0;j<4;++j){
  totals[j]=simd_sum(totals[j]);
  if(lane==0)partials[warp*4+j]=totals[j];
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint j=0;j<4;++j){
  float v=(tid<16)?partials[tid*4+j]:0.f;
  float total=simd_sum(v);
  if(tid==0&&row0+j<ROWS)scores[row0+j]=total;
 }
