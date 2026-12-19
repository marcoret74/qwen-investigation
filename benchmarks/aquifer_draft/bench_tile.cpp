#include <chrono>
#include <cstdio>
#include <vector>
#include <algorithm>
#include "caudal/gemv_int4.hpp"
int main(){
  const std::size_t N=8192,K=3584,G=K/32; const unsigned M=8;
  std::vector<std::uint8_t> pk(N*(K/2), 0x5A);
  std::vector<_Float16> sc(N*G, _Float16(0.01f)), mn(N*G, _Float16(-0.05f));
  std::vector<float> xs(2*M*G,0.01f), xms(2*M*G,0.1f);
  std::vector<std::int8_t> xp(2*M*K,3);
  std::vector<float> y(2*M*N,0.0f);
  caudal::Shape s; s.N=N; s.K=K; s.group=32; s.stride=0;
  auto run_notile=[&](){
    caudal::gemv_int4_affine_M<M>(s,pk.data(),sc.data(),mn.data(),xms.data(),xp.data(),xs.data(),y.data(),N);
    caudal::gemv_int4_affine_M<M>(s,pk.data(),sc.data(),mn.data(),xms.data()+M*G,xp.data()+M*K,xs.data()+M*G,y.data()+M*N,N);
  };
  auto run_tile=[&](std::size_t T){
    for(std::size_t n0=0;n0<N;n0+=T){
      std::size_t tn=std::min(T,N-n0);
      caudal::Shape st; st.N=tn; st.K=K; st.group=32; st.stride=0;
      const std::uint8_t* wpk=pk.data()+n0*(K/2);
      const _Float16* wsc=sc.data()+n0*G; const _Float16* wmn=mn.data()+n0*G;
      caudal::gemv_int4_affine_M<M>(st,wpk,wsc,wmn,xms.data(),xp.data(),xs.data(),y.data()+n0,N);
      caudal::gemv_int4_affine_M<M>(st,wpk,wsc,wmn,xms.data()+M*G,xp.data()+M*K,xs.data()+M*G,y.data()+M*N+n0,N);
    }
  };
  auto bench=[&](const char* name, auto fn){
    for(int r=0;r<2;r++) fn();
    std::vector<double> ts;
    for(int r=0;r<5;r++){auto t0=std::chrono::steady_clock::now(); fn(); ts.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count());}
    std::sort(ts.begin(),ts.end()); double ms=ts[2];
    double bytes=2.0*(N*(K/2)+N*G*4);
    printf("%-12s %6.2f ms  %5.2f GB/s\n",name,ms,bytes/1e6/ms);
  };
  bench("notile",run_notile);
  bench("tile64",[&]{run_tile(64);});
  bench("tile128",[&]{run_tile(128);});
  bench("tile256",[&]{run_tile(256);});
  bench("tile512",[&]{run_tile(512);});
  bench("tile1024",[&]{run_tile(1024);});
  printf("y0=%.4f y1=%.4f\n",y[0],y[M*N]);
}
