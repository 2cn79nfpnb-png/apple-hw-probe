#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec + t.tv_nsec/1e9; }
int main(void){
  uint64_t x1=0,x2=0,x3=0,x4=0,n,d1=0; double a,b;
  n=200000000ULL; a=now();
  for(uint64_t i=0;i<n;i++){ x1+=1; x2+=3; x3^=x1; x4+=x2; x1+=x3>>1; }
  b=now(); d1=x1^x2^x3^x4; printf("native alu_chain %.3f s\n", b-a);
  n=200000000ULL; a=now();
  for(uint64_t i=0;i<n;i++){ x1+=1; x2+=3; x3+=5; x4+=7; }
  b=now(); d1^=x1^x2^x3^x4; printf("native alu_ilp %.3f s\n", b-a);
  n=100000000ULL; uint64_t r=0x123456789abcdefULL; a=now();
  for(uint64_t i=0;i<n;i++){ r^=r<<13; r^=r>>7; r^=r<<17; if(r&1) x1+=r; else x2^=r; }
  b=now(); d1^=r^x1^x2; printf("native branch %.3f s\n", b-a);
#if defined(__aarch64__)
  n=100000000ULL; uint32x4_t va=vdupq_n_u32(1), vb=vdupq_n_u32(3), vc=vdupq_n_u32(5), vd=vdupq_n_u32(7);
  a=now();
  for(uint64_t i=0;i<n;i++){ va=vmlaq_u32(va,vb,vc); vb=vaddq_u32(vb,vd); }
  b=now(); uint32_t tmp[4]; vst1q_u32(tmp, va); printf("native neon %.3f s sink=%u\n", b-a, tmp[0]);
#endif
  n=5000000ULL; double f1=1.0,f2=2.0,f3=3.0,f4=4.0,f5=5.0,f6=6.0,f7=7.0,f8=8.0; a=now();
  for(uint64_t i=0;i<n;i++){ f1+=f5; f2+=f6; f3+=f7; f4+=f8; f5+=0.5; }
  b=now(); printf("native fp %.3f s sink=%f\n", b-a, f1+f2+f3+f4+f5+f6+f7+f8);
  static uint64_t A[4096], B[4096]; memset(A,1,sizeof A); a=now();
  for(int i=0;i<16384;i++){ memcpy(B,A,32768); __asm__ volatile("" ::: "memory"); B[0]++; }
  b=now(); printf("native memcpy %.3f s\n", b-a);
  return (int)(d1&1);
}
