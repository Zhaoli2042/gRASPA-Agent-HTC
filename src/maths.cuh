#include <iostream>
#include <cstdlib>
#include <random>

#include "cuda_fp16.h"
/*
double Get_Uniform_Random()
{
  //return (double) (rand()/RAND_MAX);
  //std::srand(3.0);
  return static_cast<double>(std::rand()) / RAND_MAX;
}
*/

// Function to generate 'n' evenly spaced numbers between 'start' and 'end'
std::vector<double> linspace(double start, double end, unsigned int n)
{
  std::vector<double> result;
  double step = 0.0;
  if(n > 1) step = (end - start) / (n - 1);

    for(int i = 0; i < n; i++) {
        result.push_back(start + i * step);
    }

    // Ensure the last element is exactly 'end'
    // This is important to avoid floating-point arithmetic issues.
    
    if(n > 1) 
    {
      result.back() = end;
    }
    
    return result;
}

void Setup_threadblock(unsigned int arraysize, unsigned int *Nblock, unsigned int *Nthread)
{
  if(arraysize == 0)  return;
  unsigned int value = arraysize;
  if(value >= 128) value = 128;
  double ratio = (double)arraysize/value;
  unsigned int blockValue = ceil(ratio);
  if(blockValue == 0) blockValue++;
  //Zhao's note: Default thread should always be 64, 128, 256, 512, ...
  // This is because we are using partial sums, if arraysize is smaller than defaultthread, we need to make sure that
  //while Nthread is dividing by 2, it does not generate ODD NUMBER (for example, 5/2 = 2, then element 5 will be ignored)//
  *Nthread = 128;
  *Nblock = blockValue;
}


__host__ __device__ void PI_RotateVectorAboutX(double3& vec, double angle)
{
  double y=vec.y*cos(angle*M_PI)-vec.z*sin(angle*M_PI);
  double z=vec.z*cos(angle*M_PI)+vec.y*sin(angle*M_PI);
  vec.y = y; vec.z = z;
}

__host__ __device__ void PI_RotateVectorAboutY(double3& vec,double angle)
{
  double x=vec.x*cos(angle*M_PI)-vec.z*sin(angle*M_PI);
  double z=vec.z*cos(angle*M_PI)+vec.x*sin(angle*M_PI);
  vec.x = x; vec.z = z;
}

__host__ __device__ void PI_RotateVectorAboutZ(double3& vec,double angle)
{
  double x=vec.x*cos(angle*M_PI)-vec.y*sin(angle*M_PI);
  double y=vec.y*cos(angle*M_PI)+vec.x*sin(angle*M_PI);
  vec.x = x; vec.y = y;
}

__host__ __device__ void WrapInBox(double3 posvec, double* Cell, double* InverseCell, bool Cubic)
{
  if(Cubic)//cubic/cuboid
  {
    posvec.x -= static_cast<int>(posvec.x * InverseCell[0*3+0] + ((posvec.x >= 0.0) ? 0.5 : -0.5)) * Cell[0*3+0]; if(posvec.x < 0.0) posvec.x += Cell[0*3+0];
    posvec.y -= static_cast<int>(posvec.y * InverseCell[1*3+1] + ((posvec.y >= 0.0) ? 0.5 : -0.5)) * Cell[1*3+1]; if(posvec.y < 0.0) posvec.y += Cell[1*3+1];
    posvec.z -= static_cast<int>(posvec.z * InverseCell[2*3+2] + ((posvec.z >= 0.0) ? 0.5 : -0.5)) * Cell[2*3+2]; if(posvec.z < 0.0) posvec.z += Cell[2*3+2];
  }
  else
  {
    double3 s = {0.0, 0.0, 0.0};
    s.x=InverseCell[0*3+0]*posvec.x + InverseCell[1*3+0]*posvec.y + InverseCell[2*3+0]*posvec.z;
    s.y=InverseCell[0*3+1]*posvec.x + InverseCell[1*3+1]*posvec.y + InverseCell[2*3+1]*posvec.z;
    s.z=InverseCell[0*3+2]*posvec.x + InverseCell[1*3+2]*posvec.y + InverseCell[2*3+2]*posvec.z;

    s.x -= static_cast<int>(s.x + ((s.x >= 0.0) ? 0.5 : -0.5)); if(s.x < 0.0) s.x += 1.0;
    s.y -= static_cast<int>(s.y + ((s.y >= 0.0) ? 0.5 : -0.5)); if(s.y < 0.0) s.y += 1.0;
    s.z -= static_cast<int>(s.z + ((s.z >= 0.0) ? 0.5 : -0.5)); if(s.z < 0.0) s.z += 1.0;
    // convert from abc to xyz
    posvec.x=Cell[0*3+0]*s.x+Cell[1*3+0]*s.y+Cell[2*3+0]*s.z;
    posvec.y=Cell[0*3+1]*s.x+Cell[1*3+1]*s.y+Cell[2*3+1]*s.z;
    posvec.z=Cell[0*3+2]*s.x+Cell[1*3+2]*s.y+Cell[2*3+2]*s.z;
  }
}

__host__ __device__ void Generate_RotMat_From_Quat_three(double3 RANDOM, double3& r0, double3& r1, double3& r2)
{
  const double u = RANDOM.x;
  const double v = RANDOM.y;
  const double w = RANDOM.z;
  //Sadly, no double4 type available//
  const double q0 = sqrt(1-u) * sin(2*3.14159265358979311599796346854*v);
  const double q1 = sqrt(1-u) * cos(2*3.14159265358979311599796346854*v);
  const double q2 = sqrt(u)   * sin(2*3.14159265358979311599796346854*w);
  const double q3 = sqrt(u)   * cos(2*3.14159265358979311599796346854*w);
  //Zhao's note: the following three lines costs 16 registers
  //const float q0*q1=q0*q1; const float q0*q2=q0*q2; const float q0*q3=q0*q3;
  //const float q1*q1=q1*q1; const float q1*q2=q1*q2; const float q1*q3=q1*q3;
  //const float q2*q2=q2*q2; const float q2*q3=q2*q3; const float q3*q3=q3*q3;

  r0.x=1.0-2.0*(q2*q2+q3*q3);
  r0.y=2.0*(q1*q2-q0*q3);
  r0.z=2.0*(q1*q3+q0*q2);

  r1.x=2.0*(q1*q2+q0*q3);
  r1.y=1.0-2.0*(q1*q1+q3*q3);
  r1.z=2.0*(q2*q3-q0*q1);

  r2.x=2.0*(q1*q3-q0*q2);
  r2.y=2.0*(q2*q3+q0*q1);
  r2.z=1.0-2.0*(q1*q1+q2*q2);
  //printf("offset: %zu, val: %.5f %.5f\n", offset, rot[0 + offset], rot[1 + offset]);
}


__host__ __device__ void Generate_RotMat_From_Quat(double3 RANDOM, double3* rot, unsigned int offset)
{
  const double u = RANDOM.x;
  const double v = RANDOM.y;
  const double w = RANDOM.z;
  //Sadly, no double4 type available//
  const double q0 = sqrt(1-u) * sin(2*3.14159265358979311599796346854*v);
  const double q1 = sqrt(1-u) * cos(2*3.14159265358979311599796346854*v);
  const double q2 = sqrt(u)   * sin(2*3.14159265358979311599796346854*w);
  const double q3 = sqrt(u)   * cos(2*3.14159265358979311599796346854*w);
  //Zhao's note: the following three lines costs 16 registers
  //const float q0*q1=q0*q1; const float q0*q2=q0*q2; const float q0*q3=q0*q3;
  //const float q1*q1=q1*q1; const float q1*q2=q1*q2; const float q1*q3=q1*q3;
  //const float q2*q2=q2*q2; const float q2*q3=q2*q3; const float q3*q3=q3*q3;

  rot[0 + offset].x=1.0-2.0*(q2*q2+q3*q3);
  rot[0 + offset].y=2.0*(q1*q2-q0*q3);
  rot[0 + offset].z=2.0*(q1*q3+q0*q2);
  rot[1 + offset].x=2.0*(q1*q2+q0*q3);
  rot[1 + offset].y=1.0-2.0*(q1*q1+q3*q3);
  rot[1 + offset].z=2.0*(q2*q3-q0*q1);
  rot[2 + offset].x=2.0*(q1*q3-q0*q2);
  rot[2 + offset].y=2.0*(q2*q3+q0*q1);
  rot[2 + offset].z=1.0-2.0*(q1*q1+q2*q2);
  //printf("offset: %zu, val: %.5f %.5f\n", offset, rot[0 + offset], rot[1 + offset]);
}

__host__ __device__ void Rotate_Quaternions(double3& Vec, double3 r0, double3 r1, double3 r2)
{
  //printf("r0: %.5f %.5f %.5f\n", r0.x, r0.y, r0.z);
  double r=Vec.x*r0.x + Vec.y*r0.y + Vec.z*r0.z;
  double s=Vec.x*r1.x + Vec.y*r1.y + Vec.z*r1.z;
  double c=Vec.x*r2.x + Vec.y*r2.y + Vec.z*r2.z;
  //const double s=VEC.x*rot[3 + Offset] + VEC.y*rot[4 + Offset] + VEC.z*rot[5 + Offset];
  //const double c=VEC.x*rot[6 + Offset] + VEC.y*rot[7 + Offset] + VEC.z*rot[8 + Offset];
  //printf("rsc: %.5f %.5f %.5f\n", r, s, c);
  Vec={r, s, c};
}

double matrix_determinant(double* x) //9*1 array
{
  double m11 = x[0*3+0]; double m21 = x[1*3+0]; double m31 = x[2*3+0];
  double m12 = x[0*3+1]; double m22 = x[1*3+1]; double m32 = x[2*3+1];
  double m13 = x[0*3+2]; double m23 = x[1*3+2]; double m33 = x[2*3+2];
  double determinant = +m11 * (m22 * m33 - m23 * m32) - m12 * (m21 * m33 - m23 * m31) + m13 * (m21 * m32 - m22 * m31);
  return determinant;
}

void inverse_matrix(std::vector<double>& x, std::vector<double>& inverse_x)
{
  double m11 = x[0*3+0]; double m21 = x[1*3+0]; double m31 = x[2*3+0];
  double m12 = x[0*3+1]; double m22 = x[1*3+1]; double m32 = x[2*3+1];
  double m13 = x[0*3+2]; double m23 = x[1*3+2]; double m33 = x[2*3+2];
  double determinant = +m11 * (m22 * m33 - m23 * m32) - m12 * (m21 * m33 - m23 * m31) + m13 * (m21 * m32 - m22 * m31);
  inverse_x[0] = +(m22 * m33 - m32 * m23) / determinant;
  inverse_x[3] = -(m21 * m33 - m31 * m23) / determinant;
  inverse_x[6] = +(m21 * m32 - m31 * m22) / determinant;
  inverse_x[1] = -(m12 * m33 - m32 * m13) / determinant;
  inverse_x[4] = +(m11 * m33 - m31 * m13) / determinant;
  inverse_x[7] = -(m11 * m32 - m31 * m12) / determinant;
  inverse_x[2] = +(m12 * m23 - m22 * m13) / determinant;
  inverse_x[5] = -(m11 * m23 - m21 * m13) / determinant;
  inverse_x[8] = +(m11 * m22 - m21 * m12) / determinant;
}


inline __host__ __device__ void matrix_multiply_by_vector(double* a, double3 b, double3 &c) //3x3(9*1) matrix (a) times 3x1(3*1) vector (b), a*b=c//
{
  c.x=a[0*3+0]*b.x + a[1*3+0]*b.y + a[2*3+0]*b.z;
  c.y=a[0*3+1]*b.x + a[1*3+1]*b.y + a[2*3+1]*b.z;
  c.z=a[0*3+2]*b.x + a[1*3+2]*b.y + a[2*3+2]*b.z;
}

__host__ __device__ void operator +=(double3 &a, double3 b)
{
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
}

__host__ __device__ void operator +=(double3 &a, double b)
{
  a.x += b;
  a.y += b;
  a.z += b;
}


__host__ __device__ void operator -=(double3 &a, double3 b)
{
  a.x -= b.x;
  a.y -= b.y;
  a.z -= b.z;
}

__host__ __device__ void operator -=(double3 &a, double b)
{
  a.x -= b;
  a.y -= b;
  a.z -= b;
}


__host__ __device__ void operator *=(double3 &a, double3 b)
{
  a.x *= b.x;
  a.y *= b.y;
  a.z *= b.z;
}

__host__ __device__ void operator *=(double3 &a, double b)
{
  a.x *= b;
  a.y *= b;
  a.z *= b;
}

__host__ __device__ double3 operator +(double3 a, double3 b)
{
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}

__host__ __device__ double3 operator +(double3 a, double b)
{
  return {a.x + b, a.y + b, a.z + b};
}

__host__ __device__ double3 operator -(double3 a, double3 b)
{
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}

__host__ __device__ double3 operator -(double3 a, double b)
{
  return {a.x - b, a.y - b, a.z - b};
}

__host__ __device__ double3 operator *(double3 a, double3 b)
{
    return {a.x * b.x, a.y * b.y, a.z * b.z};
}

__host__ __device__ double3 operator *(double3 a, double b)
{
    return {a.x * b, a.y * b, a.z * b};
}

__host__ __device__ double dot(double3 a, double3 b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

__host__ __device__ double3 cross(double3 a, double3 b)
{
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

__host__ __device__ void PBC(double3& posvec, const double* Cell, const double* InverseCell, const bool Cubic)
{
  if(Cubic)//cubic/cuboid
  {
    posvec.x -= static_cast<int>(posvec.x * InverseCell[0*3+0] + ((posvec.x >= 0.0) ? 0.5 : -0.5)) * Cell[0*3+0];
    posvec.y -= static_cast<int>(posvec.y * InverseCell[1*3+1] + ((posvec.y >= 0.0) ? 0.5 : -0.5)) * Cell[1*3+1];
    posvec.z -= static_cast<int>(posvec.z * InverseCell[2*3+2] + ((posvec.z >= 0.0) ? 0.5 : -0.5)) * Cell[2*3+2];
  }
  else
  {
    double3 s = {0.0, 0.0, 0.0};
    s.x=InverseCell[0*3+0]*posvec.x + InverseCell[1*3+0]*posvec.y + InverseCell[2*3+0]*posvec.z;
    s.y=InverseCell[0*3+1]*posvec.x + InverseCell[1*3+1]*posvec.y + InverseCell[2*3+1]*posvec.z;
    s.z=InverseCell[0*3+2]*posvec.x + InverseCell[1*3+2]*posvec.y + InverseCell[2*3+2]*posvec.z;

    s.x -= static_cast<int>(s.x + ((s.x >= 0.0) ? 0.5 : -0.5));
    s.y -= static_cast<int>(s.y + ((s.y >= 0.0) ? 0.5 : -0.5));
    s.z -= static_cast<int>(s.z + ((s.z >= 0.0) ? 0.5 : -0.5));
    // convert from abc to xyz
    posvec.x=Cell[0*3+0]*s.x+Cell[1*3+0]*s.y+Cell[2*3+0]*s.z;
    posvec.y=Cell[0*3+1]*s.x+Cell[1*3+1]*s.y+Cell[2*3+1]*s.z;
    posvec.z=Cell[0*3+2]*s.x+Cell[1*3+2]*s.y+Cell[2*3+2]*s.z;
  }
}

static inline __host__ __device__ void VDW(const double3 FFarg, const double rr_dot, const double scaling, double& result) //Lennard-Jones 12-6
{
  // FFarg[0] = epsilon; FFarg[1] = sigma //
  //double arg1 = 4.0 * FFarg.x;
  //double arg2 = FFarg.y * FFarg.y;
  //double arg3 = FFarg.z; //the Shift if you are using shifted
  double temp = (rr_dot / FFarg.y);
  double temp3 = temp * temp * temp;
  double rri3 = 1.0 / (temp3 + 0.5 * (1.0 - scaling) * (1.0 - scaling));
  //double rri6 = rri3 * rri3;
  double term = FFarg.x * (rri3 * (rri3 - 1.0)) - FFarg.z;
  //double dlambda_term = scaling * arg1 * (rri6 * (2.0 * rri3 - 1.0));
  result = scaling * term; //result[1] = scaling < 1.0 ? term + (1.0 - scaling) * dlambda_term : 0.0;
}

//https://forums.developer.nvidia.com/t/calling-all-juffas-whats-up-with-erfcf-nowadays/262973/2

__forceinline__ __device__ float raw_ex2 (float a)
{
    float r;
    asm ("ex2.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ float fasterfc (float a)
{
    float t;
    t =             -1.64611265e-6;   // -0x1.b9e000p-20
    t = fmaf (t, a,  2.95254722e-5);  //  0x1.ef5af0p-16
    t = fmaf (t, a, -2.33422339e-4);  // -0x1.e985aap-13
    t = fmaf (t, a,  1.04246172e-3);  //  0x1.11466cp-10
    t = fmaf (t, a, -2.55015842e-3);  // -0x1.4e411ep-9
    t = fmaf (t, a,  3.19798535e-4);  //  0x1.4f5544p-12
    t = fmaf (t, a,  2.76054665e-2);  //  0x1.c449b8p-6
    t = fmaf (t, a, -1.48274124e-1);  // -0x1.2faa58p-3
    t = fmaf (t, a, -9.18447673e-1);  // -0x1.d63ec6p-1
    t = fmaf (t, a, -1.62790680e+0);  // -0x1.a0be80p+0
    t = t * a;
    return raw_ex2 (t);
}


__device__ void RecordBlockAverage(double2*& Average, double Value, unsigned int Cycle, unsigned int BlockSize)
{
  unsigned int blockID = Cycle/BlockSize;
  if(blockID >= 5) blockID --;
  Average[blockID].x += Value;
  Average[blockID].y += Value * Value;
}

void RecordBlockAverage(std::vector<double2>& Average, double Value, unsigned int Cycle, unsigned int BlockSize)
{
  unsigned int blockID = Cycle/BlockSize;
  Average[blockID].x += Value;
  Average[blockID].y += Value * Value;
}

void PrintBlockAverages(double2* AverageArray, unsigned int BlockSize, unsigned int Cycles)
{
  double OverallAverage   = 0.0;
  double OverallSQAverage = 0.0;
  //double OverallErrorBar  = 0.0;
  unsigned int Nblock = 5;
  for(unsigned int i = 0; i < Nblock; i++)
  {
    if(i == Nblock - 1)
    {
      if(Cycles % BlockSize != 0) BlockSize += Cycles % BlockSize;
    }
    double Average   = AverageArray[i].x; 
    Average   /= BlockSize; OverallAverage   += Average;
    double SQAverage = AverageArray[i].y; 
    SQAverage /= BlockSize; OverallSQAverage += Average * Average;
    double ErrorBar  = 2.0 * pow((SQAverage - Average * Average), 0.5);
    printf("Cycle: %zu, BlockSize: %zu, Average: %.5f, Errorbar: %.5f\n", Cycles, BlockSize, Average, ErrorBar);
  }
  //OverallAverage   /= 5.0;
  //OverallSQAverage /= 5.0;
  //printf("Overall Average: %.5f, Overall Errorbar: %.5f\n", OverallAverage, OverallErrorBar);
  printf("Overall: Average: %.5f, ErrorBar: %.5f\n", OverallAverage/Nblock, 2.0 * pow((OverallSQAverage/Nblock - OverallAverage/Nblock * OverallAverage/Nblock), 0.5));
}

// Copied from NIST FEASST, see if this is faster //
static inline __host__ __device__ double forward_difference_interpolation(const double value0, const double* data, const unsigned int NBins)
{
  double sds = value0 * (double) NBins;
  const int k = int(sds);
  //const double xi = sds - k;
  const double vk = data[k];
  return vk;
}

static inline void Initialize_Erfc_Interpolation(std::vector<double>& Table, double alpha, double cutoff, unsigned int Table_Size)
{
  printf("Initializing Table, size: %zu\n", Table_Size);
  printf("Cutoff: %.5f, Alpha: %.5f\n", cutoff, alpha);
  double bin_spacing = 1.0 / (Table_Size - 1);
  //bin_spacing * bin values are from 0 to 1, it is squared-distance normalized by cutoff squared
  for (int bin = 0; bin < Table_Size; bin++)
  {
    double x = sqrt(bin_spacing * bin) * cutoff;
    Table[bin] = std::erfc(alpha*x)/x;
  }
}

static inline __host__ __device__ void CoulombRealInterpolated(const double chargeA, const double chargeB, const double Reduced_r_SQ, double& result, const double prefactor, double* Erfc_Table, unsigned int Erfc_Table_Size)
{
  // Reduced_r_SQ is the distance squared divided by the CutoffCoulomb squared, directly feed to the interpolation //
    result = prefactor * chargeA * chargeB * forward_difference_interpolation(Reduced_r_SQ, Erfc_Table, Erfc_Table_Size);
}

static inline __device__ void CoulombReal(const double chargeA, const double chargeB, const double r, const double scaling, double& result, const double prefactor, const double alpha) //energy = -q1*q2/r
{
  //const double term      = chargeA * chargeB * static_cast<double>(erfc( static_cast<float>(alpha * r)));/*static_cast<double>(fasterfc((float) (alpha * r)));*//*erfc(alpha * r)*/;
  
  const double term      = chargeA * chargeB * /*erfc( (alpha * r));*/static_cast<double>(erfc((float) (alpha * r)));/*erfc(alpha * r)*/;
         result = prefactor * scaling * term / r;
}

static inline __host__ void CoulombReal_CPU(const double chargeA, const double chargeB, const double r, const double scaling, double& result, const double prefactor, const double alpha) //energy = -q1*q2/r
{
  //const double term      = chargeA * chargeB * static_cast<double>(erfc( static_cast<float>(alpha * r)));/*static_cast<double>(fasterfc((float) (alpha * r)));*//*erfc(alpha * r)*/;
  
  const double term      = chargeA * chargeB * /*erfc( (alpha * r));*/static_cast<double>(erfc((float) (alpha * r)));/*erfc(alpha * r)*/;
         result = prefactor * scaling * term / r;
}
