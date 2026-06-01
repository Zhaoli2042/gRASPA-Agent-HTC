#include <omp.h>
#include "ewald_preparation.h"

void Check_WaveVector_CPUGPU(host_atom& Host_system, device_atom& Sim)
{
  printf(" ****** CHECKING WaveVectors Stored on CPU vs. GPU ****** \n");
  unsigned int numberOfWaveVectors = (Sim.kmax.x + 1) * (2 * Sim.kmax.y + 1) * (2 * Sim.kmax.z + 1);
  Complex GPUWV[numberOfWaveVectors];
  cudaMemcpy(GPUWV, Sim.AdsorbateEik, numberOfWaveVectors * sizeof(Complex), cudaMemcpyDeviceToHost);
  unsigned int numWVCPU            = Host_system.AdsorbateEik.size();
  if(numberOfWaveVectors != numWVCPU) printf("ERROR: Number of CPU WaveVectors does NOT EQUAL to the GPU one!!!");
  unsigned int counter = 0;
  for(unsigned int i = 0; i < numberOfWaveVectors; i++)
  {
    double diff_real = abs(Host_system.AdsorbateEik[i].real - GPUWV[i].real);
    double diff_imag = abs(Host_system.AdsorbateEik[i].imag - GPUWV[i].imag);
    if(i < 10)
      printf("Wave Vector %zu, CPU: %.5f %.5f, GPU: %.5f %.5f\n", i, Host_system.AdsorbateEik[i].real, Host_system.AdsorbateEik[i].imag, GPUWV[i].real, GPUWV[i].imag);
    if(diff_real > 1e-10 || diff_imag > 1e-10)
    {
      counter++;
      if(counter < 10) printf("There is a difference in GPU/CPU WaveVector at position %zu: CPU: %.5f %.5f, GPU: %.5f %.5f\n", i, Host_system.AdsorbateEik[i].real, Host_system.AdsorbateEik[i].imag, GPUWV[i].real, GPUWV[i].imag);
    }
  }
  if(counter >= 10) printf("More than 10 WaveVectors mismatch.\n");
  //Also check Framework Eik vectors//
  /*
  printf(" ****** CHECKING Framework WaveVectors Stored on CPU ****** \n");
  for(unsigned int i = 0; i < numberOfWaveVectors; i++)
  {
    if(i < 10) printf("Framework Wave Vector %zu, real: %.5f imag: %.5f\n", i, SystemComponents.FrameworkEik[i].real(), SystemComponents.FrameworkEik[i].imag());
  }
  */
}

//////////////////////////////////////////////////////////
// General Functions for User-defined Complex Variables //
//////////////////////////////////////////////////////////
__device__ void Initialize_Vectors(device_atom& Sim, share_atom* share_New, unsigned short Oldsize, unsigned short Newsize, unsigned int numberOfAtoms)
{
  int kx_max = Sim.kmax.x;
  int ky_max = Sim.kmax.y;
  int kz_max = Sim.kmax.z;
  //New first, then old//
  //New//
  Complex tempcomplex; tempcomplex.real = 1.0; tempcomplex.imag = 0.0;
  for(unsigned int posi=0; posi < Newsize + Oldsize; ++posi)
  {
    tempcomplex.real = 1.0; tempcomplex.imag = 0.0;
    double3 pos = share_New[posi].pos;
    Sim.eik_x[posi + 0 * numberOfAtoms] = tempcomplex;
    Sim.eik_y[posi + 0 * numberOfAtoms] = tempcomplex;
    Sim.eik_z[posi + 0 * numberOfAtoms] = tempcomplex;
    double3 s; matrix_multiply_by_vector(Sim.InverseCell, pos, s); s*=2*M_PI; 
    tempcomplex.real = std::cos(s.x); tempcomplex.imag = std::sin(s.x); Sim.eik_x[posi + 1 * numberOfAtoms] = tempcomplex;
    tempcomplex.real = std::cos(s.y); tempcomplex.imag = std::sin(s.y); Sim.eik_y[posi + 1 * numberOfAtoms] = tempcomplex;
    tempcomplex.real = std::cos(s.z); tempcomplex.imag = std::sin(s.z); Sim.eik_z[posi + 1 * numberOfAtoms] = tempcomplex;
  }
  // Calculate remaining positive kx, ky and kz by recurrence
  for(unsigned int kx = 2; kx <= kx_max; ++kx)
  {
    for(unsigned int i = 0; i != numberOfAtoms; ++i)
    {
      Sim.eik_x[i + kx * numberOfAtoms] = multiply(Sim.eik_x[i + (kx - 1) * numberOfAtoms], Sim.eik_x[i + 1 * numberOfAtoms]);
    }
  }
  for(unsigned int ky = 2; ky <= ky_max; ++ky)
  {
    for(unsigned int i = 0; i != numberOfAtoms; ++i)
    {
      Sim.eik_y[i + ky * numberOfAtoms] = multiply(Sim.eik_y[i + (ky - 1) * numberOfAtoms], Sim.eik_y[i + 1 * numberOfAtoms]);
    }
  }
  for(unsigned int kz = 2; kz <= kz_max; ++kz)
  {
    for(unsigned int i = 0; i != numberOfAtoms; ++i)
    {
      Sim.eik_z[i + kz * numberOfAtoms] = multiply(Sim.eik_z[i + (kz - 1) * numberOfAtoms], Sim.eik_z[i + 1 * numberOfAtoms]);
    }
  }
}
//Zhao's note: this is slightly different from gRASPA-main, we put the preparation of wavevectors together with Movepreparation to reduce single thread latency//
__device__ void Initialize_EwaldVector_General(device_atom& Sim, share_atom* share_New, unsigned short Oldsize, unsigned short Newsize, unsigned int numberOfAtoms)
{
  Initialize_Vectors(Sim, share_New, Oldsize, Newsize, numberOfAtoms);
}

__device__ void JustStore_Ewald(device_atom& Sim, unsigned int nvec, unsigned int i)
{
  //unsigned int i         = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < nvec) Sim.tempEik[i] = Sim.AdsorbateEik[i];
}

///////////////////////////////////////////////////////////////
// CALCULATE FOURIER PART OF THE COULOMBIC ENERGY FOR A MOVE //
///////////////////////////////////////////////////////////////

__device__ double Fourier_Ewald_Diff(device_atom& Sim, share_atom* share_New, Complex* SameTypeEik, Complex* CrossTypeEik, unsigned short Oldsize, unsigned short Newsize, bool UseTempVector, unsigned int kxyz)
{
  //Zhao's note: provide an additional Nblock to distinguish Host-Guest and Guest-Guest Ewald//
  //Guest-Guest is the first half, Host-Guest is the second//

  double alpha_squared = Sim.Alpha * Sim.Alpha;
  double prefactor     = Sim.Prefactor * (2.0 * M_PI / Sim.Volume);

  unsigned short numberOfAtoms = Oldsize + Newsize;

  double tempE = 0.0;
/*
  int kx = Sim.k[kxyz].x;
  int ky = Sim.k[kxyz].y;
  int kz = Sim.k[kxyz].z;
*/
  int       kz      = kxyz%(2 * Sim.kmax.z + 1) - Sim.kmax.z;
  int       kxy     = kxyz/(2 * Sim.kmax.z + 1);
  int       kx      = kxy /(2 * Sim.kmax.y + 1);
  int       ky      = kxy %(2 * Sim.kmax.y + 1) - Sim.kmax.y;
  unsigned int    ksqr    = kx * kx + ky * ky + kz * kz;

    if((ksqr != 0) && (static_cast<double>(ksqr) < Sim.ReciprocalCutOff))
    {
      Complex cksum_old; cksum_old.real = 0.0; cksum_old.imag = 0.0;
      Complex cksum_new; cksum_new.real = 0.0; cksum_new.imag = 0.0;
      
      //Zhao's note: These 3 lines costs 10 registers per thread..., consider optimize...
      //These 3 lines below cost 20 registers...
      //Preparation of kvec and tempkvec is moved to host (CPU), now just read from a precomputed array
      double factor = (kx == 0) ? (1.0 * prefactor) : (2.0 * prefactor);
      //double factor = 1.0;
      //OLD//
      
      for(unsigned int i = 0; i < Oldsize + Newsize; ++i)
      {
        Complex eik_temp  = Sim.eik_y[i + numberOfAtoms * static_cast<unsigned short>(std::abs(ky))];
        eik_temp.imag     = ky>=0 ? eik_temp.imag : -eik_temp.imag;
        Complex eik_xy    = multiply(Sim.eik_x[i + numberOfAtoms * static_cast<unsigned short>(kx)], eik_temp);

        eik_temp          = Sim.eik_z[i + numberOfAtoms * static_cast<unsigned short>(std::abs(kz))];
        eik_temp.imag     = kz>=0 ? eik_temp.imag : -eik_temp.imag;
        double charge     = share_New[i].charge;
        double scaling    = 1.0; 
        Complex tempi     = multiply(eik_xy, eik_temp);
        if(i < Newsize)
        {
          cksum_new.real += scaling * charge * tempi.real;
          cksum_new.imag += scaling * charge * tempi.imag;
        }
        else
        {
          cksum_old.real += scaling * charge * tempi.real;
          cksum_old.imag += scaling * charge * tempi.imag;
        }
      }
      
      //double3 tempkvec   = kvec_x + kvec_y + kvec_z;
      double3 tempkvec = Sim.kvec[kxyz];
      double  rksq       = dot(tempkvec, tempkvec);
      double  temp       = factor * std::exp((-0.25 / alpha_squared) * rksq) / rksq;
      
      //double temp = 1.0;
      Complex newV; Complex OldV;
      //Zhao's note: this is for CBCF insertion, where insertion is the second step. The intermediate Eik is tempEik, is the one we should use//
        //Same type part: update tempEik//
        if(UseTempVector)
        {
          OldV.real = Sim.tempEik[kxyz].real;  OldV.imag = Sim.tempEik[kxyz].imag;
        }
        else
        {
          OldV.real = SameTypeEik[kxyz].real; OldV.imag = SameTypeEik[kxyz].imag;
        }
        newV.real          = OldV.real + cksum_new.real - cksum_old.real;
        newV.imag          = OldV.imag + cksum_new.imag - cksum_old.imag;
        tempE             += temp * ComplexNorm(newV);
        tempE             -= temp * ComplexNorm(OldV);
        Sim.tempEik[kxyz] = newV; //Guest-Guest, do the normal Ewald, update the wave vector//

        OldV.real = CrossTypeEik[kxyz].real;  OldV.imag = CrossTypeEik[kxyz].imag;
        tempE += 2.0 * temp * (OldV.real * (cksum_new.real - cksum_old.real) + OldV.imag * (cksum_new.imag - cksum_old.imag));
    }
  return tempE;
}

__device__ void Update_Ewald_Stored(Complex* Eik, Complex* Temp_Eik, unsigned int nvec)
{
  //unsigned int i         = blockIdx.x * blockDim.x + threadIdx.x;
  
  /*if(i < nvec)*/for(unsigned int i = 0; i < nvec; i++) Eik[i] = Temp_Eik[i];
}
