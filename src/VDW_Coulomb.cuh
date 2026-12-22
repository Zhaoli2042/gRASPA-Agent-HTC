// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 Zhao Li (CUDA portability modifications under MITNC-1.0)

#include "Ewald_Energy_Functions.h"

//Copied directly from RASPA2 :(

__device__ void RotateVectorAboutX(double3& vec, double angle)
{
  double y=vec.y*cospi(angle)-vec.z*sinpi(angle);
  double z=vec.z*cospi(angle)+vec.y*sinpi(angle);
  vec.y = y; vec.z = z;
}

__device__ void RotateVectorAboutY(double3& vec,double angle)
{
  double x=vec.x*cospi(angle)-vec.z*sinpi(angle);
  double z=vec.z*cospi(angle)+vec.x*sinpi(angle);
  vec.x = x; vec.z = z;
}

__device__ void RotateVectorAboutZ(double3& vec,double angle)
{
  double x=vec.x*cospi(angle)-vec.y*sinpi(angle);
  double y=vec.y*cospi(angle)+vec.x*sinpi(angle);
  vec.x = x; vec.y = y;
}


__device__ void RotationAroundAxis(double3& pos, double theta, double3 Axis)
{
  double w,s,c,rot[3*3];

  c=cos(theta);
  w=1.0-c;
  s=sin(theta);

  rot[0*3+0]=(Axis.x)*(Axis.x)*w+c;
  rot[0*3+1]=(Axis.x)*(Axis.y)*w+(Axis.z)*s;
  rot[0*3+2]=(Axis.x)*(Axis.z)*w-(Axis.y)*s;
  rot[1*3+0]=(Axis.x)*(Axis.y)*w-(Axis.z)*s;
  rot[1*3+1]=(Axis.y)*(Axis.y)*w+c;
  rot[1*3+2]=(Axis.y)*(Axis.z)*w+(Axis.x)*s;
  rot[2*3+0]=(Axis.x)*(Axis.z)*w+(Axis.y)*s;
  rot[2*3+1]=(Axis.y)*(Axis.z)*w-(Axis.x)*s;
  rot[2*3+2]=(Axis.z)*(Axis.z)*w+c;

  w=pos.x*rot[0*3+0]+pos.y*rot[0*3+1]+pos.z*rot[0*3+2];
  s=pos.x*rot[1*3+0]+pos.y*rot[1*3+1]+pos.z*rot[1*3+2];
  c=pos.x*rot[2*3+0]+pos.y*rot[2*3+1]+pos.z*rot[2*3+2];
  pos.x=w;
  pos.y=s;
  pos.z=c;
}

__device__ void PrepareTranslationPositions(device_atom& Sim, share_atom* share_New, unsigned short& SelectedMolecule, short MoveType)
{
  Sim.cycle ++;
  double3 MaxChange = {1.0, 1.0, 1.0};
  if(Sim.RandomOffset + 4 >= Sim.RandomSize)
    Sim.RandomOffset = 0;

  double3 RANDOM    = {Sim.Random[Sim.RandomOffset],
                       Sim.Random[Sim.RandomOffset+1],
                       Sim.Random[Sim.RandomOffset+2]};

  //Framework is the first molecule, here we select the adsorbate (start from 1)//
  SelectedMolecule = static_cast<unsigned short>(Sim.Random[Sim.RandomOffset + 3] * Sim.TotalAdsorbateMolecules) + Sim.NFrameworks;
  Sim.RandomOffset += 4;
  if(MoveType == TRANSLATION)
  {
    Sim.TranslationPerformed ++;
  }
  else if(MoveType == ROTATION)
  {
    //MaxChange = {30.0/(180/3.1415), 30.0/(180/3.1415), 30.0/(180/3.1415)}; //Angle (now in radian)
    MaxChange = {0.166667, 0.166667, 0.166667}; //30 deg / 180
    Sim.RotationPerformed ++;
  }

  if(Sim.PreConfig)
  {
    //Just read the pregenerated config//
    //Select a config from the pregenerated translation/rotation configs//
    unsigned int SelectedConfig = static_cast<unsigned int>(RANDOM.x * Sim.Canonical_NMol) + Sim.Insertion_NMol;
    Sim.SelectedConfig = SelectedConfig;
    //if(Sim.cycle < 500) printf("SelectedConfig for TR/RO: %lu, NewHG_E: %.5f\n", SelectedConfig, Sim.ConfE[SelectedConfig]);
    unsigned short startLocation = Sim.NFrameworkAtoms + (SelectedMolecule - Sim.NFrameworks)* Sim.Molsize;     
    for(unsigned int i = 0; i < Sim.Molsize; i++)
    { 
      //New Position//
      share_New[i].pos   = Sim.Confpos[Sim.Molsize * SelectedConfig + i];
      share_New[i].charge= Sim.charge[i + Sim.NFrameworkAtoms];
      share_New[i].Type  = Sim.Type[i + Sim.NFrameworkAtoms];
      share_New[i].MolID = SelectedMolecule;
      //Old Position//
      unsigned short AtomLocation = startLocation + i;
      share_New[i + Sim.Molsize].pos    = Sim.pos[AtomLocation];
      share_New[i + Sim.Molsize].charge = Sim.charge[AtomLocation];
      share_New[i + Sim.Molsize].Type   = Sim.Type[AtomLocation];
      share_New[i + Sim.Molsize].MolID  = SelectedMolecule;
    }
  }
  else //Generate new config//
  {
  unsigned short startLocation = Sim.NFrameworkAtoms + (SelectedMolecule - Sim.NFrameworks)* Sim.Molsize;
  double3 Change = (RANDOM - 0.5) * MaxChange * 2.0; 

  //if(MoveType == ROTATION) Change *= 1.0/dot(Change, Change);
  for(unsigned int i = 0; i < Sim.Molsize; i++)
  {
    unsigned short AtomLocation = startLocation + i;
    //New Position//
    if(MoveType == ROTATION)
    {
      double3 dist = Sim.pos[AtomLocation] - Sim.pos[startLocation];
      if(i > 0)
      {
        RotateVectorAboutX(dist, Change.x);
        RotateVectorAboutY(dist, Change.y);
        RotateVectorAboutZ(dist, Change.z);
      }
      share_New[i].pos = Sim.pos[startLocation] + dist;
    }
    else if(MoveType == TRANSLATION)
      share_New[i].pos = Sim.pos[AtomLocation] + Change;
  
    share_New[i].charge= Sim.charge[AtomLocation];
    share_New[i].Type  = Sim.Type[AtomLocation];
    share_New[i].MolID = SelectedMolecule;
    //Old Position//
    share_New[i + Sim.Molsize].pos    = Sim.pos[AtomLocation];
    share_New[i + Sim.Molsize].charge = Sim.charge[AtomLocation];
    share_New[i + Sim.Molsize].Type   = Sim.Type[AtomLocation];
    share_New[i + Sim.Molsize].MolID  = SelectedMolecule;
  }
  }
}

__device__ double Calculate_Trial_Energy(share_atom* share_New, const double3 SimPos, const double3* ForceField, const double chargeA, const unsigned short TypeA, const unsigned short FFsize, const unsigned short Newsize, const unsigned short Oldsize, const unsigned short AtomMolID_sims, const double CutoffVDWSq, const double CutoffCoulombSq, const double* Cell, const double* InverseCell, const double Prefactor, /*const double Alpha,*/ const bool Cubic, bool& Overlap, bool New, double* Erfc_Table, unsigned int Erfc_Table_Size)
{
  double E = 0.0;
  double result = 0.0;
  
  const double InverseCoulombSq = 1.0 / CutoffCoulombSq;
  //bool Overlap = false;
  //New positions//
  if(New)
  {
  for(unsigned int k = 0; k < Newsize; k++) //Loop over Atoms in New//
  {
    if(AtomMolID_sims == share_New[k].MolID) continue;
    double3 dist = SimPos - share_New[k].pos;
    PBC(dist, Cell, InverseCell, Cubic);
    const double rr_dot = dot(dist, dist);
    if(rr_dot < CutoffVDWSq)
    {
      const short TypeB = share_New[k].Type;
      VDW(ForceField[TypeA * FFsize + TypeB], rr_dot, 1.0, result);
      if(result > 1e5 /*device_New.OverlapCriteria*/ || rr_dot < 0.01) //If vdw energy greater than overlap criteria or too close
      {
        Overlap = true; 
        //If this return value is zero (should also work though, since I have the Overlap shared bool), the move are having wrong energies
        //This might mean that Overlap flag isn't working...
        return 1e6; //device_New.HugeEnergyForRejection; //Assign a huge energy that is never going to be accepted, may cause bug//
        //E = device_New.HugeEnergyForRejection;
        //Overlap = true;
      }
      E += result;
    }
    if(rr_dot < CutoffCoulombSq)
    {
      //const double r = sqrt(rr_dot);
      //CoulombReal(chargeA, share_New[k].charge, r, 1.0, result, Prefactor, Alpha);
      CoulombRealInterpolated(chargeA, share_New[k].charge, rr_dot * InverseCoulombSq, result, Prefactor, Erfc_Table, Erfc_Table_Size);
      //printf("result: %.5f\n", result);
      E += result;
    }
  }
  }
  else
  {
  //Old positions//
  for(unsigned int k = Newsize; k < Newsize + Oldsize; k++) //Loop over Atoms in device_New, Old positions//
  {
    if(AtomMolID_sims == share_New[k].MolID) continue;
    double3 dist = SimPos - share_New[k].pos;
    PBC(dist, Cell, InverseCell, Cubic);
    const double rr_dot = dot(dist, dist);
    if(rr_dot < CutoffVDWSq)
    {
      const short TypeB = share_New[k].Type;
      VDW(ForceField[TypeA * FFsize + TypeB], rr_dot, 1.0, result);
      E -= result;
    }
    if(rr_dot < CutoffCoulombSq)
    {
      //const double r = sqrt(rr_dot);
      //CoulombReal(chargeA, share_New[k].charge, r, 1.0, result, Prefactor, Alpha);
      CoulombRealInterpolated(chargeA, share_New[k].charge, rr_dot * InverseCoulombSq, result, Prefactor, Erfc_Table, Erfc_Table_Size);
      //printf("result: %.5f\n", result);
      E -= result;
    }
  }
  }
  return E;
}

__device__ void Accept_Translation(device_atom& Sim, share_atom* share_New, unsigned short SelectedMolecule, short MoveType)
{
  if(MoveType == TRANSLATION) Sim.TranslationAccepted ++;
  if(MoveType == ROTATION)    Sim.RotationAccepted ++;
  unsigned short AtomLocation = (SelectedMolecule - Sim.NFrameworks) * Sim.Molsize + Sim.NFrameworkAtoms;
  for(unsigned int i = 0; i < Sim.Molsize; i++)
  {
    Sim.pos[AtomLocation + i] = share_New[i].pos;
  }
}

__device__ void PrepareInsertionPositions(device_atom& Sim, share_atom* share_New, unsigned short& SelectedMolecule)
{
  Sim.cycle ++;
  Sim.InsertionPerformed ++;

  if(Sim.RandomOffset + 3 >= Sim.RandomSize)
      Sim.RandomOffset = 0;
  double3 RANDOM    = {Sim.Random[Sim.RandomOffset],
                       Sim.Random[Sim.RandomOffset+1],
                       Sim.Random[Sim.RandomOffset+2]};
  Sim.RandomOffset += 3;
  SelectedMolecule = Sim.TotalAdsorbateMolecules + Sim.NFrameworks;

  if(Sim.PreConfig)
  {
    //Just read the pregenerated config//
    unsigned int SelectedConfig = static_cast<unsigned int>(RANDOM.x * Sim.Insertion_NMol);
    Sim.SelectedConfig = SelectedConfig;
    for(unsigned int i = 0; i < Sim.Molsize; i++)
    {
      //New Position//
      share_New[i].pos   = Sim.Confpos[Sim.Molsize * SelectedConfig + i];
      share_New[i].charge= Sim.charge[i + Sim.NFrameworkAtoms];
      share_New[i].Type  = Sim.Type[i + Sim.NFrameworkAtoms];
      share_New[i].MolID = SelectedMolecule;
    }
  }
  else
  {
    double3 abc = {Sim.Cell[0], Sim.Cell[4], Sim.Cell[8]};
    //New Position//
    share_New[0].pos   = abc * RANDOM;
    share_New[0].charge= Sim.charge[0 + Sim.NFrameworkAtoms];
    share_New[0].Type  = Sim.Type[0 + Sim.NFrameworkAtoms];
    share_New[0].MolID = SelectedMolecule;
    if(Sim.Molsize > 1)
    {
      if(Sim.RandomOffset + 3 >= Sim.RandomSize)
        Sim.RandomOffset = 0;
      
      Sim.RandomOffset += 3;

      //double3 Change = (RANDOM - 0.5) * 0.5; //radian, not degree
      //double3 r0 = Sim.RotationMatrix[3 * Sim.Offset_RotMat]; 
      //double3 r1 = Sim.RotationMatrix[3 * Sim.Offset_RotMat+1];
      //double3 r2 = Sim.RotationMatrix[3 * Sim.Offset_RotMat+2];
      if(Sim.Offset_RotMat + (Sim.Molsize) >= Sim.distsize)
        Sim.Offset_RotMat = 0;
      Sim.Offset_RotMat ++;
      for(unsigned int i = 1; i < Sim.Molsize; i++)
      {
        //Use Random Quaternions to get new positions//
        //Idea: since rotation are all from one template, we can precompute the rotated distance vectors!//
        const unsigned short AdsorbateAtomIdx = Sim.NFrameworkAtoms + i;
        double3 Vec = Sim.RotatedDistances[Sim.Offset_RotMat];

        share_New[i].pos   = Vec + share_New[0].pos;
        share_New[i].charge= Sim.charge[AdsorbateAtomIdx];
        share_New[i].Type  = Sim.Type[AdsorbateAtomIdx];
        share_New[i].MolID = SelectedMolecule;
      
        Sim.Offset_RotMat ++;
      }
    }
  }
}

__device__ void AcceptInsertion(device_atom& Sim, share_atom* share_New, unsigned short SelectedMolecule)
{
  Sim.InsertionAccepted ++;
  unsigned short AtomLocation = (SelectedMolecule - Sim.NFrameworks) * Sim.Molsize + Sim.NFrameworkAtoms;
  for(unsigned int i = 0; i < Sim.Molsize; i++)
  {
    Sim.pos[AtomLocation + i]   = share_New[i].pos;
    Sim.charge[AtomLocation + i]= share_New[i].charge;
    Sim.MolID[AtomLocation + i] = SelectedMolecule;
    Sim.Type[AtomLocation + i]  = share_New[i].Type;
  }
  Sim.TotalAdsorbateMolecules += 1;

}

__device__ void PrepareDeletionPositions(device_atom& Sim, share_atom* share_New, unsigned short& SelectedMolecule)
{
  Sim.cycle ++;
  Sim.DeletionPerformed ++;
  if(Sim.RandomOffset + 1 >= Sim.RandomSize)
    Sim.RandomOffset = 0;

  SelectedMolecule = static_cast<unsigned short>(Sim.Random[Sim.RandomOffset] * Sim.TotalAdsorbateMolecules) + Sim.NFrameworks;

  Sim.RandomOffset += 1;
  unsigned short AtomLocation = Sim.NFrameworkAtoms + (SelectedMolecule - Sim.NFrameworks)* Sim.Molsize;
  for(unsigned int i = 0; i < Sim.Molsize; i++)
  {
    //Old Position//
    share_New[i].pos   = Sim.pos[AtomLocation + i];
    share_New[i].charge= Sim.charge[AtomLocation + i];
    share_New[i].Type  = Sim.Type[AtomLocation + i];
    share_New[i].MolID = SelectedMolecule;
  }
}

__device__ double VDW_Wrapper(device_atom& Sim, share_atom* share_New, const unsigned short Newsize, const unsigned short Oldsize, bool& Overlap, bool New, double& GG_E, /*unsigned short step,*/ unsigned short& offset, unsigned short& HostGuestThread)
{
  //For the thread that is doing both HG and GG, sum the GG part here, and minus it out//
  const bool Cubic = false;
  //Cases where Host-Guest can be skipped//
  //1.Old (!New), definitely skip HG//
  //2.New but Sim.PreConfig, skip HG//
  bool SkipHG = false;
  if(!New) SkipHG = true;
  if(New && Sim.PreConfig) SkipHG = true;
  unsigned short  NAtoms  = (Sim.TotalAdsorbateMolecules) * Sim.Molsize;
  if(!SkipHG) NAtoms += Sim.NFrameworkAtoms;
  //Skip Host-Guest//
  unsigned short N_Per_Thread = NAtoms / blockDim.x;
  const unsigned short Residue = NAtoms % blockDim.x;

  if(Residue > 0) N_Per_Thread ++;

  if(!SkipHG) HostGuestThread = Sim.NFrameworkAtoms / N_Per_Thread;

  double E = 0.0;
  //GG_E = 0.0;

  bool Loop_Overlap = false;
  for(unsigned int j = 0; j < N_Per_Thread; j++) //Loop over Atoms in Sims//
  {
    if(Loop_Overlap) {Overlap = Loop_Overlap; return 0.0; };
    unsigned short AtomIndex = threadIdx.x * N_Per_Thread + j;
    
    if(AtomIndex >= NAtoms) continue; //Zhao's question: what is the purpose of this line?
    //Zhao's note: move the following lines here, fix the issue of OLD energies not calculated//
    //Skip Host-Guest//
    if(SkipHG)
    {
      AtomIndex += Sim.NFrameworkAtoms;
    }
    const unsigned short  TypeA     = Sim.Type[AtomIndex];
    const double3 SimPos    = Sim.pos[AtomIndex];
    const unsigned short  AtomMolID = Sim.MolID[AtomIndex];
    //New positions//
    double Energy = Calculate_Trial_Energy(share_New, SimPos, Sim.ForceField, Sim.charge[AtomIndex], TypeA, Sim.FFsize, Newsize, Oldsize, AtomMolID, Sim.CutoffVDWSq, Sim.CutoffCoulombSq, Sim.Cell, Sim.InverseCell, Sim.Prefactor, /*Sim.Alpha,*/ Cubic, Loop_Overlap, New, Sim.Erfc_Table, Sim.Erfc_Table_Size);

    if(New && threadIdx.x == HostGuestThread && AtomIndex >= Sim.NFrameworkAtoms) 
    { 
      GG_E += Energy;
    }
    E += Energy;
  }
  //Zhao's note: minus the previously stored value here for Old-HostGuest
  if(!New)
  {
    E -= Sim.HostGuestNewMore[offset + threadIdx.x];
  }
  return E;
}
//Here as well, movetype stuff move to other single thread places//
__device__ double Ewald_Wrapper(device_atom& Sim, share_atom* share_New, unsigned short Newsize, unsigned short Oldsize)
{
  double E = 0.0;

  bool UseTempVector = false; //Zhao's note: Whether or not to use the temporary Vectors (Only used for CBCF Insertion in this function)//
  //unsigned int Nblock = 10000; //This determines whether to do same-type (host-host) vs. cross-type (host-guest), first half: same type (tempEik, update), second-half: no update, cross type//

  //If framework molecules are moved, sameType = Framework-Framework, CrossType = Framework-Adsorbate//
  //If adsorbate Molecules are moved, sameType = Adsorbate-Adsorbate, CrossType = Framework-Adsorbate//
  //The fourier sum//

  unsigned short N_Per_Thread = Sim.totalvec / blockDim.x;

  for(unsigned int j = 0; j < N_Per_Thread; j++) //Loop over k-points in the reciprocal space//
  {
    unsigned short current_vec = threadIdx.x * N_Per_Thread + j;
    E += Fourier_Ewald_Diff(Sim, share_New, Sim.AdsorbateEik, Sim.FrameworkEik, Oldsize, Newsize, UseTempVector, current_vec);
  }
  //if(MoveType == DELETION) E *= -1.0;
  return E;
}

__device__ void AcceptDeletion(device_atom& Sim, unsigned short SelectedMolecule)
{
  Sim.DeletionAccepted ++;
  unsigned short AtomLocation = (SelectedMolecule - Sim.NFrameworks) * Sim.Molsize + Sim.NFrameworkAtoms;
  unsigned short LastLocation = (Sim.TotalAdsorbateMolecules - 1) * Sim.Molsize + Sim.NFrameworkAtoms;
  if(Sim.TotalAdsorbateMolecules > 1)
  {
    //there is no need for updating this value if there is only 1 molecule to delete
    for(unsigned int i = 0; i < Sim.Molsize; i++)
    {
      Sim.pos[AtomLocation + i] = Sim.pos[LastLocation + i];
    }
  }
  Sim.TotalAdsorbateMolecules -= 1;
}

__device__ void Parallel_Reduction(double* sdata)
{
  short shift_i = blockDim.x / 2;
  while(shift_i != 0)
  {
    if(threadIdx.x < shift_i)
    {
      sdata[threadIdx.x] += sdata[threadIdx.x + shift_i];
    }
    __syncthreads();
    shift_i /= 2;
  }
}
__device__ unsigned short MovePreparation(device_atom& Sim, share_atom* share_New, short& MoveType, /*volatile*/ unsigned short& Newsize, /*volatile*/ unsigned short& Oldsize)
{
  unsigned short SelectedMolecule = 0;
  /*
  if(Sim.RandomOffset + 2 >= Sim.RandomSize)
    Sim.RandomOffset = 0;
  double RANDOM = Sim.Random[Sim.RandomOffset]; double RANDOM_2 = Sim.Random[Sim.RandomOffset + 1];
  Sim.RandomOffset += 2;

  //The initial value for MoveType is Deletion
  if(RANDOM > 0.34) //Translation, Rotation
  {
    if(RANDOM_2 > 0.5 && Sim.Molsize > 1)
    {  
      MoveType = ROTATION;
    }
    else MoveType = TRANSLATION;
  }
  else //Swap
  {
    if(RANDOM_2 > 0.5)
      MoveType = INSERTION;
  }
  if(Sim.TotalAdsorbateMolecules == 0) MoveType = INSERTION;
  */
  switch(MoveType)
  {
    case INSERTION:
    {
      PrepareInsertionPositions(Sim, share_New, SelectedMolecule);
      Newsize = Sim.Molsize;
      Oldsize = 0;
      break;
    }
    case DELETION:
    {
      PrepareDeletionPositions(Sim, share_New, SelectedMolecule);
      Newsize = 0;
      Oldsize = Sim.Molsize;
      break;
    }
    case TRANSLATION: case ROTATION:
    {
      PrepareTranslationPositions(Sim, share_New, SelectedMolecule, MoveType);
      Newsize = Sim.Molsize;
      Oldsize = Sim.Molsize;
      break;
    }
  }

  Initialize_EwaldVector_General(Sim, share_New, Oldsize, Newsize, Oldsize + Newsize/*, MoveType*/);
  return SelectedMolecule;
}

__device__ double GetPrefactor(device_atom Sim, short MoveType)
{
  double PreFactor = 1.0; //By default, non-swap moves are one
  if(MoveType == INSERTION)
  {
    PreFactor = Sim.Beta * Sim.Pressure * Sim.Volume / static_cast<double>(1 + Sim.TotalAdsorbateMolecules);
  }
  else if(MoveType == DELETION)
  {
    PreFactor = static_cast<double>(Sim.TotalAdsorbateMolecules) / (Sim.Beta * Sim.Pressure * Sim.Volume);
  }
  return PreFactor;
}

__device__ void SwapComplexPointer(Complex **r, Complex **s)
{
   Complex *temp = *r;
   *r = *s;
   *s = temp;
}

__device__ bool Judge_the_move(device_atom& Sim, share_atom* share_New, short& MoveType, unsigned short SelectedMolecule, double MoveEnergy, double& TotalE)
{
  //Acceptance Rule//
  if(Sim.RandomOffset + 1 >= Sim.RandomSize)
    Sim.RandomOffset = 0;
  double RANDOM = Sim.Random[Sim.RandomOffset];
  Sim.RandomOffset ++;
  double PreFactor = GetPrefactor(Sim, MoveType);

  bool Accept = false;

  if(RANDOM < (PreFactor * std::exp(-Sim.Beta * MoveEnergy)))
  {//If Accepted//
    Accept = true;
    if(MoveType == INSERTION)
    {
      AcceptInsertion(Sim, share_New, SelectedMolecule);
    }
    else if(MoveType == DELETION)
    {
      AcceptDeletion(Sim, SelectedMolecule);
    }
    else if(MoveType == TRANSLATION || MoveType == ROTATION)
    {
      Accept_Translation(Sim, share_New, SelectedMolecule, MoveType);
    }
    TotalE += MoveEnergy;
    //Swap Pointer//
    //https://stackoverflow.com/questions/15672805/c-swapping-pointers
    SwapComplexPointer(&Sim.tempEik, &Sim.AdsorbateEik);
  }
  return Accept;
}

__device__ void SelectMove(device_atom& Sim, short& MoveType)
{
  if(Sim.RandomOffset + 2 >= Sim.RandomSize)
    Sim.RandomOffset = 0;
  double RANDOM = Sim.Random[Sim.RandomOffset]; double RANDOM_2 = Sim.Random[Sim.RandomOffset + 1];
  Sim.RandomOffset += 2;

  //The initial value for MoveType is Deletion
  if(RANDOM > 0.34) //Translation, Rotation
  {
    if(RANDOM_2 > 0.5 && Sim.Molsize > 1)
    {  
      MoveType = ROTATION;
    }
    else MoveType = TRANSLATION;
  }
  else //Swap
  {
    if(RANDOM_2 > 0.5)
      MoveType = INSERTION;
  }
  //if(Sim.TotalAdsorbateMolecules == 0) MoveType = INSERTION;
}

__global__ void 
//__launch_bounds__(128, 1) //This leads to 152 instead of 96 registers per thread
SwapMove(device_atom* Sims, double* device_E, unsigned int NCycle)
{
  __shared__ double sdata[128];
  unsigned short block  = blockIdx.x;
  unsigned short thread = threadIdx.x;

  __shared__ unsigned short Newsize;
  __shared__ unsigned short Oldsize;
  __shared__ bool   Overlap;
  __shared__ double TotalE;
  __shared__ bool   Accept;

  __shared__ unsigned short offset;
  __shared__ unsigned short totaloffset;

  __shared__ share_atom share_New[10];
  if(thread == 0)
  {
    Sims[block].totalvec = (Sims[block].kmax.x + 1) * (2 * Sims[block].kmax.y + 1) * (2 * Sims[block].kmax.z + 1);
    Sims[block].cycle = 0;
    TotalE = 0.0;
  }
  __syncthreads();

  //double E  = 0.0;
  for(unsigned int step = 0; step < NCycle; step++)
  {
    short MoveType = DELETION;
    unsigned short SelectedMolecule = 0;

    double dE = 0.0;
    double HGE= 0.0;
    //Propose new positions, book-keeping, copy values to temporary struct, etc.//
    if(thread == 0)
    {
      //if(step > Sims[block].production_steps)
      RecordBlockAverage(Sims[block].MolAverage, (double) Sims[block].TotalAdsorbateMolecules, Sims[block].cycle, Sims[block].BlockSize);
      Overlap = false;
      SelectMove(Sims[block], MoveType); if(Sims[block].TotalAdsorbateMolecules == 0 && MoveType != INSERTION) Overlap = true;
      if(!Overlap)
      {
        SelectedMolecule = MovePreparation(Sims[block], share_New, MoveType, Newsize, Oldsize);
        if(Sims[block].PreConfig) Overlap = Sims[block].ConfOverlap[Sims[block].SelectedConfig];
        Accept  = false;
        offset      = SelectedMolecule * 128;
        totaloffset = Sims[block].TotalAdsorbateMolecules * 128;
      }
    }
    __syncthreads();
    if(!Overlap)
    {
    double GG_E = 0.0; //The GG_E for the thread where there is both host-guest and guest-guest

    //VDW, New//
    unsigned short HostGuestThread = 0;
    if(Newsize > 0 && !Overlap)
    {
      dE = VDW_Wrapper(Sims[block], share_New, Newsize, Oldsize, Overlap, true, GG_E, /*step,*/ offset, HostGuestThread);
      __syncthreads();
    }

    if(!Overlap)
    {
      if(Newsize > 0 && !Sims[block].PreConfig)
      {
        //MFI has 2304 atoms, dividable by 128!
        if(thread <= HostGuestThread)
        {
          HGE = dE;
        }
        
        if(thread == HostGuestThread)
        {
          HGE -= GG_E;
        }
      }
      //If there is no VDW overlap for New state, do the old state//
      if(Oldsize > 0)
      {
        dE += VDW_Wrapper(Sims[block], share_New, Newsize, Oldsize, Overlap, false, GG_E, /*step,*/ offset, HostGuestThread);
      }
      //Ewald Summation//
      dE += Ewald_Wrapper(Sims[block], share_New, Newsize, Oldsize/*, MoveType*/);

      sdata[thread] = dE;
      __syncthreads();

      //Parallel Reductions//
      Parallel_Reduction(sdata);

      if(thread == 0)
      {
        if(Newsize > 0 && Sims[block].PreConfig)//If using pregenerated config, just change HGE here, just for thread0
        { 
          HGE = Sims[block].ConfE[Sims[block].SelectedConfig];
          sdata[0] += HGE;
        }
        dE = sdata[0];
        Sims[block].EwaldPerformed ++;
        if(MoveType == INSERTION) // Insertion //
        {
          double deltaExclusion = Sims[block].ExclusionIntra + Sims[block].ExclusionAtom;
          dE -= deltaExclusion;
        }
        else if(MoveType == DELETION) // Deletion //
        {
          double deltaExclusion = Sims[block].ExclusionIntra + Sims[block].ExclusionAtom;
          dE += deltaExclusion;
        }
        Accept = Judge_the_move(Sims[block], share_New, MoveType, SelectedMolecule, dE, TotalE);
      }
      __syncthreads();
      if(Accept)
      {
        if(Oldsize > 0 && Newsize == 0) //Deletion, move the host-guest energy
        {
          if(totaloffset > (1*128))
            Sims[block].HostGuestNewMore[offset + thread] = Sims[block].HostGuestNewMore[totaloffset + thread];
        }
        if(Newsize > 0)
        {
          //Parallel_Reduction(HostGuestNew);
          Sims[block].HostGuestNewMore[offset + thread] = HGE;//HostGuestNew[thread];
        }
      }
    }
    }
    __syncthreads();
  }
  device_E[block] += TotalE;
}
