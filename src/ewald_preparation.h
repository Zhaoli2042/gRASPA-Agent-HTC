//#include <complex>
//#include <vector>
//////////////////////////////////////////////////////////
// General Functions for User-defined Complex Variables //
//////////////////////////////////////////////////////////
__host__ __device__ double ComplexNorm(Complex a)
{
  return a.real * a.real + a.imag * a.imag;
}

__host__ __device__ Complex multiply(Complex a, Complex b) //a*b = c for complex numbers//
{
  Complex c;
  c.real = a.real*b.real - a.imag*b.imag;
  c.imag = a.real*b.imag + a.imag*b.real;
  return c;
}

//#include "Ewald_Energy_Functions.h"

void Ewald_Total(host_atom& Host_system)
{
  //printf("****** Calculating Ewald Energy (CPU) ******\n");
  double recip_cutoff = Host_system.ReciprocalCutOff;
  int kx_max = Host_system.kmax.x;
  int ky_max = Host_system.kmax.y;
  int kz_max = Host_system.kmax.z;
  //if(FF.noCharges) return;
  double alpha = Host_system.Alpha; double alpha_squared = alpha * alpha;
  double prefactor = Host_system.Prefactor * (2.0 * M_PI / Host_system.Volume);

  double GGEwaldE = 0.0; double HHEwaldE = 0.0; double HGEwaldE = 0.0;
 
  double3 ax = {Host_system.InverseCell[0], Host_system.InverseCell[3], Host_system.InverseCell[6]}; //printf("ax: %.10f, %.10f, %.10f\n", Host_system.InverseCell[0], Host_system.InverseCell[3], Host_system.InverseCell[6]);
  double3 ay = {Host_system.InverseCell[1], Host_system.InverseCell[4], Host_system.InverseCell[7]}; //printf("ay: %.10f, %.10f, %.10f\n", Host_system.InverseCell[1], Host_system.InverseCell[4], Host_system.InverseCell[7]);
  double3 az = {Host_system.InverseCell[2], Host_system.InverseCell[5], Host_system.InverseCell[8]}; //printf("az: %.10f, %.10f, %.10f\n", Host_system.InverseCell[2], Host_system.InverseCell[5], Host_system.InverseCell[8]);
  
  unsigned int numberOfAtoms = 0;
  for(unsigned int i=0; i < Host_system.pos.size(); i++) //Skip the first one(framework)
  {
    numberOfAtoms += Host_system.pos[i].size();/*SystemComponents.Moleculesize[i] * SystemComponents.NumberOfMolecule_for_Component[i]*/;
  }
  //unsigned int numberOfWaveVectors = (kx_max + 1) * (2 * ky_max + 1) * (2 * kz_max + 1);
  //Zhao's note: if starting with an empty box, numberOfAtoms = 0, but to allocate space on the GPU, you cannot do zero space for an array//
  //Here, we use 2 * adsorbate_size, since this is the max size gonna be used in the Monte Carlo steps//
  unsigned int eik_atomsize = 0;
  for(unsigned int i = 0; i < Host_system.Template_pos.size(); i++)
  {
    /*if(eik_atomsize < Host_system.Template_pos[i].size())*/ eik_atomsize += Host_system.Template_pos[i].size();
  }
  eik_atomsize *= 2;
  if(eik_atomsize < numberOfAtoms) eik_atomsize = numberOfAtoms;
  std::vector<Complex>eik_x(eik_atomsize * (kx_max + 1));
  std::vector<Complex>eik_y(eik_atomsize * (ky_max + 1));
  std::vector<Complex>eik_z(eik_atomsize * (kz_max + 1));
  std::vector<Complex>eik_xy(eik_atomsize);
  unsigned int numberOfWaveVectors = (Host_system.kmax.x + 1) * (2 * Host_system.kmax.y + 1) * (2 * Host_system.kmax.z + 1);
  std::vector<Complex>AdsorbateEik(numberOfWaveVectors);
  std::vector<Complex>FrameworkEik(numberOfWaveVectors);
  // Construct exp(ik.r) for atoms and k-vectors kx, ky, kz = 0, 1 explicitly
  unsigned int count=0;
  unsigned int NFrameworks = 1;
  for(unsigned int comp=0; comp < Host_system.pos.size(); comp++)
  {
    for(unsigned int posi=0; posi < Host_system.pos[comp].size(); posi++)
    {
      //determine the component for i
      Complex Temporary; Temporary.real = 1.0; Temporary.imag = 0.0;
      double3 pos = Host_system.pos[comp][posi];
      eik_x[count + 0 * numberOfAtoms] = Temporary;
      eik_y[count + 0 * numberOfAtoms] = Temporary;
      eik_z[count + 0 * numberOfAtoms] = Temporary;
      double3 s; matrix_multiply_by_vector(Host_system.InverseCell.data(), pos, s); s*=2*M_PI;
      eik_x[count + 1 * numberOfAtoms].real = std::cos(s.x); eik_x[count + 1 * numberOfAtoms].imag = std::sin(s.x);
      eik_y[count + 1 * numberOfAtoms].real = std::cos(s.y); eik_y[count + 1 * numberOfAtoms].imag = std::sin(s.y);
      eik_z[count + 1 * numberOfAtoms].real = std::cos(s.z); eik_z[count + 1 * numberOfAtoms].imag = std::sin(s.z);
      count++;
    }
  }
  printf("Ewald Prep: Generated Eikxyz for %zu atoms, there are %zu Atoms\n", count, numberOfAtoms);
  // Calculate remaining positive kx, ky and kz by recurrence
  for(unsigned int kx = 2; kx <= kx_max; ++kx)
  {
    for(unsigned int i = 0; i != numberOfAtoms; ++i)
    {
      eik_x[i + kx * numberOfAtoms] = multiply(eik_x[i + (kx - 1) * numberOfAtoms], eik_x[i + 1 * numberOfAtoms]);
    }
  }
  for(unsigned int ky = 2; ky <= ky_max; ++ky)
  {
    for(unsigned int i = 0; i != numberOfAtoms; ++i)
    {
      eik_y[i + ky * numberOfAtoms] = multiply(eik_y[i + (ky - 1) * numberOfAtoms], eik_y[i + 1 * numberOfAtoms]);
    }
  }
  for(unsigned int kz = 2; kz <= kz_max; ++kz)
  {
    for(unsigned int i = 0; i != numberOfAtoms; ++i)
    {
      eik_z[i + kz * numberOfAtoms] = multiply(eik_z[i + (kz - 1) * numberOfAtoms], eik_z[i + 1 * numberOfAtoms]);
    }
  }
  unsigned int nvec = 0;
  //for debugging
  unsigned int kxcount = 0; unsigned int kycount = 0; unsigned int kzcount = 0; unsigned int kzinactive = 0;
  for(std::make_signed_t<std::size_t> kx = 0; kx <= kx_max; ++kx)
  {
    double3 kvec_x = ax * 2.0 * M_PI * static_cast<double>(kx);
    // Only positive kx are used, the negative kx are taken into account by the factor of two
    double factor = (kx == 0) ? (1.0 * prefactor) : (2.0 * prefactor);
    
    for(std::make_signed_t<std::size_t> ky = -ky_max; ky <= ky_max; ++ky)
    {
      double3 kvec_y = ay * 2.0 * M_PI * static_cast<double>(ky);
      // Precompute and store eik_x * eik_y outside the kz-loop
      for(unsigned int i = 0; i != numberOfAtoms; ++i)
      {
        Complex eiky_temp = eik_y[i + numberOfAtoms * static_cast<unsigned int>(std::abs(ky))];
        eiky_temp.imag = ky>=0 ? eiky_temp.imag : -eiky_temp.imag;
        eik_xy[i] = multiply(eik_x[i + numberOfAtoms * static_cast<unsigned int>(kx)], eiky_temp);
      }

      for(std::make_signed_t<std::size_t> kz = -kz_max; kz <= kz_max; ++kz)
      {
        // Ommit kvec==0
        unsigned int ksqr = kx * kx + ky * ky + kz * kz;
        Complex Adsorbateck; Adsorbateck.real = 0.0; Adsorbateck.imag = 0.0;
        Complex Frameworkck; Frameworkck.real = 0.0; Frameworkck.imag = 0.0;
        if((ksqr != 0) && (static_cast<double>(ksqr) < recip_cutoff))
        {
          double3 kvec_z = az * 2.0 * M_PI * static_cast<double>(kz);
          //Complex Adsorbateck(0.0, 0.0);
          count=0;
          for(unsigned int comp=0; comp<Host_system.pos.size(); comp++)
          {
            for(unsigned int posi=0; posi<Host_system.pos[comp].size(); posi++)
            {
              Complex eikz_temp = eik_z[count + numberOfAtoms * static_cast<unsigned int>(std::abs(kz))];
              eikz_temp.imag = kz>=0 ? eikz_temp.imag : -eikz_temp.imag;
              double charge  = Host_system.charge[comp][posi];
              double scaling = 1.0;
              Complex eik_xy_temp = multiply(eik_xy[count], eikz_temp);
              Adsorbateck.real += scaling * charge * eik_xy_temp.real;
              Adsorbateck.imag += scaling * charge * eik_xy_temp.imag;
              if(comp < NFrameworks) 
              {
                Frameworkck.real += scaling * charge * eik_xy_temp.real; 
                Frameworkck.imag += scaling * charge * eik_xy_temp.imag;
              }
              /*
              if(nvec == 10)
              {
                printf("EWALD_TOTAL nvec %zu, Atom %zu %zu, Framework_ck: %.5f %.5f\n", nvec, comp, posi, Frameworkck.real, Frameworkck.imag);
              }
              */
              count++;
            }
          }
          //printf("Adsorbateck_real: %.5f, Adsorbateck_imag: %.5f ", Adsorbateck.real, Adsorbateck.imag);
          double3 tempkvec = kvec_x + kvec_y + kvec_z;
          double  rksq = dot(tempkvec, tempkvec);
          double  temp = factor * std::exp((-0.25 / alpha_squared) * rksq) / rksq;
          //if(NumberOfFrameworks > 0 && ExcludeHostGuestEwald)
          //  Adsorbateck -= Frameworkck;
          double tempsum = 0.0;
          double tempFramework = 0.0; double tempFrameworkGuest = 0.0;

          //if(Host_system.pos.size() > 0) 
          Adsorbateck.real -= Frameworkck.real; Adsorbateck.imag -= Frameworkck.imag;
          tempsum            = temp * (Adsorbateck.real * Adsorbateck.real + Adsorbateck.imag * Adsorbateck.imag); //printf("tempsum: %.5f\n", tempsum);
          tempFramework      = temp * (Frameworkck.real * Frameworkck.real + Frameworkck.imag * Frameworkck.imag);
          tempFrameworkGuest = temp * (Frameworkck.real * Adsorbateck.real + Frameworkck.imag * Adsorbateck.imag) * 2.0;
          GGEwaldE += tempsum;
          HHEwaldE += tempFramework;
          HGEwaldE += tempFrameworkGuest;
          /*
          if(nvec == 10)
          {
            printf("tempkvec: %.5f, %.5f, %.5f, rksq: %.5f\n", tempkvec.x, tempkvec.y, tempkvec.z, rksq); 
            printf("factor: %.5f, alpha_squared: %.5f\n", factor, alpha_squared);
            printf("nvec: %zu, tempsum: %.5f, temp: %.5f, Framework_ck: %.5f %.5f\n", nvec, tempsum, temp, Frameworkck.real, Frameworkck.imag);
          }
          */
          //AdsorbateEik[nvec] = Adsorbateck;
          //++nvec;
          kzcount++;
        }
        FrameworkEik[nvec] = Frameworkck;
        AdsorbateEik[nvec] = Adsorbateck;
        /*
        if(Box.ExcludeHostGuestEwald) 
        {
          AdsorbateEik[nvec] -= FrameworkEik[nvec]; //exclude Framework contribution in Eik, this will also exclude it on the GPU and kernel functions
        }
        */
        ++nvec;
        kzinactive++;
      }
      kycount++;
    }
    kxcount++;
  }
  printf("Host_system.pos.size(): %zu, Guest-Guest Fourier: %.5f, Host-Host Fourier: %.5f, Framework-Guest Fourier: %.5f\n", Host_system.pos.size(), GGEwaldE, HHEwaldE, HGEwaldE);

  GGEwaldE += HHEwaldE;

  //if(Box.ExcludeHostGuestEwald) E.GGEwaldE += E.HHEwaldE;
  
  // Subtract self-energy
  double prefactor_self = Host_system.Prefactor * Host_system.Alpha / std::sqrt(M_PI);
  count=0;
  for(unsigned int comp=0; comp<Host_system.pos.size(); comp++)
  {
    double SelfE = 0.0;
    for(unsigned int posi=0; posi<Host_system.pos[comp].size(); posi++)
    {
      double charge  = Host_system.charge[comp][posi];
      double scaling = 1.0;//Host_system.scaleCoul[posi];
      GGEwaldE -= prefactor_self * scaling * charge * scaling * charge;
      SelfE    += prefactor_self * scaling * charge * scaling * charge;
      if(comp < NFrameworks) HHEwaldE -= prefactor_self * scaling * charge * scaling * charge;
    }
    printf("Component: %zu, SelfAtomE: %.5f\n", comp, SelfE);
  }

  // Subtract exclusion-energy, Zhao's note: taking out the pairs of energies that belong to the same molecule
  unsigned int j_count = 0;
  for(unsigned int comp = 0; comp != Host_system.pos.size(); ++comp)
  {
    double exclusionE = 0.0;  
    //printf("Exclusion on component %zu, size: %zu\n", l, Host_System[l].size);
    if(Host_system.pos[comp].size() != 0)
    {
      unsigned int TotalMols = Host_system.pos[comp].size() / Host_system.Template_pos[comp].size();
      //loop over molecules//
      for(unsigned int mol = 0; mol != TotalMols; mol++)
      {
        unsigned int AtomID = mol * Host_system.Template_pos[comp].size();
        //Loop over the atoms in that molecule//
        for(unsigned int i = AtomID; i != AtomID + Host_system.Template_pos[comp].size() - 1; i++)
        {
          double  factorA = 1.0/*Host_system[l].scaleCoul[i]*/ * Host_system.charge[comp][i];
          double3 posA    = Host_system.pos[comp][i];
          for(unsigned int j = i + 1; j != AtomID + Host_system.Template_pos[comp].size(); j++)
          {
            double  factorB = 1.0/*Host_system.scaleCoul[j]*/ * Host_system.charge[comp][j];
            double3 posB    = Host_system.pos[comp][j];

            double3 posvec = posA - posB;
            bool Cubic = true;
            PBC(posvec, Host_system.Cell.data(), Host_system.InverseCell.data(), Cubic);
            double rr_dot = dot(posvec, posvec);
            double r = std::sqrt(rr_dot);

            GGEwaldE      -= Host_system.Prefactor * factorA * factorB * std::erf(Host_system.Alpha * r) / r;
            exclusionE    -= Host_system.Prefactor * factorA * factorB * std::erf(Host_system.Alpha * r) / r;
            if(comp < NFrameworks) HHEwaldE -= Host_system.Prefactor * factorA * factorB * std::erf(Host_system.Alpha * r) / r;
            j_count++;
          }
        }
      }
    }
    printf("Component: %zu, Intra-Molecular ExclusionE: %.5f\n", comp, exclusionE);
  }
  GGEwaldE -= HHEwaldE;

  printf("EXCLUSION TERMS ADDED. Host_system.pos.size(): %zu, Guest-Guest Fourier: %.5f, Host-Host Fourier: %.5f, Framework-Guest Fourier: %.5f\n", Host_system.pos.size(), GGEwaldE, HHEwaldE, HGEwaldE);
  //SystemComponents.FrameworkEwald = E.HHEwaldE;
  
  /*
  if(Box.ExcludeHostGuestEwald)
    E -= E.HHEwaldE;
  */
  //Record the values for the Ewald Vectors//
//  for(unsigned int i = 0; i < eik_xy.size(); i++)
    //Host_system.eik_xy       = eik_xy;
//  for(unsigned int i = 0; i < eik_x.size(); i++)
    Host_system.eik_x        = eik_x;
//  for(unsigned int i = 0; i < eik_y.size(); i++)
    Host_system.eik_y        = eik_y;
//  for(unsigned int i = 0; i < eik_z.size(); i++)
    Host_system.eik_z        = eik_z;
//  for(unsigned int i = 0; i < AdsorbateEik.size(); i++)
    Host_system.AdsorbateEik = AdsorbateEik;

    Host_system.FrameworkEik = FrameworkEik;
    //IF RUN ON CPU, check tempEik vs. AdsorbateEik//
    /*
    if(SystemComponents.tempEik.size() > 0)
    {
      for(unsigned int i = 0; i < AdsorbateEik.size(); i++)
      {
        if((SystemComponents.AdsorbateEik[i].real != SystemComponents.tempEik[i].real) || (SystemComponents.AdsorbateEik[i].imag != SystemComponents.tempEik[i].imag))
        {
          printf("element %zu: stored: %.15f %.15f, updated: %.15f %.15f\n", i, AdsorbateEik[i].real, AdsorbateEik[i].imag, SystemComponents.tempEik[i].real, SystemComponents.tempEik[i].imag);
        }
      }
    }
    */
  Host_system.Energy_Current.z = GGEwaldE + HHEwaldE + HGEwaldE;
}

void Calculate_Intra_Molecule_Exclusion(host_atom& Host_system, unsigned int comp)
{
  double E = 0.0; bool Cubic = true;
  unsigned int Molsize = Host_system.Template_pos[comp].size();
  for(unsigned int i = 0; i != Molsize - 1; i++)
  {
    double  factorA = Host_system.Template_Charge[comp][i];
    double3 posA = Host_system.Template_pos[comp][i];
    for(unsigned int j = i + 1; j != Molsize; j++)
    {
      double  factorB = Host_system.Template_Charge[comp][j];
      double3 posB    = Host_system.Template_pos[comp][j];

      double3 posvec = posA - posB;
      PBC(posvec, Host_system.Cell.data(), Host_system.InverseCell.data(), Cubic);
      double rr_dot = dot(posvec, posvec);
      double r = std::sqrt(rr_dot);

      E += Host_system.Prefactor * factorA * factorB * std::erf(Host_system.Alpha * r) / r;
    }
  }
  printf("Component 0, Intra Exclusion Energy: %.5f\n", E);
  Host_system.ExclusionIntra = E;
}

void Calculate_Self_Exclusion(host_atom& Host_system, unsigned int comp)
{
  double E = 0.0; double prefactor_self = Host_system.Prefactor * Host_system.Alpha / std::sqrt(M_PI);
  //if() return 0.0;
  unsigned int Molsize = Host_system.Template_pos[comp].size();
  for(unsigned int i=0; i<Molsize; i++)
  {
    double charge = Host_system.Template_Charge[comp][i];
    //double scaling = System[SelectedComponent].scaleCoul[i];
    E += prefactor_self * charge * /* scaling **/ charge;
  }
  printf("Component 0, Atom Self Exclusion Energy: %.5f\n", E);
  Host_system.ExclusionAtom = E;
}
/*
void Check_WaveVector_CPUGPU(Boxsize& Box, Components& SystemComponents)
{
  printf(" ****** CHECKING WaveVectors Stored on CPU vs. GPU ****** \n");
  unsigned int numberOfWaveVectors = (Box.kmax.x + 1) * (2 * Box.kmax.y + 1) * (2 * Box.kmax.z + 1);
  Complex GPUWV[numberOfWaveVectors];
  cudaMemcpy(GPUWV, Box.AdsorbateEik, numberOfWaveVectors * sizeof(Complex), cudaMemcpyDeviceToHost);
  unsigned int numWVCPU            = SystemComponents.AdsorbateEik.size();
  if(numberOfWaveVectors != numWVCPU) printf("ERROR: Number of CPU WaveVectors does NOT EQUAL to the GPU one!!!");
  unsigned int counter = 0;
  for(unsigned int i = 0; i < numberOfWaveVectors; i++)
  {
    double diff_real = abs(SystemComponents.AdsorbateEik[i].real - GPUWV[i].real);
    double diff_imag = abs(SystemComponents.AdsorbateEik[i].imag - GPUWV[i].imag);
    if(i < 10)
      printf("Wave Vector %zu, CPU: %.5f %.5f, GPU: %.5f %.5f\n", i, SystemComponents.AdsorbateEik[i].real, SystemComponents.AdsorbateEik[i].imag, GPUWV[i].real, GPUWV[i].imag);
    if(diff_real > 1e-10 || diff_imag > 1e-10)
    {
      counter++;
      if(counter < 10) printf("There is a difference in GPU/CPU WaveVector at position %zu: CPU: %.5f %.5f, GPU: %.5f %.5f\n", i, SystemComponents.AdsorbateEik[i].real, SystemComponents.AdsorbateEik[i].imag, GPUWV[i].real, GPUWV[i].imag);
    }
  }
  if(counter >= 10) printf("More than 10 WaveVectors mismatch.\n");
  //Also check Framework Eik vectors//
  printf(" ****** CHECKING Framework WaveVectors Stored on CPU ****** \n");
  for(unsigned int i = 0; i < numberOfWaveVectors; i++)
  {
    if(i < 10) printf("Framework Wave Vector %zu, real: %.5f imag: %.5f\n", i, SystemComponents.FrameworkEik[i].real, SystemComponents.FrameworkEik[i].imag);
  }
}
*/
void Calculate_Exclusion_Energy_Rigid(host_atom& Host_system)
{
  bool rigid = true;
  for(unsigned int i = 0; i < 1/*Total_Components*/; i++)
  {
    if(rigid) //Only Calculate this when the component is rigid//
    {
      Calculate_Intra_Molecule_Exclusion(Host_system, 1);
      Calculate_Self_Exclusion(Host_system, 1);
    }
    printf("DEBUG: comp: %zu, IntraE: %.5f, SelfE: %.5f\n", i, Host_system.ExclusionIntra, Host_system.ExclusionAtom);
  }

}
