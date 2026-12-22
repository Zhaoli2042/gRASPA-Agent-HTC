// SPDX-License-Identifier: LicenseRef-MITNC-1.0

#include <stdio.h>
#include <math.h>
#include <cstdlib>
#include <array>
#include <omp.h>

#include <complex>

#include <unistd.h>
#include <limits.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <numeric>

#include <algorithm> //for remove_if

#include <iostream>

#include <float.h>
#define M_PI           3.14159265358979323846
#include "maths.cuh"

enum MoveTypes {TRANSLATION = 0, ROTATION, INSERTION, DELETION};
struct Complex
{
  double real;
  double imag;
};

struct Units
{
  double MassUnit          = {1.6605402e-27};
  double TimeUnit          = {1e-12};
  double LengthUnit        = {1e-10};
  double energy_to_kelvin  = {1.2027242847};
  double BoltzmannConstant = {1.38e-23};
};

double Get_Uniform_Random()
{
  return static_cast<double>(std::rand()) / RAND_MAX;
}

inline std::vector<std::string> split(const std::string txt, char ch)
{
    size_t pos = txt.find(ch);
    size_t initialPos = 0;
    std::vector<std::string> strs{};

    // Decompose statement
    while (pos != std::string::npos) {

        std::string s = txt.substr(initialPos, pos - initialPos);
        if (!s.empty())
        {
            strs.push_back(s);
        }
        initialPos = pos + 1;

        pos = txt.find(ch, initialPos);
    }

    // Add the last one
    std::string s = txt.substr(initialPos, std::min(pos, txt.size()) - initialPos + 1);
    if (!s.empty())
    {
        strs.push_back(s);
    }

    return strs;
}

//Zhao's note: DO NOT MIX TAB AND SPACE!!!
void Split_Tab_Space(std::vector<std::string>& termsScannedLined, std::string& str)
{
  if (str.find("\t", 0) != std::string::npos) //if the delimiter is tab
  {
    termsScannedLined = split(str, '\t');
  }
  else
  {
    termsScannedLined = split(str, ' ');
  }
}

struct PseudoAtomDefinitions //Always a host struct, never on the device
{
  std::vector<std::string> Name;
  std::vector<std::string> Symbol;
  std::vector<unsigned int> SymbolIndex; //It has the size of the number of pseudo atoms, it tells the ID of the symbol for the pseudo-atoms, e.g., CO2->C->2
  std::vector<double> oxidation;
  std::vector<double> mass;
  std::vector<double> charge;
  std::vector<double> polar; //polarizability
  std::vector<bool>Exist; //Zhao's note: whether the symbol exists in the system (Framework + Adsorbate)
  std::vector<int>NewMappingExistAtom; //The new type (int) for the existing pseudo-atoms (for example, 2 (old) -> 0 (new))
  unsigned int MatchSymbolTypeFromSymbolName(std::string& SymbolName)
  {
    unsigned int SymbolIdx = 0;
    for(unsigned int i = 0; i < Symbol.size(); i++)
    {
      if(SymbolName == Symbol[i])
      {
        SymbolIdx = i; break;
      }
    }
    return SymbolIdx;
  }
  unsigned int GetSymbolIdxFromPseudoAtomTypeIdx(unsigned int Type)
  {
    return SymbolIndex[Type];
  }
};

struct Simulation_Set
{
  std::string FrameworkDir;
  std::string Framework;
  std::string Adsorbate;
  double Temperature;
  double Pressure;
};

struct Inputs
{
  unsigned int NumberOfInitializationCycles = 0;
  unsigned int NumberOfEquilibrationCycles  = 0;
  unsigned int NumberOfProductionCycles     = 0;

  unsigned int NumberOfSimulations = 1;

  unsigned int StepInterval = 5000;
  unsigned int NThread = 128;

  unsigned int N_Temperature = 1;
  unsigned int N_Pressure    = 1;
  unsigned int N_Framework   = 1; // Start from the top of the list //
  // Zhao's note: maybe in the future, we can do Multiple adsorbates? //
  //unsigned int N_Adsorbates= 1;

  double Temperature_start;
  double Temperature_end;
  double Pressure_start;
  double Pressure_end;
  
  unsigned int Framework_start;
  unsigned int Framework_end; 
  std::string FrameworkDir="";
  std::vector<std::string> FrameworkList;
  std::vector<std::string> AdsorbateList;
  std::vector<double> PressureList;
  std::vector<double> TemperatureList;

  std::vector<Simulation_Set>EnumeratedList;

  bool UsePregeneratedConfigurations = false;
  bool UsePregeneratedConfigurationsForTranslation = false;
};

struct host_atom
{
  //Inputs Simulation_Input;
  std::string Framework;
  std::string Adsorbate;
  double pressure;
  double temperature;
  //Framework + Adsorbate//
  std::vector<std::vector<double3>>Template_pos;
  std::vector<std::vector<double>>Template_Charge;
  std::vector<std::vector<int>>Template_Type;
  
  std::vector<std::vector<double3>>pos;
  std::vector<std::vector<double>>charge;
  std::vector<std::vector<unsigned int>>MolID;
  std::vector<std::vector<int>>Type;

  std::vector<double3>ForceField;
  std::vector<double>Cell;
  std::vector<double>InverseCell;

  std::vector<double>Tc;
  std::vector<double>Pc;
  std::vector<double>Accentric;

  std::vector<double2>MolAverage;
  PseudoAtomDefinitions PseudoAtom;

  double Volume;

  double CutoffVDWSq = 12.8*12.8;
  double CutoffCoulombSq = 144.0;
  bool   AutomaticUnitCell = false;
  //Ewald Related//
  double Prefactor;
  double tol1;
  double Alpha;
  double ReciprocalCutOff;
  int3   kmax;
  double ExclusionIntra = 0.0;
  double ExclusionAtom  = 0.0;

  double FrameworkEwald = 0.0;
 
  // Before & After the simulation //
  // x: short-range vdw, y: short-range Coulomb, z: long-range (electrostatic) //
  double3 Energy_Before; 
  double3 Energy_Current;
 
  std::vector<Complex> eik_x;
  std::vector<Complex> eik_y;
  std::vector<Complex> eik_z;
  std::vector<Complex> AdsorbateEik;
  std::vector<Complex> FrameworkEik;
  std::vector<Complex> tempEik; 
};

struct share_atom
{
  double3 pos;
  double  charge;
  unsigned int  MolID;
  int     Type;
};

struct device_atom
{
  double3* pos;
  double*  charge;
  unsigned int*  MolID;
  int*     Type;

  //Pregenerate configurations of rigid adsorbates//
  bool     PreConfig; 
  bool     PreConfigTranslation;
  unsigned int SelectedConfig;
  unsigned int Insertion_NMol;
  unsigned int Canonical_NMol;
  double3* Confpos;
  double*  Confcharge;
  int*     ConfType;
  double*  ConfE;
  bool*    ConfOverlap;

  double*   Erfc_Table;
  unsigned int Erfc_Table_Size;

  double*   HostGuestOld;
  double*   HostGuestNew;

  double*   HostGuestNewMore;

  double3*  RotationMatrix;
  double3*  RotatedDistances;


  unsigned int distsize;

  double3* ForceField; //x: epsilon, y: sigma, z: shift//
  double3* kvec;
  //int3*    k; //index of kx, ky, kz//

  double*  Cell;
  double*  InverseCell;

  unsigned int   Pregenerated_RotMat = 0;
  unsigned int   Offset_RotMat = 0;

  double*  Random;
  unsigned int   RandomSize;
  unsigned int   RandomOffset;

  unsigned int   NFrameworkAtoms;
  unsigned int   NFrameworks;

  unsigned short   Molsize;
  unsigned int   TotalAdsorbateMolecules = 0;
  double   Beta;
  double   Volume;
  double   Pressure;
  double   CutoffVDWSq;
  double   CutoffCoulombSq = 144.0;
  //Ewald  Related//
  double   Prefactor;
  double   tol1;
  double   Alpha;
  double   ReciprocalCutOff;
  int3     kmax;
 
  unsigned int   totalvec;
 
  double   ExclusionIntra;
  double   ExclusionAtom;

  unsigned int   EwaldPerformed = 0;

  Complex* eik_x;
  Complex* eik_y;
  Complex* eik_z;
  Complex* AdsorbateEik;
  Complex* FrameworkEik;
  Complex* tempEik;

  double   OverlapCriteria = 1.0e5;
  double   HugeEnergyForRejection = 1e10;

  unsigned int   FFsize = 1;
  unsigned int   TranslationPerformed = 0;
  unsigned int   TranslationAccepted  = 0;
  unsigned int   RotationPerformed    = 0;
  unsigned int   RotationAccepted     = 0;
  unsigned int   InsertionPerformed   = 0;
  unsigned int   InsertionAccepted    = 0;
  unsigned int   DeletionPerformed    = 0;
  unsigned int   DeletionAccepted     = 0;
  
  double2* MolAverage;
  unsigned int   BlockSize = 1;
  unsigned int   cycle = 0;
  unsigned int   production_steps = 0;
};

#include "VDW_Coulomb.cuh"

#include "read_data.h"

void CPU_Calculate_Total_Energy(host_atom& Host_Atoms)
{
  bool Cubic = false;
  //Methane Molecule//
  double result = 0.0;

  double2 E = {0.0, 0.0};
  double2 HG= {0.0, 0.0};
  double2 GG= {0.0, 0.0};
  const unsigned int FFsize = Host_Atoms.PseudoAtom.Name.size();
  unsigned int old_mol = 0;
  for(unsigned int compi = 0; compi < Host_Atoms.pos.size(); compi++)
  {
    for(unsigned int i = 0; i < Host_Atoms.pos[compi].size(); i++)
    {
      const int TypeA = Host_Atoms.Type[compi][i];
      double3 POS_i = Host_Atoms.pos[compi][i];
      for(unsigned int compj = 0; compj < Host_Atoms.pos.size(); compj++)
      {
        for(unsigned int j = 0; j < Host_Atoms.pos[compj].size(); j++)
        {
          if(Host_Atoms.MolID[compi][i] <= Host_Atoms.MolID[compj][j]) continue;
          if(Host_Atoms.MolID[compi][i] - old_mol > 0) 
          {
            //printf("HG for molecule %zu is: %.5f %.5f (Total %.5f)\n", old_mol, HG.x, HG.y, HG.x + HG.y);
            HG.x = 0.0; HG.y = 0.0;
          }
          old_mol = Host_Atoms.MolID[compi][i];
          double3 POS_j = Host_Atoms.pos[compj][j];
          //printf("New_pos: %.5f %.5f %.5f\n", New[i].pos[k].x, New[i].pos[k].y, New[i].pos[k].z);
          double3 dist = POS_i - POS_j;
          PBC(dist, Host_Atoms.Cell.data(), Host_Atoms.InverseCell.data(), Cubic);
          const double rr_dot = dot(dist, dist);
          if(rr_dot < Host_Atoms.CutoffVDWSq)
          {
            const int TypeB = Host_Atoms.Type[compj][j];
            VDW(Host_Atoms.ForceField[TypeA * FFsize + TypeB], rr_dot, 1.0, result);
            E.x += result;
            if(Host_Atoms.MolID[compi][i] > 0 && Host_Atoms.MolID[compj][j] > 0) GG.x += result;
	    if(Host_Atoms.MolID[compj][j] == 0 && Host_Atoms.MolID[compi][i] > 0) HG.x += result;
          }
          if(rr_dot < Host_Atoms.CutoffCoulombSq)
          {
            double r = sqrt(rr_dot);
            CoulombReal_CPU(Host_Atoms.charge[compi][i], Host_Atoms.charge[compj][j], r, 1.0, result, Host_Atoms.Prefactor, Host_Atoms.Alpha);
            E.y += result;
            if(Host_Atoms.MolID[compi][i] > 0 && Host_Atoms.MolID[compj][j] > 0) GG.y += result;
	    if(Host_Atoms.MolID[compj][j] == 0 && Host_Atoms.MolID[compi][i] > 0) HG.y += result;
          }
        }
      }
    }
  }
  printf("Last Molecule HG: %.5f %.5f (Total %.5f)\n", HG.x, HG.y, HG.x + HG.y);
  printf("Guest-Guest VDW: %.5f, Guest-Guest Coulomb: %.5f\n", GG.x, GG.y);
  Host_Atoms.Energy_Current.x = E.x;
  Host_Atoms.Energy_Current.y = E.y;
}

#include "write_data.h"

#include "Precompute_HostGuest.h"

void Initialize_Host_Atoms(host_atom& Host_system, std::string& FrameworkDir)
{
  unsigned int totalComponents = 2;
  for(unsigned int i = 0; i < totalComponents; i++)
  {
    Host_system.pos.emplace_back();
    Host_system.charge.emplace_back();
    Host_system.Type.emplace_back();
    Host_system.MolID.emplace_back();

    Host_system.Template_pos.emplace_back();
    Host_system.Template_Charge.emplace_back();
    Host_system.Template_Type.emplace_back();
  }
  Host_system.Cell.resize(9); Host_system.InverseCell.resize(9);
  bool UseChargeFromCIF = true;
  CheckFrameworkCIF(Host_system, UseChargeFromCIF, FrameworkDir);

  Host_system.pos[0]    = Host_system.Template_pos[0];
  Host_system.charge[0] = Host_system.Template_Charge[0];
  Host_system.Type[0]   = Host_system.Template_Type[0];

  inverse_matrix(Host_system.Cell, Host_system.InverseCell);
  Host_system.Volume = matrix_determinant(Host_system.Cell.data());

  MoleculeDefinitionParser(Host_system);

  ParseCoulomb(Host_system);

  CPU_Calculate_Total_Energy(Host_system);

  Ewald_Total(Host_system);
  Calculate_Exclusion_Energy_Rigid(Host_system);
  //Eliminate un-used force field and pseudoAtom parameters in the system//
  for(unsigned int i = 0; i < Host_system.PseudoAtom.Exist.size(); i++)
    if(Host_system.PseudoAtom.Exist[i])
      printf("%s exists in the system\n", Host_system.PseudoAtom.Name[i].c_str());

  Eliminate_Unused_PseudoAtoms(Host_system);
}

void Prepare_Temperature_Pressure(Inputs& Simulation_Input)
{
  double temp_diff = Simulation_Input.Temperature_end - Simulation_Input.Temperature_start; 
    if(temp_diff < 0) throw std::runtime_error("Ending Temperature cannot be smaller than the starting one!!!");
  double pres_diff = Simulation_Input.Pressure_end - Simulation_Input.Pressure_start; 
    if(pres_diff < 0) throw std::runtime_error("Ending pressure cannot be smaller than the starting one!!!");
  std::string PressureMode = "Log10";
  if(PressureMode == "Linear")
  {
  Simulation_Input.PressureList    = linspace(Simulation_Input.Pressure_start,    Simulation_Input.Pressure_end,    Simulation_Input.N_Pressure);
  }
  else if(PressureMode == "Log10")
  {
    Simulation_Input.PressureList    = linspace(std::log10(Simulation_Input.Pressure_start), std::log10(Simulation_Input.Pressure_end),    Simulation_Input.N_Pressure);
    for(unsigned int P = 0; P < Simulation_Input.N_Pressure; P++) Simulation_Input.PressureList[P] = pow(10.0, Simulation_Input.PressureList[P]);
  }
  Simulation_Input.TemperatureList = linspace(Simulation_Input.Temperature_start, Simulation_Input.Temperature_end, Simulation_Input.N_Temperature);

  for(unsigned int i = 0; i < Simulation_Input.FrameworkList.size(); i++)
  {
    std::string Framework = Simulation_Input.FrameworkList[i];
    std::string Adsorbate = Simulation_Input.AdsorbateList[0];
    for(unsigned int j = 0; j < Simulation_Input.N_Temperature; j++)
       for(unsigned int k = 0; k < Simulation_Input.N_Pressure; k++)
         Simulation_Input.EnumeratedList.push_back({Simulation_Input.FrameworkDir, Framework, Adsorbate, Simulation_Input.TemperatureList[j], Simulation_Input.PressureList[k]});
  }
}

void CopyHostAtomToDevice(device_atom*& Sims, std::vector<host_atom>& Host_system, Units& Constants, Inputs& Simulation_Input)
{
  //////////////////////////////////////////
  // double2: x: high value, y: low value //
  //////////////////////////////////////////
  //std::vector<double> Temperature(Host_system.size());
  //std::vector<double> Pressure(Host_system.size());
  //double Temperature_Gradient = (Temp.x - Temp.y) / (double) Host_system.size();
  //double Pressure_Gradient    = (Pres.x - Pres.y) / (double) Host_system.size();

  //std::vector<double> Pressure = {1, 10, 100, 1000, 10000, 100000, 1000000, 2e6, 3e6, 5e6, 1e7, 2e7, 5e7, 1e8};
  //double Pressure_log10_Gradient = (log10(Pres.x) - log10(Pres.y)) / (double) Host_system.size();

  for(unsigned int i = 0; i < Host_system.size(); i++)
  {
    unsigned int NAtoms = 0; for(unsigned int comp = 0; comp < Host_system[i].Template_pos.size(); comp++) NAtoms += Host_system[i].Template_pos[comp].size();
    unsigned int extraPos = 2000;
    unsigned int totalsize = extraPos + NAtoms;

    //Copy Framework data//
    Sims[i].NFrameworkAtoms = Host_system[i].Template_pos[0].size(); printf("NFrameworkAtoms = %zu\n", Sims[i].NFrameworkAtoms);
    Sims[i].NFrameworks     = 0; if(Sims[i].NFrameworkAtoms > 0) Sims[i].NFrameworks += 1;

    cudaMalloc(&Sims[i].pos,    totalsize*sizeof(double3)); 
    cudaMalloc(&Sims[i].charge, totalsize*sizeof(double));
    cudaMalloc(&Sims[i].MolID,  totalsize*sizeof(unsigned int)); 
    cudaMalloc(&Sims[i].Type,   totalsize*sizeof(int));

    cudaMalloc(&Sims[i].HostGuestOld, totalsize*sizeof(double));
    cudaMalloc(&Sims[i].HostGuestNew, totalsize*sizeof(double));

    cudaMalloc(&Sims[i].HostGuestNewMore, totalsize * 128 * sizeof(double));

    //Ewald variables//
    cudaMalloc(&Sims[i].eik_x,        (Host_system[i].eik_x.size()/* + Host_system[i].Template_pos.size() * 2*/) * sizeof(Complex));
    cudaMalloc(&Sims[i].eik_y,        (Host_system[i].eik_y.size()/* + Host_system[i].Template_pos.size() * 2*/) * sizeof(Complex));
    cudaMalloc(&Sims[i].eik_z,        (Host_system[i].eik_z.size()/* + Host_system[i].Template_pos.size() * 2*/) * sizeof(Complex));

    printf("size of AdsorbateEik is %zu\n", Host_system[i].AdsorbateEik.size());
    printf("size of Temporary eik_x is %zu\n", (Host_system[i].eik_x.size() + Host_system[i].Template_pos.size() * 2));
   
    cudaMalloc(&Sims[i].AdsorbateEik, Host_system[i].AdsorbateEik.size() * sizeof(Complex)); 
    cudaMalloc(&Sims[i].FrameworkEik, Host_system[i].FrameworkEik.size() * sizeof(Complex));
    cudaMalloc(&Sims[i].tempEik,      Host_system[i].FrameworkEik.size() * sizeof(Complex));
    
    cudaMemcpy(Sims[i].AdsorbateEik,
               Host_system[i].AdsorbateEik.data(),
               Host_system[i].AdsorbateEik.size()*sizeof(Complex), cudaMemcpyHostToDevice);
    cudaMemcpy(Sims[i].FrameworkEik,
               Host_system[i].FrameworkEik.data(),
               Host_system[i].FrameworkEik.size()*sizeof(Complex), cudaMemcpyHostToDevice);

    unsigned int Molsize = Host_system[i].Template_pos[1].size(); printf("Adsorbate Molsize is %zu\n", Molsize);

    if(Sims[i].NFrameworkAtoms > 0) //Copy framework atoms
    {
      cudaMemcpy(Sims[i].pos,
                 Host_system[i].Template_pos[0].data(),
                 Sims[i].NFrameworkAtoms*sizeof(double3), cudaMemcpyHostToDevice);
      cudaMemcpy(Sims[i].Type,
                 Host_system[i].Template_Type[0].data(),
                 Sims[i].NFrameworkAtoms*sizeof(int), cudaMemcpyHostToDevice);

      cudaMemcpy(Sims[i].charge,
                 Host_system[i].Template_Charge[0].data(),
                 Sims[i].NFrameworkAtoms*sizeof(double), cudaMemcpyHostToDevice);

      std::vector<unsigned int>Temp_MolID(Sims[i].NFrameworkAtoms, 0);
      cudaMemcpy(Sims[i].MolID,
                 Temp_MolID.data(),
                 Sims[i].NFrameworkAtoms*sizeof(unsigned int), cudaMemcpyHostToDevice);
    }

    unsigned int NAdsorbateAtoms = Host_system[i].pos[1].size();
    if(NAdsorbateAtoms == 0)//Copy template atoms of adsorbates
    {
      cudaMemcpy(&Sims[i].pos[Sims[i].NFrameworkAtoms],
                 Host_system[i].Template_pos[1].data(),
                 Molsize*sizeof(double3), cudaMemcpyHostToDevice);

      cudaMemcpy(&Sims[i].Type[Sims[i].NFrameworkAtoms],
                 Host_system[i].Template_Type[1].data(),
                 Molsize*sizeof(int), cudaMemcpyHostToDevice);

      cudaMemcpy(&Sims[i].charge[Sims[i].NFrameworkAtoms],
                 Host_system[i].Template_Charge[1].data(),
                 Molsize*sizeof(double), cudaMemcpyHostToDevice);

      //Put framework as the first molecule, the first atom//
      //If there is no framework, then adsorbate starts as the first//
      std::vector<unsigned int>Temp_MolID(Molsize, Sims[i].NFrameworks);
      cudaMemcpy(&Sims[i].MolID[Sims[i].NFrameworkAtoms],
                 Temp_MolID.data(),
                 Molsize*sizeof(unsigned int), cudaMemcpyHostToDevice);
    }
    else
    {
      cudaMemcpy(&Sims[i].pos[Sims[i].NFrameworkAtoms],
                 Host_system[i].pos[1].data(),
                 NAtoms*sizeof(double3), cudaMemcpyHostToDevice);

      cudaMemcpy(&Sims[i].Type[Sims[i].NFrameworkAtoms],
                 Host_system[i].Type[1].data(),
                 NAtoms*sizeof(int), cudaMemcpyHostToDevice);

      cudaMemcpy(&Sims[i].charge[Sims[i].NFrameworkAtoms],
                 Host_system[i].charge[1].data(),
                 NAtoms*sizeof(double), cudaMemcpyHostToDevice);

      //Put framework as the first molecule, the first atom//
      //If there is no framework, then adsorbate starts as the first//
      std::vector<unsigned int>Temp_MolID(Molsize, Sims[i].NFrameworks);
      cudaMemcpy(&Sims[i].MolID[Sims[i].NFrameworkAtoms],
                 Temp_MolID.data(),
                 NAtoms*sizeof(unsigned int), cudaMemcpyHostToDevice); 
    }

    cudaMalloc(&Sims[i].ForceField, Host_system[i].ForceField.size()*sizeof(double3)); 
    cudaMemcpy(Sims[i].ForceField, 
               Host_system[i].ForceField.data(), 
               Host_system[i].ForceField.size()*sizeof(double3), cudaMemcpyHostToDevice);


    cudaMalloc(&Sims[i].Cell,        9*sizeof(double)); cudaMemcpy(Sims[i].Cell, Host_system[i].Cell.data(), 9*sizeof(double), cudaMemcpyHostToDevice);
    cudaMalloc(&Sims[i].InverseCell, 9*sizeof(double)); cudaMemcpy(Sims[i].InverseCell, Host_system[i].InverseCell.data(), 9*sizeof(double), cudaMemcpyHostToDevice);
 
    cudaMalloc(&Sims[i].MolAverage, 5 * sizeof(double2));
    cudaMemcpy(Sims[i].MolAverage, std::vector<double2>(5, {0.0, 0.0}).data(), 5 * sizeof(double2), cudaMemcpyHostToDevice);

    //Process Temperature and Pressure//
    Host_system[i].temperature = Simulation_Input.EnumeratedList[i].Temperature;
    double Beta = 1.0/(Constants.BoltzmannConstant/(Constants.MassUnit*pow(Constants.LengthUnit,2)/pow(Constants.TimeUnit,2))*Simulation_Input.EnumeratedList[i].Temperature);
    double Pressure = Simulation_Input.EnumeratedList[i].Pressure / (Constants.MassUnit/(Constants.LengthUnit*pow(Constants.TimeUnit,2)));

    Sims[i].Molsize = (short) Molsize;
    Sims[i].TotalAdsorbateMolecules = NAdsorbateAtoms / Sims[i].Molsize;
    Sims[i].Beta = Beta;
    Sims[i].Pressure = Host_system[i].pressure = Pressure;

    Sims[i].CutoffVDWSq      = Host_system[i].CutoffVDWSq;
    //Ewald Related//
    Sims[i].CutoffCoulombSq  = Host_system[i].CutoffCoulombSq;
    Sims[i].Prefactor        = Host_system[i].Prefactor;
    Sims[i].tol1             = Host_system[i].tol1;
    Sims[i].Alpha            = Host_system[i].Alpha;
    Sims[i].ReciprocalCutOff = Host_system[i].ReciprocalCutOff;
    Sims[i].kmax             = Host_system[i].kmax;

    cudaMalloc(&Sims[i].kvec, (Sims[i].kmax.x + 1) * (2 * Sims[i].kmax.y + 1) * (2 * Sims[i].kmax.z + 1) * sizeof(double3));
    //cudaMalloc(&Sims[i].k, (Sims[i].kmax.x + 1) * (2 * Sims[i].kmax.y + 1) * (2 * Sims[i].kmax.z + 1) * sizeof(int3));

    //Prepare kvec//
    std::vector<double3> Tempkvec((Sims[i].kmax.x + 1) * (2 * Sims[i].kmax.y + 1) * (2 * Sims[i].kmax.z + 1));
    //std::vector<int3> KK((Sims[i].kmax.x + 1) * (2 * Sims[i].kmax.y + 1) * (2 * Sims[i].kmax.z + 1));

    double3 Inverse_X = {Host_system[i].InverseCell[0], Host_system[i].InverseCell[1], Host_system[i].InverseCell[2]}; Inverse_X *= 2.0 * M_PI;
    double3 Inverse_Y = {Host_system[i].InverseCell[3], Host_system[i].InverseCell[4], Host_system[i].InverseCell[5]}; Inverse_Y *= 2.0 * M_PI;
    double3 Inverse_Z = {Host_system[i].InverseCell[6], Host_system[i].InverseCell[7], Host_system[i].InverseCell[8]}; Inverse_Z *= 2.0 * M_PI;
    for(unsigned int j = 0; j < (Sims[i].kmax.x + 1) * (2 * Sims[i].kmax.y + 1) * (2 * Sims[i].kmax.z + 1); j++) //Loop over k-points in the reciprocal space//
    {
      int kz      = j%(2 * Host_system[i].kmax.z + 1) - Host_system[i].kmax.z;
      int kxy     = j/(2 * Host_system[i].kmax.z + 1);
      int kx      = kxy /(2 * Host_system[i].kmax.y + 1);
      int ky      = kxy %(2 * Host_system[i].kmax.y + 1) - Host_system[i].kmax.y;
      Tempkvec[j] = Inverse_X * kx + Inverse_Y * ky + Inverse_Z * kz;
      //KK[j]       = {kx, ky, kz};
    }
    cudaMemcpy(Sims[i].kvec, 
               Tempkvec.data(), 
               (Sims[i].kmax.x + 1) * (2 * Sims[i].kmax.y + 1) * (2 * Sims[i].kmax.z + 1)*sizeof(double3), cudaMemcpyHostToDevice);

    // Prepare for interpolation for Erfc //
    Sims[i].Erfc_Table_Size = 200001;
    cudaMalloc(&Sims[i].Erfc_Table,   Sims[i].Erfc_Table_Size*sizeof(double));

    std::vector<double> Erfc_Table(Sims[i].Erfc_Table_Size, 0);
    printf("Erfc_Table_Size: %zu\n", Sims[i].Erfc_Table_Size);
    Initialize_Erfc_Interpolation(Erfc_Table, Sims[i].Alpha, sqrt(Host_system[i].CutoffCoulombSq), Sims[i].Erfc_Table_Size);
    cudaMemcpy(Sims[i].Erfc_Table,
               Erfc_Table.data(),
               Erfc_Table.size()*sizeof(double), cudaMemcpyHostToDevice);

    // TEST Interpolation //
    std::vector<double> DistanceSQ = {1.0, 2.3, 4.4, 7.3, 11.5, 25.0, 38.3, 50.12, 75.1, 91.4, 140.1};
    for(size_t asdasd = 0; asdasd < DistanceSQ.size(); asdasd++)
    {
      double Interpolated_Value = 0.0;
      Interpolated_Value = forward_difference_interpolation(DistanceSQ[asdasd]/Sims[i].CutoffCoulombSq, Erfc_Table.data(), Sims[i].Erfc_Table_Size);
      double Double_Value = std::erfc(Sims[i].Alpha*sqrt(DistanceSQ[asdasd]))/sqrt(DistanceSQ[asdasd]);
      double Float_Value = (double) (std::erfc((float) (Sims[i].Alpha*sqrt(DistanceSQ[asdasd]))))/sqrt(DistanceSQ[asdasd]);
      printf("Distance_Squared: %.8f, Interpolated: %.8f, Double Value: %.8f, Float Value: %.8f\n", DistanceSQ[asdasd], Interpolated_Value, Double_Value, Float_Value);
    }
    /**/

    //Try to pregenerate some rotation matrices//
    unsigned int Pregenerate_RotMat = 100;
    Sims[i].Pregenerated_RotMat = Pregenerate_RotMat;

    printf("Molsize: %zu\n", Molsize);
    double3* RotMat; RotMat = (double3*) malloc(Pregenerate_RotMat * 3 * sizeof(double3));

    //Pre compute the distances from the pregenerate rotation matrices//
    double3* template_dist; template_dist = (double3*) malloc(Molsize * sizeof(double3));
    for(unsigned int atom = 0; atom < Molsize; atom++)
    {
      //if(atom == 0) {template_dist = {0.0, 0.0, 0.0}; continue;}
      template_dist[atom] = Host_system[i].Template_pos[1][atom] - Host_system[i].Template_pos[1][0];
      //printf("Template dist for atom %zu is %.5f\n", atom, template_dist[atom]);
    }
    
    std::vector<double3> ComputedVectors;//(Pregenerate_RotMat * Host_system[i].Template_pos[1].size() - 1);
    for(unsigned int x = 0; x < Pregenerate_RotMat; x++)
    {
      double3 RAN = {Get_Uniform_Random(), Get_Uniform_Random(), Get_Uniform_Random()};
      //Generate_RotMat_From_Quat(RAN, RotMat, 3*x);
      double3 r0, r1, r2;
      Generate_RotMat_From_Quat_three(RAN, r0, r1, r2);
      //Do rotations from the template!!!//
      for(unsigned int atom = 0; atom < Molsize; atom++)
      {
        double3 dist = template_dist[atom];
        Rotate_Quaternions(dist, r0, r1, r2);
        ComputedVectors.push_back(dist);
        //printf("x: %zu, atom: %zu, dist: %.5f %.5f %.5f\n", x, atom, dist.x, dist.y, dist.z);
      }
    }

    printf("ComputedVectors.size is %zu, Pregenerate_RotMat * (Host_system[i].Template_pos[1].size()): %zu\n", ComputedVectors.size(), Pregenerate_RotMat * (Host_system[i].Template_pos[1].size()));

    cudaMalloc(&Sims[i].RotationMatrix, Pregenerate_RotMat * 3 * sizeof(double3));
    cudaMemcpy(Sims[i].RotationMatrix, RotMat, Pregenerate_RotMat * 3 * sizeof(double3), cudaMemcpyHostToDevice);

    cudaMalloc(&Sims[i].RotatedDistances, Pregenerate_RotMat * (Molsize) * sizeof(double3));

    cudaMemcpy(Sims[i].RotatedDistances,  ComputedVectors.data(), ComputedVectors.size() * sizeof(double3), cudaMemcpyHostToDevice);

    Sims[i].distsize = Pregenerate_RotMat * Molsize;

    Sims[i].ExclusionIntra   = Host_system[i].ExclusionIntra;
    Sims[i].ExclusionAtom    = Host_system[i].ExclusionAtom;

    Sims[i].Volume = Host_system[i].Volume;
    Sims[i].BlockSize= Simulation_Input.NumberOfProductionCycles / 5; if(Sims[i].BlockSize == 0) Sims[i].BlockSize = 1;

    Sims[i].FFsize   = Host_system[i].PseudoAtom.Name.size();
    if(i % 1000 == 0) 
    {
      printf("Done Processing System %zu\n", i);
      printf("Beta %.5f, Pressure %.5f, Volume %.5f\n", Sims[i].Beta, Sims[i].Pressure, Sims[i].Volume);
      printf("5 blocks, BlockSize: %zu\n", Sims[i].BlockSize);
    }
  }
}

void Rezero_statistics(device_atom*& Sims, unsigned int Nsystem)
{
  for(unsigned int i = 0; i < Nsystem; i++)
  {
    cudaMemcpy(Sims[i].MolAverage, std::vector<double2>(5, {0.0, 0.0}).data(), 5 * sizeof(double2), cudaMemcpyHostToDevice);
    Sims[i].cycle = 0;
  } 
}

void Prepare_Device_Random(device_atom* Sims, unsigned int Nsystem)
{
  unsigned int RandomSize = 200000;
  std::vector<double> Host_Random(RandomSize);
  for(unsigned int system = 0; system < Nsystem; system++)
  {
    for(unsigned int i = 0; i < RandomSize; i++) Host_Random[i] = Get_Uniform_Random();
    Sims[system].RandomSize = RandomSize;
    cudaMalloc(&Sims[system].Random, RandomSize * sizeof(double));
    cudaMemcpy(Sims[system].Random, Host_Random.data(), RandomSize * sizeof(double), cudaMemcpyHostToDevice);
  }
}


// Design Philosophy: Number of simulations should depend on number of temperature, number of pressure, and number of frameworks //
// For example, we have 10 MOFs, we conduct GCMC at 2 pressure points and 3 temperatures, we will do 10*2*3=60 simulations //
int main(void)
{
  std::srand(0);

  double Program_start = omp_get_wtime();
  Units Constants;

  host_atom TempSystem;   std::vector<host_atom>Host_system;

  Inputs Simulation_Input;

  ProcessInputFile(Simulation_Input);

  std::cout << "Processed Framework List Contains: \n";
  for(size_t i = 0; i < Simulation_Input.FrameworkList.size(); i++)
    std::cout << Simulation_Input.FrameworkList[i];

  //throw std::runtime_error("JUST BREAK!");
  //Process ForceField and PseudoAtoms
  printf("WARNING!!! Used Single Precision for erfc function for short-range Coulombic Interaction! It is Fast, but less accurate...\n");
  ForceFieldParser(TempSystem);
  PseudoAtomParser(TempSystem);

  Prepare_Temperature_Pressure(Simulation_Input);

  //for(unsigned int i = 0; i < Simulation_Input.NumberOfSimulations; i++)
  printf("*** Running %zu Simulations: \n", Simulation_Input.NumberOfSimulations);
  printf("*** %zu Frameworks\n", Simulation_Input.FrameworkList.size());
  for(unsigned int i = 0; i < Simulation_Input.FrameworkList.size(); i++)
    std::cout << Simulation_Input.FrameworkList[i] << '\n';
  printf("*** %zu Pressure points\n", Simulation_Input.N_Pressure);
  for(unsigned int i = 0; i < Simulation_Input.PressureList.size(); i++)
    std::cout << Simulation_Input.PressureList[i] << '\n';
  printf("*** %zu Temperature points\n", Simulation_Input.N_Temperature);
  for(unsigned int i = 0; i < Simulation_Input.TemperatureList.size(); i++)
    std::cout << Simulation_Input.TemperatureList[i] << '\n';

  for(unsigned int i = 0; i < Simulation_Input.EnumeratedList.size(); i++)
    std::cout << i << " " << Simulation_Input.EnumeratedList[i].Framework << " " << Simulation_Input.EnumeratedList[i].Adsorbate << " " << Simulation_Input.EnumeratedList[i].Temperature << " " << Simulation_Input.EnumeratedList[i].Pressure << "\n";

  Simulation_Input.NumberOfSimulations = Simulation_Input.EnumeratedList.size();

  for(unsigned int i = 0; i < Simulation_Input.NumberOfSimulations; i++)
  {
    //printf("Processing simulation %zu\n", i);
    Host_system.push_back(TempSystem);
    Host_system[i].Framework = Simulation_Input.EnumeratedList[i].Framework;
    Host_system[i].Adsorbate = Simulation_Input.EnumeratedList[i].Adsorbate;
    Initialize_Host_Atoms(Host_system[i], Simulation_Input.EnumeratedList[i].FrameworkDir);
  }
  device_atom* Sims; cudaMallocManaged(&Sims, Simulation_Input.NumberOfSimulations*sizeof(device_atom));
  CopyHostAtomToDevice(Sims, Host_system, Constants, Simulation_Input);

  //Zhao's note: simulation mode, implement later?
  //std::string Begin = "Begin";

  //WriteEwaldVectorFramework(Host_system[selectedSystem], selectedSystem, Begin);
  //WriteEwaldVectorAdsorbate(Host_system[selectedSystem], selectedSystem, Begin);

  //Random number on the device//
  Prepare_Device_Random(Sims, Simulation_Input.NumberOfSimulations);
  printf("Done with Random Number on device\n");
  //Initialize New (temporary locations)
  //device_atom* device_New;
  //Initialize_New(device_New, Simulation_Input.NumberOfSimulations);

  //One block, one sim//
  
  unsigned int NBlock = Simulation_Input.NumberOfSimulations;
  unsigned int NThread= Simulation_Input.NThread;
  double* E; E = (double*)  malloc(Simulation_Input.NumberOfSimulations * sizeof(double));
  for(unsigned int i = 0; i < Simulation_Input.NumberOfSimulations; i++) E[i] = 0.0;
  double* device_E; cudaMallocHost(&device_E, Simulation_Input.NumberOfSimulations* sizeof(double));
  cudaMemcpy(device_E, E, Simulation_Input.NumberOfSimulations * sizeof(double), cudaMemcpyHostToDevice);

  for(unsigned int i = 0; i < Simulation_Input.NumberOfSimulations; i++) 
  {
    Sims[i].PreConfig = Simulation_Input.UsePregeneratedConfigurations;
    //Sims[i].PreConfigTranslation = Simulation_Input.UsePregeneratedConfigurationsForTranslation;
  }
  if(Simulation_Input.UsePregeneratedConfigurations)
    Prepare_ADS_Config(Host_system, Sims, Simulation_Input.NumberOfProductionCycles);
  //Calculate system energy for the selected system//
  
  double Program_before_GPU = omp_get_wtime() - Program_start;
  unsigned int Ncycle_block = Simulation_Input.NumberOfProductionCycles / Simulation_Input.StepInterval;
  if(Ncycle_block == 0) Ncycle_block ++;

  ///////////////////////
  // ACTUAL SIMULATION //
  ///////////////////////
  //This is sort-of mimicking the Initialization/Equilibration/Production steps in RASPA by doing this cycle_block thing//
  for(unsigned int i = 0; i < Ncycle_block; i++)
  {
    unsigned int runcycle = Simulation_Input.StepInterval;
    if(runcycle > Simulation_Input.NumberOfProductionCycles) runcycle = Simulation_Input.NumberOfProductionCycles;
    //Re-initialize the MolAverages once a new mode (cycle_block) starts//
    for(unsigned int j = 0; j < Simulation_Input.NumberOfSimulations; j++)
    {
      cudaMemcpy(Sims[j].MolAverage, std::vector<double2>(5, {0.0, 0.0}).data(), 5 * sizeof(double2), cudaMemcpyHostToDevice);
      Sims[j].BlockSize = runcycle / 5; if(Sims[j].BlockSize == 0) Sims[j].BlockSize = 1;
      printf("runcycle: %zu\n", Sims[j].BlockSize);
      //if(i == Ncycle_block - 1) Sims[j].PreConfig = false; //Turn it off when doing sampling?
    }
    /*
    if(i != 0)
      if(Simulation_Input.UsePregeneratedConfigurations)
        Prepare_ADS_Config(Host_system, Sims, Simulation_Input.NumberOfProductionCycles);
    */
    SwapMove<<<NBlock, NThread>>>(Sims, device_E, runcycle);
  }
  cudaMemcpy(E, device_E, Simulation_Input.NumberOfSimulations * sizeof(double), cudaMemcpyDeviceToHost);

  double GPU_end   = omp_get_wtime();
  Process_Output(Sims, Host_system, Constants, E);
  
  double Program_end   = omp_get_wtime() - GPU_end;
  double Program_total = omp_get_wtime() - Program_start;
  printf("CPU Prep time = %.5f, CPU end time = %.5f\n, Program total = %.5f\n", Program_before_GPU, Program_end, Program_total);
  printf("GPU Took %.5f secs\n", Program_total - Program_before_GPU - Program_end);
}
