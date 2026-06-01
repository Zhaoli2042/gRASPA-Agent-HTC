static inline void WriteBox_LAMMPS(host_atom& Host_system, std::ofstream& textrestartFile, std::vector<std::string> AtomNames)
{
  unsigned int NumberOfAtoms = 0;
  for(unsigned int i = 0; i < Host_system.pos.size(); i++)
    NumberOfAtoms += Host_system.pos[i].size();
  textrestartFile << "# LAMMPS data file written by WriteLammpsdata function in RASPA(written by Zhao Li)" << '\n';
  textrestartFile << NumberOfAtoms << " atoms" << '\n';
  textrestartFile << 0 << " bonds" << '\n';
  textrestartFile << 0 << " angles" << '\n';
  textrestartFile << 0 << " dihedrals" << '\n';
  textrestartFile << 0 << " impropers" << '\n';
  textrestartFile << 0 << " " << Host_system.Cell[0] << " xlo xhi" << '\n';
  textrestartFile << 0 << " " << Host_system.Cell[4] << " ylo yhi" << '\n';
  textrestartFile << 0 << " " << Host_system.Cell[8] << " zlo zhi" << '\n';
  textrestartFile << Host_system.Cell[3] << " " << Host_system.Cell[6] << " " << Host_system.Cell[7] << " xy xz yz" << '\n' << '\n';
  textrestartFile << Host_system.PseudoAtom.Name.size() << " atom types" << '\n';
  textrestartFile << 0 << " bond types" << '\n';
  textrestartFile << 0 << " angle types" << '\n';
  textrestartFile << 0 << " dihedral types" << '\n';
  textrestartFile << 0 << " improper types" << '\n' << '\n';
  //textrestartFile << std::puts("%zu bonds\n", NumberOfAtoms);
  textrestartFile << "Masses" << '\n' << '\n';
  for(unsigned int i = 0; i < Host_system.PseudoAtom.Name.size(); i++)
  { 
    double mass = Host_system.PseudoAtom.mass[i];
    textrestartFile << i+1 << " " << mass << " # " << AtomNames[i] << '\n';
  }
  textrestartFile << '\n' << "Pair Coeffs" << '\n' << '\n'; 
  for(unsigned int i = 0; i < Host_system.PseudoAtom.Name.size(); i++)
  { 
    const unsigned int row = i*Host_system.PseudoAtom.Name.size()+i;
    textrestartFile << i+1 << " " << Host_system.ForceField[row].x/100/4.184/4.0 << " " << sqrt(Host_system.ForceField[row].y) << " # " << AtomNames[i] << '\n';
  }
}

static inline void WriteAtoms_LAMMPS(host_atom& Host_system, std::ofstream& textrestartFile, std::vector<std::string> AtomNames)
{
  textrestartFile << '\n' << "Atoms" << '\n' << '\n';
  unsigned int Atomcount=0; unsigned int Molcount=0;
  
  //for(unsigned int i = 0; i < SystemComponents.NComponents.x; i++)
  //{
    unsigned int Molsize = Host_system.pos.size() / Host_system.Template_pos.size(); //Template is the size of ONE molecule//
    printf("Component %zu, Molsize: %zu\n", 0, Molsize);
    double3 Wrap_shift;
    for(unsigned int comp = 0; comp < Host_system.pos.size(); comp++)
    {
      for(unsigned int j = 0; j < Host_system.pos[comp].size(); j++)
      {
        //Wrap To Box//
        double3 pos = Host_system.pos[comp][j];
        
        if(j == 0)
        {
          printf("pos: %.5f %.5f %.5f\n", pos.x, pos.y, pos.z);
        }
        
        if(comp != 0 && j % Molsize == 0)
        {
          WrapInBox(pos, Host_system.Cell.data(), Host_system.InverseCell.data(), true);
          Wrap_shift = pos - Host_system.pos[comp][j];
        }
        else
        {
          pos += Wrap_shift;
        }
        if(j == 0)
        {
          printf("Wrapped pos: %.5f %.5f %.5f\n", pos.x, pos.y, pos.z);
        }
        textrestartFile << Atomcount+1 << " " << Molcount+Host_system.MolID[comp][j]+1 << " " << Host_system.Type[comp][j]+1 << " " << Host_system.charge[comp][j] << " " << pos.x << " " << pos.y << " " << pos.z << " # " << AtomNames[Host_system.Type[comp][j]] << '\n';
        Atomcount++;
      }
    }
    //Molcount+=SystemComponents.NumberOfMolecule_for_Component[i];
  //}
}

static inline void WriteEwaldVectorFramework(host_atom& Host_system, unsigned int SystemIndex, std::string& Name)
{
  std::ofstream textrestartFile{};
  std::string dirname="AllData/System_" + std::to_string(SystemIndex) + "/";
  std::string fname  = dirname + "/" + Name + "_FrameworkEwald.txt";
  std::filesystem::path cwd = std::filesystem::current_path();

  std::filesystem::path directoryName = cwd /dirname;
  std::filesystem::path fileName = cwd /fname;
  std::filesystem::create_directories(directoryName);
 
  textrestartFile = std::ofstream(fileName, std::ios::out);

  for(unsigned int i = 0; i < Host_system.FrameworkEik.size(); i++)
    textrestartFile << i << " " << Host_system.FrameworkEik[i].real << " " << Host_system.FrameworkEik[i].imag << '\n';
  
}
static inline void WriteEwaldVectorAdsorbate(host_atom& Host_system, unsigned int SystemIndex, std::string& Name)
{
  std::ofstream textrestartFile{};
  std::string dirname="AllData/System_" + std::to_string(SystemIndex) + "/";
  std::string fname  = dirname + "/" + Name + "_AdsorbateEwald.txt";
  std::filesystem::path cwd = std::filesystem::current_path();

  std::filesystem::path directoryName = cwd /dirname;
  std::filesystem::path fileName = cwd /fname;
  std::filesystem::create_directories(directoryName);

  textrestartFile = std::ofstream(fileName, std::ios::out);

  for(unsigned int i = 0; i < Host_system.AdsorbateEik.size(); i++)
    textrestartFile << i << " " << Host_system.AdsorbateEik[i].real << " " << Host_system.AdsorbateEik[i].imag << '\n';
  
}

static inline std::string double_to_string_2decimal(double value)
{
  std::stringstream stream;
  // Set fixed-point notation and precision
  stream << std::fixed << std::setprecision(2) << value;
  // Convert to std::string
  std::string result = stream.str();
  return result;
}

static inline void create_movie_file(host_atom& Host_system, std::vector<std::string> AtomNames, unsigned int SystemIndex, Units& Constants)
{
  std::ofstream textrestartFile{};

  //std::string dirname="Movies/System_" + std::to_string(SystemIndex) + "/";
  double pressure = Host_system.pressure * (Constants.MassUnit/(Constants.LengthUnit*pow(Constants.TimeUnit,2)));
  std::string PRES = double_to_string_2decimal(pressure); PRES = PRES + "Pa";
  std::string TEMP = double_to_string_2decimal(Host_system.temperature); TEMP = TEMP + "K";
  std::string SYSTEM = "System_" + std::to_string(SystemIndex) + "_" + TEMP + "_" + PRES;
  std::string dirname="Movies/" + Host_system.Framework + "/" + SYSTEM;
  std::string fname  = dirname + "/" + "result.data";
  std::filesystem::path cwd = std::filesystem::current_path();

  std::filesystem::path directoryName = cwd /dirname;
  std::filesystem::path fileName = cwd /fname;
  std::filesystem::create_directories(directoryName);
  
  textrestartFile = std::ofstream(fileName, std::ios::out);
  WriteBox_LAMMPS(Host_system, textrestartFile, AtomNames);
  WriteAtoms_LAMMPS(Host_system, textrestartFile, AtomNames);

  std::string End = "End";
  WriteEwaldVectorFramework(Host_system, SystemIndex, End);
  WriteEwaldVectorAdsorbate(Host_system, SystemIndex, End);
}

void PrintLoadingSystems(std::vector<host_atom>Host_system, device_atom*& Sims, Units& Constants)
{
  for(unsigned int i = 0; i < Host_system.size(); i++)
  {
     double Temp = 1.0/(Constants.BoltzmannConstant/(Constants.MassUnit*pow(Constants.LengthUnit,2)/pow(Constants.TimeUnit,2))*Sims[i].Beta);
    double Pa_Pressure = Sims[i].Pressure * (Constants.MassUnit/(Constants.LengthUnit*pow(Constants.TimeUnit,2)));

    printf("System %zu, Temperature: %.5f, Pressure: %.5f, Loading %zu\n", i, Temp, Pa_Pressure, Sims[i].TotalAdsorbateMolecules);
    double2* MolAverage = (double2*) malloc(5 * sizeof(double2));
    cudaMemcpy(MolAverage,
               Sims[i].MolAverage,
               5 * sizeof(double2),
               cudaMemcpyDeviceToHost);
    printf("Framework %s, Temperature: %.2f, Pressure: %.2f\n", Host_system[i].Framework.c_str(), Temp, Pa_Pressure);
    PrintBlockAverages(MolAverage, Sims[i].BlockSize, Sims[i].cycle);
  }
}

static inline void Process_Output(device_atom*& Sims, std::vector<host_atom>& Host_system, Units& Constants, double* E)
{
  for(size_t selectedSystem = 0; selectedSystem < Host_system.size(); selectedSystem++)
  {
    double pressure = Host_system[selectedSystem].pressure * (Constants.MassUnit/(Constants.LengthUnit*pow(Constants.TimeUnit,2)));
    std::string PRES = double_to_string_2decimal(pressure); PRES = PRES + "Pa";
    std::string TEMP = double_to_string_2decimal(Host_system[selectedSystem].temperature); TEMP = TEMP + "K";
    std::string SYSTEM = "System_" + std::to_string(selectedSystem) + "_" + TEMP + "_" + PRES;
    std::string dirname="Result/" + Host_system[selectedSystem].Framework + "/" + SYSTEM;
    std::string fname  = dirname + "/" + "output.txt";
    std::filesystem::path cwd = std::filesystem::current_path();

    std::filesystem::path directoryName = cwd /dirname;
    //std::filesystem::path fileName = cwd /fname;
    std::filesystem::create_directories(directoryName);

    const char* filePathCStr = fname.c_str();// fileName.string().c_str(); //Seems ChatGPT4 gives the wrong variable here//
    FILE* C_File = fopen(filePathCStr, "w");

    // Since we are processing output, we copy the Energy_Current to Energy_Before, so that the new Energy_Current is calculated //
    Host_system[selectedSystem].Energy_Before = Host_system[selectedSystem].Energy_Current; 

  fprintf(C_File, "Energy for system %zu is %.5f\n", selectedSystem, E[selectedSystem]);
  fprintf(C_File, "For system %zu, Translation performed %zu (%zu Accepted)\n", selectedSystem,
          Sims[selectedSystem].TranslationPerformed, Sims[selectedSystem].TranslationAccepted);
  if(Sims[selectedSystem].Molsize > 1)
    fprintf(C_File, "For system %zu, Rotation performed %zu (%zu Accepted)\n", selectedSystem,
          Sims[selectedSystem].RotationPerformed, Sims[selectedSystem].RotationAccepted);
  fprintf(C_File, "For system %zu, Insertion performed %zu (%zu Accepted)\n", selectedSystem,
          Sims[selectedSystem].InsertionPerformed, Sims[selectedSystem].InsertionAccepted);
  fprintf(C_File, "For system %zu, Deletion performed %zu (%zu Accepted)\n", selectedSystem,
          Sims[selectedSystem].DeletionPerformed, Sims[selectedSystem].DeletionAccepted);
  fprintf(C_File, "For system %zu, there are %zu molecules\n", selectedSystem, Sims[selectedSystem].TotalAdsorbateMolecules);
  
  //Copy data back from device to host//
  double3* TempPos     = (double3*) malloc(Sims[selectedSystem].Molsize * Sims[selectedSystem].TotalAdsorbateMolecules * sizeof(double3));
  double*  TempCharge  = (double*)  malloc(Sims[selectedSystem].Molsize * Sims[selectedSystem].TotalAdsorbateMolecules * sizeof(double));
  int*     TempType    = (int*)     malloc(Sims[selectedSystem].Molsize * Sims[selectedSystem].TotalAdsorbateMolecules * sizeof(int));
  unsigned int*  TempMolID   = (unsigned int*)  malloc(Sims[selectedSystem].Molsize * Sims[selectedSystem].TotalAdsorbateMolecules * sizeof(unsigned int));

  unsigned int NFrameworkAtoms = Sims[selectedSystem].NFrameworkAtoms;
  cudaMemcpy(TempPos, &Sims[selectedSystem].pos[NFrameworkAtoms],
             Sims[selectedSystem].TotalAdsorbateMolecules * Sims[selectedSystem].Molsize * sizeof(double3),
             cudaMemcpyDeviceToHost);

  cudaMemcpy(TempCharge, &Sims[selectedSystem].charge[NFrameworkAtoms],
             Sims[selectedSystem].TotalAdsorbateMolecules * Sims[selectedSystem].Molsize * sizeof(double),
             cudaMemcpyDeviceToHost);

  cudaMemcpy(TempType, &Sims[selectedSystem].Type[NFrameworkAtoms],
             Sims[selectedSystem].TotalAdsorbateMolecules * Sims[selectedSystem].Molsize * sizeof(int),
             cudaMemcpyDeviceToHost);

  cudaMemcpy(TempMolID, &Sims[selectedSystem].MolID[NFrameworkAtoms],
             Sims[selectedSystem].TotalAdsorbateMolecules * Sims[selectedSystem].Molsize * sizeof(unsigned int),
             cudaMemcpyDeviceToHost);

  std::vector<double3>POS; std::vector<double>CHARGE; std::vector<int>TYPE; std::vector<unsigned int>MOLID;
  for(unsigned int i = 0; i < Sims[selectedSystem].Molsize * Sims[selectedSystem].TotalAdsorbateMolecules; i++)
  {
    POS.push_back(TempPos[i]);
    CHARGE.push_back(TempCharge[i]);
    TYPE.push_back(TempType[i]);
    MOLID.push_back(TempMolID[i]);
  }
  Host_system[selectedSystem].pos[1]   = POS;
  Host_system[selectedSystem].charge[1]= CHARGE;
  Host_system[selectedSystem].Type[1]  = TYPE;
  Host_system[selectedSystem].MolID[1] = MOLID;
  
    //Copy Framework atoms as well//
  double3* FTempPos     = (double3*) malloc(Sims[selectedSystem].NFrameworkAtoms * sizeof(double3));
  double*  FTempCharge  = (double*)  malloc(Sims[selectedSystem].NFrameworkAtoms * sizeof(double));
  int*     FTempType    = (int*)     malloc(Sims[selectedSystem].NFrameworkAtoms * sizeof(int));
  unsigned int*  FTempMolID   = (unsigned int*)  malloc(Sims[selectedSystem].NFrameworkAtoms * sizeof(unsigned int));

    cudaMemcpy(FTempPos, Sims[selectedSystem].pos,
             Sims[selectedSystem].NFrameworkAtoms * sizeof(double3),
             cudaMemcpyDeviceToHost);

  cudaMemcpy(FTempCharge, Sims[selectedSystem].charge,
             Sims[selectedSystem].NFrameworkAtoms * sizeof(double),
             cudaMemcpyDeviceToHost);

  cudaMemcpy(FTempType, Sims[selectedSystem].Type,
             Sims[selectedSystem].NFrameworkAtoms * sizeof(int),
             cudaMemcpyDeviceToHost);

  cudaMemcpy(FTempMolID, Sims[selectedSystem].MolID,
             Sims[selectedSystem].NFrameworkAtoms * sizeof(unsigned int),
             cudaMemcpyDeviceToHost);
  fprintf(C_File, "DONE copying from device\n");
  std::vector<double3>FPOS; std::vector<double>FCHARGE; std::vector<int>FTYPE; std::vector<unsigned int>FMOLID;
  for(unsigned int i = 0; i < Sims[selectedSystem].NFrameworkAtoms; i++)
  {
    FPOS.push_back(FTempPos[i]);
    FCHARGE.push_back(FTempCharge[i]);
    FTYPE.push_back(FTempType[i]);
    FMOLID.push_back(FTempMolID[i]);
  }
  Host_system[selectedSystem].pos[0]   = FPOS;
  Host_system[selectedSystem].charge[0]= FCHARGE;
  Host_system[selectedSystem].Type[0]  = FTYPE;
  Host_system[selectedSystem].MolID[0] = FMOLID;

  CPU_Calculate_Total_Energy(Host_system[selectedSystem]);

  //double VDW_Real_Diff_CPU = (Host_system[selectedSystem].Energy_Current.x + Host_system[selectedSystem].Energy_Current.y) - (Host_system[selectedSystem].Energy_Before.x + Host_system[selectedSystem].Energy_Before.y);
  //GPU_Calculate_Total_Energy<<<1,1>>>(Sims[selectedSystem]);

  cudaDeviceSynchronize();
  
  Ewald_Total(Host_system[selectedSystem]);

  double GPU_Energy = E[selectedSystem];

  fprintf(C_File, "For system %zu, VDW: %.5f, Coulomb: %.5f, total: %.5f (before), VDW: %.5f, Coulomb: %.5f, total: %.5f (after), %.5f (difference)\n",
         selectedSystem,
         Host_system[selectedSystem].Energy_Before.x, Host_system[selectedSystem].Energy_Before.y, Host_system[selectedSystem].Energy_Before.x + Host_system[selectedSystem].Energy_Before.y,
         Host_system[selectedSystem].Energy_Current.x,  Host_system[selectedSystem].Energy_Current.y,  Host_system[selectedSystem].Energy_Current.x  + Host_system[selectedSystem].Energy_Current.y,
         (Host_system[selectedSystem].Energy_Current.x + Host_system[selectedSystem].Energy_Current.y) - (Host_system[selectedSystem].Energy_Before.x + Host_system[selectedSystem].Energy_Before.y));
  fprintf(C_File, "VDW_REAL_Ewald Total (CPU): %.5f\nVDW_REAL_Ewald Total (GPU): %.5f\nDrift (GPU - CPU): %.5f\n",
        (Host_system[selectedSystem].Energy_Current.x +Host_system[selectedSystem].Energy_Current.y) + Host_system[selectedSystem].Energy_Current.z - (Host_system[selectedSystem].Energy_Before.x + Host_system[selectedSystem].Energy_Before.y) - Host_system[selectedSystem].Energy_Before.z,
         GPU_Energy,
         GPU_Energy - (Host_system[selectedSystem].Energy_Current.x + Host_system[selectedSystem].Energy_Current.y) - Host_system[selectedSystem].Energy_Current.z + (Host_system[selectedSystem].Energy_Before.x + Host_system[selectedSystem].Energy_Before.y) + Host_system[selectedSystem].Energy_Before.z);
  Check_WaveVector_CPUGPU(Host_system[selectedSystem], Sims[selectedSystem]);

  //Write xyz file for the last system//
  //WriteData(Host_system, selectedSystem);
  create_movie_file(Host_system[selectedSystem], Host_system[selectedSystem].PseudoAtom.Name, selectedSystem, Constants);
  PrintLoadingSystems(Host_system, Sims, Constants);
  //printf("GPU took %.8f secs for %zu systems\n", GPU_end - GPU_start, TempSystem.Simulation_Input.NumberOfSimulations);
  fprintf(C_File, "Ewald Performed = %zu\n", Sims[selectedSystem].EwaldPerformed);
  fprintf(C_File, "Rotation Matrices used = %zu, Pregenerate = %zu\n", Sims[selectedSystem].Offset_RotMat, Sims[selectedSystem].Pregenerated_RotMat);
  fclose(C_File);
  }
}
