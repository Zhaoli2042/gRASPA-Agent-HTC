#define MAX2(x,y) (((x)>(y))?(x):(y))                 // the maximum of two numbers
#define MAX3(x,y,z) MAX2((x),MAX2((y),(z)))

bool caseInSensStringCompare(const std::string& str1, const std::string& str2)
{
    return str1.size() == str2.size() && std::equal(str1.begin(), str1.end(), str2.begin(), [](auto a, auto b) {return std::tolower(a) == std::tolower(b); });
}

double Get_Shifted_Value(double epsilon, double sigma, double CutOffSquared)
{
  double scaling = 1.0;
  double arg1 = epsilon;
  double arg2 = sigma * sigma;
  double rr = CutOffSquared;
  double temp = (rr / arg2);
  double rri3 = 1.0 / ((temp * temp * temp) + 0.5 * (1.0 - scaling) * (1.0 - scaling));
  double shift = scaling * (4.0 * arg1 * (rri3 * (rri3 - 1.0)));
  return shift;
}

double Mixing_Rule_Epsilon(double ep1, double ep2)
{
  return sqrt(ep1*ep2); //Assuming Lorentz Berthelot
}

double Mixing_rule_Sigma(double sig1, double sig2)
{
  return 0.5*(sig1+sig2); //Assuming Lorentz Berthelot
}

unsigned int get_type_from_name(std::string Name, std::vector<std::string> PseudoAtomNames)
{
  unsigned int type = 0; bool match = false;
  for(unsigned int i = 0; i < PseudoAtomNames.size(); i++)
  {
    if(Name == PseudoAtomNames[i]){
      type = i; match = true; break;}
  }
  if(!match) throw std::runtime_error("Atom type not found in pseudo atoms definitions\n");
  return type;
}

void remove_number(std::string& s)
{
  s.erase(std::remove_if(std::begin(s), std::end(s), [](auto ch) { return std::isdigit(ch); }), s.end());
}

bool endsWith(const std::string& fullString, const std::string& ending) {
    if (fullString.length() >= ending.length()) {
        return (0 == fullString.compare(fullString.length() - ending.length(), ending.length(), ending));
    } else {
        return false;
    }
}

static inline std::vector<std::string> Process_Framework_List(std::string& Framework_List_File)
{
  std::vector<std::string> termsScannedLined{};
  std::string str;
  std::ifstream file(Framework_List_File);
  std::vector<std::string> FrameworkList;
  while (std::getline(file, str))
  {
    Split_Tab_Space(termsScannedLined, str);
    if(termsScannedLined.size() != 1) throw std::runtime_error("The Framework list should only have 1 element per line! You are having either NONE or TOO MANY!");
    if(!endsWith(termsScannedLined[0], std::string(".cif"))) throw std::runtime_error("The element " +termsScannedLined[0]+ " in your Framework list does not end with CIF extension, please Check!");
    //Get rid of the cif extension
    std::vector<std::string> FrameworkNAME = split(termsScannedLined[0], '.');
    //There might be cases where there are multiple periods in the file name, just eliminate the last one (extension)
    if(FrameworkNAME.size() > 2) for(size_t i = 1; i < FrameworkNAME.size() - 1; i++) FrameworkNAME[0] = FrameworkNAME[0] + FrameworkNAME[i];
    FrameworkList.push_back(FrameworkNAME[0]);
    printf("Framework list %zu: %s\n", FrameworkList.size(), FrameworkNAME[0].c_str());
  }
  return FrameworkList;
}

template <typename T>
void PopElementFromList(std::vector<T>& myVector, unsigned int startIndex, unsigned int endIndex)
{
  // Adjust the endIndex if it's out of bounds
  endIndex = std::min(endIndex, static_cast<unsigned int>(myVector.size())-1);

  // Check if the start index is within the bounds of the vector
  if(startIndex > endIndex) throw std::runtime_error("Your Framework_start > Framework_end!!! Abort!!!");
  if(startIndex < myVector.size())
  {
    // Calculate the actual end iterator based on startIndex and endIndex
    auto startIt = myVector.begin() + startIndex;
    // Erase the range of elements
    // if start = 0, end = 0, then you just have the framework 0.
    myVector.erase(myVector.begin() + endIndex + 1, myVector.end());
    myVector.erase(myVector.begin(), myVector.begin() + startIndex);
  }
  else
    throw std::runtime_error("Start index out of bounds");
}

void ProcessInputFile(Inputs& Input)
{
  std::vector<std::string> termsScannedLined{};
  std::string str;
  std::ifstream file("simulation.input");
  while (std::getline(file, str))
  {
    if (str.find("NumberOfInitializationCycles", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.NumberOfInitializationCycles = static_cast<unsigned int>(std::stoi(termsScannedLined[1]));
    }
    if (str.find("NumberOfEquilibrationCycles", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.NumberOfEquilibrationCycles = static_cast<unsigned int>(std::stoi(termsScannedLined[1]));
    }
    if (str.find("NumberOfProductionCycles", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.NumberOfProductionCycles = static_cast<unsigned int>(std::stoi(termsScannedLined[1]));
    }

    if (str.find("NumberOfSimulations", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.NumberOfSimulations = static_cast<unsigned int>(std::stoi(termsScannedLined[1]));
    }   

    if (str.find("Component 0", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.AdsorbateList.push_back(termsScannedLined[3]);
    }
    if (str.find("StepInterval", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.StepInterval = static_cast<unsigned int>(std::stoi(termsScannedLined[1]));
    }
    if (str.find("NThread", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.NThread = static_cast<unsigned int>(std::stoi(termsScannedLined[1]));
    }

    if (str.find("Pressure_start", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.Pressure_start = std::stod(termsScannedLined[1]);
    }
    if (str.find("Pressure_end", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.Pressure_end = std::stod(termsScannedLined[1]);
    }
    if (str.find("Temperature_start", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.Temperature_start = std::stod(termsScannedLined[1]);
    }
    if (str.find("Temperature_end", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.Temperature_end = std::stod(termsScannedLined[1]);
    }
    if (str.find("FrameworkList", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      std::string FrameworkList_File = termsScannedLined[1];
      Input.FrameworkList = Process_Framework_List(FrameworkList_File);
      //Check if the string file has a '/', if so, separate
      if(FrameworkList_File.find("/", 0) != std::string::npos)
      {
        termsScannedLined = split(FrameworkList_File, '/');
        Input.FrameworkDir= termsScannedLined[0] + '/';
      }
    }
    if (str.find("Framework_start", 0) != std::string::npos)
    {
      //The starting index of the framework in the list//
      Split_Tab_Space(termsScannedLined, str);
      Input.Framework_start = static_cast<unsigned int>(std::stoi(termsScannedLined[1]));
    }
    if (str.find("Framework_end", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.Framework_end = static_cast<unsigned int>(std::stoi(termsScannedLined[1]));
    }
    /*
    if (str.find("FrameworkName", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.Framework = termsScannedLined[1];
    }
    */
    if (str.find("Component 0", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.AdsorbateList.push_back(termsScannedLined[3]);
    }
    if (str.find("StepInterval", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.StepInterval = static_cast<unsigned int>(std::stoi(termsScannedLined[1]));
    }
    if (str.find("NThread", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.NThread = static_cast<unsigned int>(std::stoi(termsScannedLined[1]));
    }
    //General Inputs for number of pressure, number of temperature, number of frameworks//
    if (str.find("NumberofFramework", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.N_Framework = static_cast<unsigned int>(std::stoi(termsScannedLined[1]));
    }
    if (str.find("NumberofPressure", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.N_Pressure = static_cast<unsigned int>(std::stoi(termsScannedLined[1]));
    }
    if (str.find("NumberofTemperature", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      Input.N_Temperature = static_cast<unsigned int>(std::stoi(termsScannedLined[1]));
    }
    if (str.find("UsePregeneratedConfigurations", 0) != std::string::npos) //If True, by default, apply for insertions
    {
      Split_Tab_Space(termsScannedLined, str);
      if(termsScannedLined[1] == "yes")
      {
        Input.UsePregeneratedConfigurations = true;
        printf("Using Pregenerated Configurations for Adsorbate and rigid framework!\n");
      }
    }
    if (str.find("UsePregeneratedConfigurationsForTranslation", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      if(termsScannedLined[1] == "yes")
      {
        Input.UsePregeneratedConfigurationsForTranslation = true;
        printf("Using Pregenerated Configurations for Adsorbate Translation!\n");
      }
    }
  }
  //Pop the elements of FrameworkList out of start/end.
  PopElementFromList<std::string>(Input.FrameworkList, Input.Framework_start, Input.Framework_end);
  Input.N_Framework = Input.FrameworkList.size();
  printf("Input.N_Framework: %zu\n", Input.N_Framework);
}

//Zhao's note: read force field definition first, then read pseudo-atoms
//The type numbering is determined in here, then used in pseudo_atoms.def
void ForceFieldParser(host_atom& Host_system)
{
  std::string str;
  std::vector<std::string> termsScannedLined{};
  unsigned int counter = 0;
  std::ifstream PseudoAtomfile("force_field_mixing_rules.def");
  unsigned int NumberOfDefinitions = 0;
  bool shifted = false; bool tail = false;
  //Temporary vectors for storing the data
  std::vector<double>Epsilon; std::vector<double>Sigma;
  // Some other temporary values
  double ep = 0.0; double sig = 0.0;
  printf("------------------PARSING FORCE FIELD MIXING RULES----------------\n");
  // First read the pseudo atom file
  while (std::getline(PseudoAtomfile, str))
  {
    if(counter == 1) //read shifted/truncated
    {
      Split_Tab_Space(termsScannedLined, str);
      if(termsScannedLined[0] == "shifted")
        shifted = true;
    }
    else if(counter == 3) //read tail correction
    {
      Split_Tab_Space(termsScannedLined, str);
      if(termsScannedLined[0] == "yes")
      {
        tail = true; //Zhao's note: not implemented
        throw std::runtime_error("Tail correction not implemented YET...");
      }
    }
    else if(counter == 5) // read number of force field definitions
    {
      Split_Tab_Space(termsScannedLined, str);
      sscanf(termsScannedLined[0].c_str(), "%zu", &NumberOfDefinitions);
      if (NumberOfDefinitions <= 0 || NumberOfDefinitions>200) throw std::runtime_error("Incorrect amount of force field definitions");
    }
    else if(counter >= 7) // read data for each force field definition
    {
      printf("%s\n", str.c_str());
      Split_Tab_Space(termsScannedLined, str);
      Host_system.PseudoAtom.Name.push_back(termsScannedLined[0]);
      ep = std::stod(termsScannedLined[2]);
      sig= std::stod(termsScannedLined[3]);
      Epsilon.push_back(ep);
      Sigma.push_back(sig);
    }
    counter++;
    if(counter==7+NumberOfDefinitions) break; //in case there are extra empty rows, Zhao's note: I am skipping the mixing rule, assuming Lorentz-Berthelot
  }
  printf("------------------------------------------------------------------\n");
  //Do mixing rule (assuming Lorentz-Berthelot)
  double temp_ep = 0.0; double temp_sig = 0.0; double temp_shift = 0.0;
  for(unsigned int i = 0; i < NumberOfDefinitions; i++)
  {
    for(unsigned int j = 0; j < NumberOfDefinitions; j++)
    {
      temp_ep  = Mixing_Rule_Epsilon(Epsilon[i], Epsilon[j])/1.20272430057; //Zhao's note: caveat here: need to do full energy conversion
      temp_sig = Mixing_rule_Sigma(Sigma[i], Sigma[j]);
      //printf("i: %zu, j: %zu, temp_ep: %.5f, temp_sig: %.5f\n", i, j, temp_ep, temp_sig);
      if(shifted)
         temp_shift = Get_Shifted_Value(temp_ep, temp_sig, Host_system.CutoffVDWSq);
      Host_system.ForceField.push_back({4.0 * temp_ep, temp_sig * temp_sig, temp_shift});

      if(tail) throw std::runtime_error("Tail correction not implemented YET in force_field_mixing_rules.def, use the overwritting file force_field.def instead...");
    }
  }
  //For checking if mixing rule terms are correct//
  /*
  for(unsigned int i = 0; i < Mix_Shift.size(); i++)
  {
    unsigned int ii = i/NumberOfDefinitions; unsigned int jj = i%NumberOfDefinitions; printf("i: %zu, ii: %zu, jj: %zu", i,ii,jj);
    printf("i: %zu, ii: %zu, jj: %zu, Name_i: %s, Name_j: %s, ep: %.10f, sig: %.10f, shift: %.10f\n", i,ii,jj,PseudoAtom.Name[ii].c_str(), PseudoAtom.Name[jj].c_str(), Mix_Epsilon[i], Mix_Sigma[i], Mix_Shift[i]);
  }
  */
}

void ParseCoulomb(host_atom& Host_system)
{
  double EwaldPrecision = 1e-6;

  double CutOffCoul = 12.0; //Zhao's note: just hard-code here...//

  Host_system.Prefactor = 138935.48350;
  double tol = sqrt(fabs(log(EwaldPrecision * CutOffCoul)));
  double tempalpha = sqrt(fabs(log(EwaldPrecision * CutOffCoul * tol))) / CutOffCoul;
  double tol1= sqrt(-log(EwaldPrecision * CutOffCoul * pow(2.0 * tol * tempalpha, 2)));
  Host_system.tol1  = tol1;
  Host_system.Alpha = tempalpha;
  //Zhao's note: See InitializeEwald function in RASPA-2.0 //
  int3 kmax;
  kmax.x = std::round(0.25 + Host_system.Cell[0] * tempalpha * tol1/3.1415926);
  kmax.y = std::round(0.25 + Host_system.Cell[4] * tempalpha * tol1/3.1415926);
  kmax.z = std::round(0.25 + Host_system.Cell[8] * tempalpha * tol1/3.1415926);
  Host_system.ReciprocalCutOff = pow(1.05*static_cast<double>(MAX3(kmax.x, kmax.y, kmax.z)), 2);
  Host_system.kmax = kmax;

  printf("----------------EWALD SUMMATION SETUP-----------------\n");
  printf("tol: %.5f, tol1: %.5f\n", tol, tol1);
  printf("ALpha is %.5f, Prefactor: %.5f\n", Host_system.Alpha, Host_system.Prefactor);
  printf("kmax: %d %d %d, ReciprocalCutOff: %.5f\n", Host_system.kmax.x, Host_system.kmax.y, Host_system.kmax.z, Host_system.ReciprocalCutOff);
  printf("------------------------------------------------------\n");
}

void PseudoAtomParser(host_atom& Host_system)
{
  std::string str;
  std::vector<std::string> termsScannedLined{};
  unsigned int counter = 0;
  std::ifstream PseudoAtomfile("pseudo_atoms.def");
  unsigned int NumberOfPseudoAtoms = 0;
  // First read the pseudo atom file
  while (std::getline(PseudoAtomfile, str))
  {
    if(counter == 1) //read number definitions
    {
      Split_Tab_Space(termsScannedLined, str);
      sscanf(termsScannedLined[0].c_str(), "%zu", &NumberOfPseudoAtoms);
      if (NumberOfPseudoAtoms <= 0 || NumberOfPseudoAtoms>200) throw std::runtime_error("Incorrect amount of pseudo-atoms");//DON'T DO TOO MANY
      if (NumberOfPseudoAtoms * NumberOfPseudoAtoms != Host_system.ForceField.size()) throw std::runtime_error("Number of VDW and pseudo-atom definitions don't match!");
    }
    else if(counter >= 3) // read data for each pseudo atom
    {
      Split_Tab_Space(termsScannedLined, str);
      if(termsScannedLined[0] != Host_system.PseudoAtom.Name[counter-3]) throw std::runtime_error("Order of pseudo-atom and force field definition don't match!");
      Host_system.PseudoAtom.Symbol.push_back(termsScannedLined[2]);
      //Match 1-to-1 list of pseudo_atom type and symbol type//
      unsigned int SymbolIdx = Host_system.PseudoAtom.MatchSymbolTypeFromSymbolName(termsScannedLined[2]);
      Host_system.PseudoAtom.SymbolIndex.push_back(SymbolIdx);
      Host_system.PseudoAtom.Exist.push_back(false);
      Host_system.PseudoAtom.NewMappingExistAtom.push_back(-1); //-1 means not existing//

      Host_system.PseudoAtom.oxidation.push_back(std::stod(termsScannedLined[4]));
      Host_system.PseudoAtom.mass.push_back(std::stod(termsScannedLined[5]));
      Host_system.PseudoAtom.charge.push_back(std::stod(termsScannedLined[6]));
      Host_system.PseudoAtom.polar.push_back(std::stod(termsScannedLined[7]));
    }
    counter++;
    if(counter==3+NumberOfPseudoAtoms) break; //in case there are extra empty rows
  }
  //print out the values
  printf("-------------PARSING PSEUDO ATOMS FILE-------------\n");
  for (unsigned int i = 0; i < NumberOfPseudoAtoms; i++)
    printf("Name: %s, %.5f, %.5f, %.5f, %.5f\n", Host_system.PseudoAtom.Name[i].c_str(), 
                                                 Host_system.PseudoAtom.oxidation[i], 
                                                 Host_system.PseudoAtom.mass[i], 
                                                 Host_system.PseudoAtom.charge[i], 
                                                 Host_system.PseudoAtom.polar[i]);
  printf("---------------------------------------------------\n");
}

void MoleculeDefinitionParser(host_atom& Host_system)
{
  unsigned int AdsorbateComponent = 1;

  std::string MolName = Host_system.Adsorbate;
  //check if molecule definition file exists
  const std::string MolFileName = MolName + ".def";
  std::filesystem::path pathfile = std::filesystem::path(MolFileName);
  if (!std::filesystem::exists(pathfile))
  {
    throw std::runtime_error("Definition file not found\n");
  }
  std::string str;
  std::vector<std::string> termsScannedLined{};
  unsigned int counter = 0; unsigned int temp_molsize = 0; unsigned int atomcount = 0;
  std::ifstream file(MolFileName);
 
  double chargesum = 0.0; //a sum of charge for the atoms in the molecule, for checking charge neutrality
 
  //bool temprigid = false;

  //unsigned int PseudoAtomSize = Host_system.PseudoAtom.Name.size();
  //For Tail corrections//
  //int2   TempINTTWO = {0, 0};
  //std::vector<int2> ANumberOfPseudoAtomsForSpecies(PseudoAtomSize, TempINTTWO);

  // skip first line
  while (std::getline(file, str))
  {
    if(counter == 1) //read Tc
    {
      Split_Tab_Space(termsScannedLined, str);
      Host_system.Tc.push_back(std::stod(termsScannedLined[0]));
    }
    else if(counter == 2) //read Pc
    {
      Split_Tab_Space(termsScannedLined, str);
      Host_system.Pc.push_back(std::stod(termsScannedLined[0]));
    }
    else if(counter == 3) //read Accentric Factor
    {
      Split_Tab_Space(termsScannedLined, str);
      Host_system.Accentric.push_back(std::stod(termsScannedLined[0]));
    }
    else if(counter == 5) //read molecule size
    {
      temp_molsize = 0;
      Split_Tab_Space(termsScannedLined, str);
      sscanf(termsScannedLined[0].c_str(), "%zu", &temp_molsize);
      Host_system.Template_pos[AdsorbateComponent].resize(temp_molsize);
      Host_system.Template_Charge[AdsorbateComponent].resize(temp_molsize);
      Host_system.Template_Type[AdsorbateComponent].resize(temp_molsize);
    }
    else if(counter == 9) //read if the molecule is rigid
    {
      Split_Tab_Space(termsScannedLined, str);
      if(caseInSensStringCompare(termsScannedLined[0], "rigid"))
      {
        //temprigid = true;
        printf("Adsorbate Component is rigid\n");
      }
      else
      {
        throw std::runtime_error("Currently Not allowing flexible molecule\n");
      }
    }
    else if(counter >= 13 && atomcount < (temp_molsize)) //read atomic positions. Zhao's note: skipped reading groups for now
    {
      //for atomic positions, read them into Mol, at the positions for the first molecule.
      //Don't set the size of Mol, it is zero, since the data loaded is only a template.
      Split_Tab_Space(termsScannedLined, str);
      if(termsScannedLined.size() == 5) //for example: 0 CH4 0.0 0.0 0.0, position provided here.
      {
        Host_system.Template_pos[AdsorbateComponent][atomcount] = {std::stod(termsScannedLined[2]), std::stod(termsScannedLined[3]), std::stod(termsScannedLined[4])};
      }
      else if(termsScannedLined.size() == 2 && temp_molsize == 1) //like methane, one can do: 0 CH4, with no positions
      {
        Host_system.Template_pos[AdsorbateComponent][atomcount] = {0.0, 0.0, 0.0};
      }
      else
      {
        throw std::runtime_error("Flexible molecules not implemented\n");
      }
      //Set other values for each atom
      std::string AtomName = termsScannedLined[1];
      Host_system.Template_Type[AdsorbateComponent][atomcount] = get_type_from_name(AtomName, Host_system.PseudoAtom.Name);
      Host_system.Template_Charge[AdsorbateComponent][atomcount] = Host_system.PseudoAtom.charge[Host_system.Template_Type[AdsorbateComponent][atomcount]]; //Determine the charge after determining the type
      Host_system.PseudoAtom.Exist[Host_system.Template_Type[AdsorbateComponent][atomcount]] = true; //It exists//
      atomcount++;
    }
    else if(counter > (13 + temp_molsize +1)) //read bonding information
    {
      printf("Bonds not implemented. Break\n"); break;
    }
    counter++; 
  }

  /*bool MolHasPartialCharge = false;*/ double ChargeSum = 0.0;
  for(unsigned int i = 0; i < Host_system.Template_Charge[AdsorbateComponent].size(); i++) ChargeSum += std::abs(Host_system.Template_Charge[AdsorbateComponent][i]);
  //if(ChargeSum > 1e-6) MolHasPartialCharge = true;
  if(chargesum > 1e-50) throw std::runtime_error("Molecule not neutral, bad\n");

  for(unsigned int i = 0; i < Host_system.Template_Charge[AdsorbateComponent].size(); i++)
    printf("Atom [%zu]: Type [%zu], Name: %s, Charge: %.5f, xyz: %.5f %.5f %.5f\n", i, 
            Host_system.Template_Type[AdsorbateComponent][i], 
            Host_system.PseudoAtom.Name[Host_system.Template_Type[AdsorbateComponent][i]].c_str(), 
            Host_system.Template_Charge[AdsorbateComponent][i], 
            Host_system.Template_pos[AdsorbateComponent][i].x, 
            Host_system.Template_pos[AdsorbateComponent][i].y, 
            Host_system.Template_pos[AdsorbateComponent][i].z);

  //Remove Elements from ANumberOfPseudoAtomsForSpecies if the ANumberOfPseudoAtomsForSpecies.y = 0
  /*
  std::vector<int2>TEMPINTTWO;
  for(unsigned int i = 0; i < ANumberOfPseudoAtomsForSpecies.size(); i++)
  {
    if(ANumberOfPseudoAtomsForSpecies[i].y == 0) continue;
    //TEMPINTTWO.push_back(ANumberOfPseudoAtomsForSpecies[i]);
    printf("Adsorbate Type[%zu], Name: %s, #: %zu\n", ANumberOfPseudoAtomsForSpecies[i].x, PseudoAtom.Name[i].c_str(), ANumberOfPseudoAtomsForSpecies[i].y);
  }
  //SystemComponents.NumberOfPseudoAtomsForSpecies.push_back(TEMPINTTWO);
  */
}

std::vector<std::string> GetAllFilesInDir(std::string& CIF_dir, std::string& Extension)
{
  std::vector<std::string>CIF_Files;
  std::filesystem::directory_iterator end_iter;
  printf("CIF files\n");
  for (std::filesystem::directory_iterator dir_itr(CIF_dir); dir_itr != end_iter; ++dir_itr)
  {
    if (std::filesystem::is_regular_file(dir_itr->path()) && std::filesystem::path(dir_itr->path()).extension() == Extension)
    {
      //calculateUnitCells(dir_itr->path(), uc_x, uc_y, uc_z);
      std::string cif_file = dir_itr->path().filename().stem();
      CIF_Files.push_back(cif_file);
      std::cout << cif_file << " " << std::endl;

      //std::ofstream unitCellsFile("unitcells.txt", std::ios_base::app);
      //unitCellsFile << dir_itr->path().filename().stem() << " " << uc_x << " " << uc_y << " " << uc_z << "\n";
    }
  }
  if (CIF_Files.size() == 0)
    throw std::runtime_error("No CIF File found in " + CIF_dir + " !!!\n");
  return CIF_Files;
}
void calculateUnitCells(const double3& A, const double3& B, const double3& C, int3& uc, double Cutoff)
{
    // Unit cell vectors
    // Minimum distances between unit cell faces
    double Wa = (dot(cross(B,C),A)) / sqrt(dot(cross(B,C), cross(B,C)));
    double Wb = (dot(cross(C,A),B)) / sqrt(dot(cross(C,A), cross(C,A)));
    double Wc = (dot(cross(A,B),C)) / sqrt(dot(cross(A,B), cross(A,B)));

    printf("(dot(cross(B,C),A)): %.5f\n", (dot(cross(B,C),A)));
    printf("dot(cross(B,C), cross(B,C)): %.5f\n", dot(cross(B,C), cross(B,C)));

    // Calculate the number of unit cells
    uc.x = static_cast<int>(ceil(Cutoff / (0.5 * Wa)));
    uc.y = static_cast<int>(ceil(Cutoff / (0.5 * Wb)));
    uc.z = static_cast<int>(ceil(Cutoff / (0.5 * Wc)));
}

void CheckFrameworkCIF(host_atom& Host_system, bool UseChargeFromCIF, std::string& FrameworkDir)
{
  std::vector<std::string> termsScannedLined{};

  std::string frameworkName = Host_system.Framework;
  
  std::string CIFFile = FrameworkDir + frameworkName + ".cif";
  std::ifstream simfile(CIFFile);
  std::filesystem::path pathfile = std::filesystem::path(CIFFile);
  if (!std::filesystem::exists(pathfile))
  {
    throw std::runtime_error("CIF file [ " + CIFFile + "] not found\n");
  }

  unsigned int NComponent_Framework = 1;

  std::string str;

  //Temp Vector For Counting Number of Pseudo Atoms in the framework//
  int2 tempint2 = {0, 0};
  std::vector<std::vector<int2>>TEMPINTTWO;
  for(unsigned int i = 0; i < NComponent_Framework; i++)
  {
    std::vector<int2>INTTWO(Host_system.PseudoAtom.Name.size(), tempint2);
    TEMPINTTWO.push_back(INTTWO);
  }

  //unsigned int NMol_Framework = 0;

  //Read angles, cell lengths, and volume//
  double3 angle; //x = alpha; y = beta; z = gamma;
  double3 abc; 
  double3 axbycz; //Diagonal of the matrix//
  while (std::getline(simfile, str))
  {
    if (str.find("_cell_length_a", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      abc.x = std::stod(termsScannedLined[1]);
    }
    if (str.find("_cell_length_b", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      abc.y = std::stod(termsScannedLined[1]);
    }
    if (str.find("_cell_length_c", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      abc.z = std::stod(termsScannedLined[1]);
    }
    if (str.find("_cell_angle_alpha", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      angle.x = std::stod(termsScannedLined[1]) / (180.0/M_PI);
    }
    if (str.find("_cell_angle_beta", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      angle.y = std::stod(termsScannedLined[1]) / (180.0/M_PI);
    }
    if (str.find("_cell_angle_gamma", 0) != std::string::npos)
    {
      Split_Tab_Space(termsScannedLined, str);
      angle.z = std::stod(termsScannedLined[1]) / (180.0/M_PI);
    }
  }
  //Get xy(bx), xz(cx), and yz(cy)//

  axbycz.x = abc.x;
  axbycz.y = abc.y * std::sin(angle.z);
  double tempd = (std::cos(angle.x)-std::cos(angle.z)*std::cos(angle.y))/std::sin(angle.z);
  axbycz.z = abc.z * sqrt(1 - pow(std::cos(angle.y), 2) - pow(tempd, 2));
  double bx = abc.y * std::cos(angle.z);
  double cx = abc.z * std::cos(angle.y);
  double cy = abc.z * tempd;

  int3 NumberUnitCells = {1, 1, 1};
  // Calculate Number of unitcells needed based on the vdW Cutoff
  double3 A = {axbycz.x, 0.0, 0.0};
  double3 B = {bx, axbycz.y, 0.0};
  double3 C = {cx, cy, axbycz.z};
  calculateUnitCells(A, B, C, NumberUnitCells, sqrt(Host_system.CutoffVDWSq));

  printf("Calculated unitcells for %s is %d %d %d\n", frameworkName.c_str(), NumberUnitCells.x, NumberUnitCells.y, NumberUnitCells.z);

  Host_system.Cell[0] = NumberUnitCells.x * axbycz.x; Host_system.Cell[1] = 0.0;                          Host_system.Cell[2] = 0.0;
  Host_system.Cell[3] = NumberUnitCells.y * bx;       Host_system.Cell[4] = NumberUnitCells.y * axbycz.y; Host_system.Cell[5] = 0.0;
  Host_system.Cell[6] = NumberUnitCells.z * cx;       Host_system.Cell[7] = NumberUnitCells.z * cy;       Host_system.Cell[8] = NumberUnitCells.z * axbycz.z;
  simfile.clear();
  simfile.seekg(0);

  // Check the atom_site keyword: get its first and last occurance//
  //.x is the start, .y is the end//
  int2 atom_site_occurance; atom_site_occurance.x = 0; atom_site_occurance.y = 0; int count=0;
  int atomsiteCount = 0;
  bool foundline = false;
  //Initialize the order of the required columns in the CIF file with -1 (meaning non-existent)
  std::vector<int>Label_x_y_z_Charge_Order(5,-1);
  while (std::getline(simfile, str))
  {
    if (str.find("_atom_site", 0) != std::string::npos)
    {
      //Zhao's note: this relies on the fact that a cif file cannot start with _atom_site as the first line//
      if(atom_site_occurance.x == 0) atom_site_occurance.x = count;
      foundline = true;
      if(str.find("_atom_site_label", 0) != std::string::npos){  Label_x_y_z_Charge_Order[0] = atomsiteCount;}
      if(str.find("_atom_site_fract_x", 0) != std::string::npos){  Label_x_y_z_Charge_Order[1] = atomsiteCount;}
      if(str.find("_atom_site_fract_y", 0) != std::string::npos){  Label_x_y_z_Charge_Order[2] = atomsiteCount;}
      if(str.find("_atom_site_fract_z", 0) != std::string::npos){  Label_x_y_z_Charge_Order[3] = atomsiteCount;}
      if(str.find("_atom_site_charge", 0) != std::string::npos){ Label_x_y_z_Charge_Order[4] = atomsiteCount;}
      atomsiteCount++;
    }
    else //if cannot find _atom_site in this line, check if the "foundline" variable (meaning that if the keyword can be found in the previous line//
    {
      if(foundline)//Zhao's note: the assumes that "atom_site" only appears in one not multiple regions in the cif file
      {
        atom_site_occurance.y = count-1;
        break;
      }
    }
    count++;
  }
  //If label/x/y/z not found, abort the program!//
  if(Label_x_y_z_Charge_Order[0] < 0 || Label_x_y_z_Charge_Order[1] < 0 || Label_x_y_z_Charge_Order[2] < 0 || Label_x_y_z_Charge_Order[3] < 0) throw std::runtime_error("Couldn't find required columns in the CIF file! Abort.");
  printf("atom_site starts at line %d, and ends at %d\n", atom_site_occurance.x, atom_site_occurance.y);
  simfile.clear();
  simfile.seekg(0);

  //Loop Over the Atoms//
  //unsigned int AtomID = 0;
  int label_location  = Label_x_y_z_Charge_Order[0];
  int x_location      = Label_x_y_z_Charge_Order[1];
  int y_location      = Label_x_y_z_Charge_Order[2];
  int z_location      = Label_x_y_z_Charge_Order[3];
  int Charge_location = Label_x_y_z_Charge_Order[4];
  if(!UseChargeFromCIF) Charge_location = -1; //If we want to use Charge from the pseudo_atoms.def, sed charge_location to -1//
  printf("label location: %d, xyz location: %d %d %d, charge: %d\n", label_location, x_location, y_location, z_location, Charge_location);
  std::vector<std::vector<double3>>super_pos;
  //std::vector<std::vector<double>>super_scale;
  //std::vector<std::vector<double>>super_scaleCoul;
  std::vector<std::vector<double>>super_charge;
  std::vector<std::vector<int>>super_Type;
  std::vector<std::vector<unsigned int>>super_MolID;

  //Zhao's note: temporary values for storing unit cell//
  std::vector<std::vector<double3>>unit_fpos;
  std::vector<std::vector<double>>unit_scale;
  std::vector<std::vector<double>>unit_charge;
  std::vector<std::vector<double>>unit_scaleCoul;
  std::vector<std::vector<unsigned int>>unit_Type;
  std::vector<std::vector<unsigned int>>unit_MolID;
  std::vector<std::vector<unsigned int>>unit_AtomIndex; //For checking the order of the atoms, used for framework components//
  for(unsigned int i = 0; i < NComponent_Framework; i++)
  {
    unit_fpos.emplace_back();
    unit_scale.emplace_back();
    unit_charge.emplace_back();
    unit_scaleCoul.emplace_back();
    unit_Type.emplace_back();
    unit_MolID.emplace_back();
    unit_AtomIndex.emplace_back();

    super_pos.emplace_back();
    super_charge.emplace_back();
    super_Type.emplace_back();
    super_MolID.emplace_back();
    //printf("super_pos size: %zu\n", super_pos.size());
  }
  ////////////////////////////////////////////////////////////////
  //Zhao's note: For making supercells, the code can only do P1!//
  ////////////////////////////////////////////////////////////////
  double3 Shift;
  Shift.x = (double)1/NumberUnitCells.x; Shift.y = (double)1/NumberUnitCells.y; Shift.z = (double)1/NumberUnitCells.z;
  unsigned int AtomCountPerUnitcell = 0;
  unsigned int line_index = 0; //line index
  while (std::getline(simfile, str))
  {
    if(line_index <= atom_site_occurance.y){line_index++; continue;}
    //AtomID = i - atom_site_occurance.y - 1;
    Split_Tab_Space(termsScannedLined, str);
    //Check when the elements in the line is less than 4, stop when it is less than 4 (it means the atom_site region is over//
    if(termsScannedLined.size() < 4) 
    {
      //printf("Done reading Atoms in CIF file, there are %d Atoms\n", AtomID);
      break;
    }
    //printf("i: %zu, line: %s, splitted: %s\n", line_index, str.c_str(), termsScannedLined[0].c_str());
    double3 fpos;
    fpos.x = std::stod(termsScannedLined[x_location]); //fx*=Shift.x; //Divide by the number of UnitCells
    fpos.y = std::stod(termsScannedLined[y_location]); //fy*=Shift.y; 
    fpos.z = std::stod(termsScannedLined[z_location]); //fz*=Shift.z;
    double Charge = 0.0;
    if(Charge_location >= 0) Charge = std::stod(termsScannedLined[Charge_location]);

    //DETERMINE WHAT Framework COMPONENT THIS ATOM BELONGS TO//
    unsigned int ATOM_COMP = 0;
    //unsigned int MoleculeID = 0;
    //DetermineFrameworkComponent(SystemComponents, AtomCountPerUnitcell, ATOM_COMP, MoleculeID);

    std::string AtomName = termsScannedLined[label_location];
    //Zhao's note: try to remove numbers from the Atom labels//
    remove_number(AtomName);
    unsigned int AtomTypeInt = 0;
    //Get the type (int) for this AtomName//
    bool AtomTypeFOUND = false;
    for(unsigned int j = 0; j < Host_system.PseudoAtom.Name.size(); j++)
    {
      if(AtomName == Host_system.PseudoAtom.Name[j])
      {
        //Zhao's note: record the existence of the Framework atom type 
        if(!Host_system.PseudoAtom.Exist[j])
          Host_system.PseudoAtom.Exist[j] = true;
        AtomTypeInt = j;
        AtomTypeFOUND = true;
        if(!UseChargeFromCIF) Charge = Host_system.PseudoAtom.charge[j];
        //Add to the number of pseudo atoms
        TEMPINTTWO[ATOM_COMP][j].x =j;
        TEMPINTTWO[ATOM_COMP][j].y ++;
        break;
      }
    }
    //printf("Atom Count %zu, Component %zu, AtomType %zu (%s), MoleculeID %zu\n", AtomCountPerUnitcell, ATOM_COMP, AtomTypeInt, AtomName.c_str(), MoleculeID);
    if(!AtomTypeFOUND)throw std::runtime_error("Error: Atom Label [" + AtomName + "] not defined!");
    unit_fpos[ATOM_COMP].push_back(fpos);
    unit_charge[ATOM_COMP].push_back(Charge);
    unit_Type[ATOM_COMP].push_back(AtomTypeInt);
    //unit_AtomIndex[ATOM_COMP].push_back(AtomCountPerUnitcell);
    AtomCountPerUnitcell ++;
    line_index++;
  }
  printf("Done reading CIF\n");  
  //Zhao's note: consider separating the duplication of supercell from reading unit cell values//
  //It may cause strange bugs if the MolID for atoms are not continuous//
  for(unsigned int comp = 0; comp < NComponent_Framework; comp++)
    for(unsigned int ix = 0; ix < NumberUnitCells.x; ix++)
      for(unsigned int jy = 0; jy < NumberUnitCells.y; jy++)
        for(unsigned int kz = 0; kz < NumberUnitCells.z; kz++)
        {
          //unsigned int UnitCellID = (ix * NumberUnitCells.y + jy) * NumberUnitCells.z + kz;
          double3 NCell = {(double) ix, (double) jy, (double) kz};
          for(unsigned int Atom = 0; Atom < unit_fpos[comp].size(); Atom++)
          {
            //printf("Generating super cell for %zu Atom, fpos size: %zu, chargesize: %zu, Typesize: %zu\n", Atom, unit_fpos[comp].size(), unit_charge[comp][Atom], unit_Type[comp][Atom]);
            double3 fpos = unit_fpos[comp][Atom];
            //Get supercell fx, fy, fz, and get corresponding xyz//
            double3 super_fpos = (fpos + NCell) * Shift;
            // Get real xyz from fractional xyz //
            double3 pos;
            pos.x = super_fpos.x*Host_system.Cell[0]+super_fpos.y*Host_system.Cell[3]+super_fpos.z*Host_system.Cell[6];
            pos.y = super_fpos.x*Host_system.Cell[1]+super_fpos.y*Host_system.Cell[4]+super_fpos.z*Host_system.Cell[7];
            pos.z = super_fpos.x*Host_system.Cell[2]+super_fpos.y*Host_system.Cell[5]+super_fpos.z*Host_system.Cell[8];

            super_pos[comp].push_back(pos);
            double charge= unit_charge[comp][Atom];
            unsigned int Type = unit_Type[comp][Atom];
            super_charge[comp].push_back(charge);
            super_Type[comp].push_back((int) Type);
            super_MolID[comp].push_back(0);
          }
        }
  printf("Finished Reading Atoms\n");
  double ChargeSum = 0.0;
  for(unsigned int i = 0; i < NComponent_Framework; i++)
  {
    //bool FrameworkHasPartialCharge  = false; 
    Host_system.Template_pos[i]     = super_pos[i];
    Host_system.Template_Charge[i]  = super_charge[i];
    Host_system.Template_Type[i]    = super_Type[i];
        
    Host_system.MolID[i]            = super_MolID[i];

    for(unsigned int j = 0; j < Host_system.Template_Charge[i].size(); j++) ChargeSum += std::abs(Host_system.Template_Charge[i][j]);
  }

  printf("------------------CIF FILE SUMMARY------------------\n");
  printf("CIF FILE IS: %s\n", CIFFile.c_str());
  printf("Sum of partial charge for framework: %.5f\n", ChargeSum);
  printf("Number of Unit Cells: %i %i %i\n", NumberUnitCells.x, NumberUnitCells.y, NumberUnitCells.z);
  printf("Box size: \n%.5f %.5f %.5f\n%.5f %.5f %.5f\n%.5f %.5f %.5f\n", 
         Host_system.Cell[0], Host_system.Cell[1], Host_system.Cell[2], 
         Host_system.Cell[3], Host_system.Cell[4], Host_system.Cell[5], 
         Host_system.Cell[6], Host_system.Cell[7], Host_system.Cell[8]);
}

static inline void ChangeMappingAtomType(int& TYPE, PseudoAtomDefinitions& PseudoAtom)
{
  if(PseudoAtom.Exist[TYPE])
  {
    int NEWTYPE = PseudoAtom.NewMappingExistAtom[TYPE];
    TYPE = NEWTYPE;
  }
}

static inline void ChangeMappingForceField(std::vector<double3>& ForceField, PseudoAtomDefinitions& PseudoAtom)
{
  std::vector<double3>NewForceField;
  unsigned int FFsize = PseudoAtom.Name.size();
  for(unsigned int i = 0; i < FFsize; i++)
    for(unsigned int j = 0; j < FFsize; j++)
      if(PseudoAtom.Exist[i] && PseudoAtom.Exist[j])
        NewForceField.push_back(ForceField[i * FFsize + j]);
  ForceField = NewForceField;
}

static inline void ChangeMappingPseudoAtoms(PseudoAtomDefinitions& PseudoAtom)
{
  //std::vector<std::string> Name;
  //std::vector<std::string> Symbol;
  //std::vector<unsigned int> SymbolIndex; //It has the size of the number of pseudo atoms, it tells the ID of the symbol for the pseudo-atoms, e.g., CO2->C->2
  //std::vector<double> oxidation;
  //std::vector<double> mass;
  //std::vector<double> charge;
  //std::vector<double> polar; //polarizability
  //std::vector<bool>Exist; //Zhao's note: whether the symbol exists in the system (Framework + Adsorbate)
  //std::vector<int>NewMappingExistAtom; //The new type (int) for the existing pseudo-atoms (for example, 2 (old) -> 0 (new))
  PseudoAtomDefinitions NewPseudoAtom;

  for(unsigned int i = 0; i < PseudoAtom.Exist.size(); i++)
  {
    if(PseudoAtom.Exist[i])
    {
      NewPseudoAtom.Name.push_back(PseudoAtom.Name[i]);
      NewPseudoAtom.Symbol.push_back(PseudoAtom.Symbol[i]);
      NewPseudoAtom.SymbolIndex.push_back(PseudoAtom.SymbolIndex[i]);
      NewPseudoAtom.oxidation.push_back(PseudoAtom.oxidation[i]);
      NewPseudoAtom.mass.push_back(PseudoAtom.mass[i]);
      NewPseudoAtom.charge.push_back(PseudoAtom.charge[i]);
      NewPseudoAtom.polar.push_back(PseudoAtom.polar[i]);
      NewPseudoAtom.Exist.push_back(PseudoAtom.Exist[i]);
    }
  }
  PseudoAtom = NewPseudoAtom;
}

static inline void Eliminate_Unused_PseudoAtoms(host_atom& Host_system)
{
  unsigned int count = 0;
  for(unsigned int i = 0; i < Host_system.PseudoAtom.Exist.size(); i++)
  {
    if(Host_system.PseudoAtom.Exist[i])
    {
      Host_system.PseudoAtom.NewMappingExistAtom[i] = count;
      printf("%s exists in the system\n", Host_system.PseudoAtom.Name[i].c_str());
      count ++;
    }
  }
  //Change the types for templates 
  for(unsigned int i = 0; i < Host_system.Template_Type.size(); i++)
    for(unsigned int j = 0; j < Host_system.Template_Type[i].size(); j++)
    {
      ChangeMappingAtomType(Host_system.Template_Type[i][j], Host_system.PseudoAtom);
    }
  for(unsigned int i = 0; i < Host_system.Type.size(); i++)
    for(unsigned int j = 0; j < Host_system.Type[i].size(); j++)
    {
      ChangeMappingAtomType(Host_system.Type[i][j], Host_system.PseudoAtom);
    }
  ChangeMappingForceField(Host_system.ForceField, Host_system.PseudoAtom);
  //Finally, Change the elements in PseudoAtoms//
  ChangeMappingPseudoAtoms(Host_system.PseudoAtom);
}
