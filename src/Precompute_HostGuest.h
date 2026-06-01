__device__ double Compute_VDW(device_atom& Sim, unsigned int ads_idx, unsigned int framework_idx, bool& Overlap)
{
  bool Cubic = false;
  double result = 0.0;
  double E = 0.0;
  for(unsigned int atom = 0; atom < Sim.Molsize; atom++)
  {
    unsigned int atom_idx = ads_idx * Sim.Molsize + atom;
    double3 dist = Sim.Confpos[atom_idx] - Sim.pos[framework_idx];
    PBC(dist, Sim.Cell, Sim.InverseCell, Cubic);
    const double rr_dot = dot(dist, dist);
    if(rr_dot < Sim.CutoffVDWSq)
    {
      const short TypeA = Sim.ConfType[atom_idx];
      const short TypeB = Sim.Type[framework_idx];
      const short FFsize = Sim.FFsize;
      VDW(Sim.ForceField[TypeA * FFsize + TypeB], rr_dot, 1.0, result);
      if(result > 1e5 || rr_dot < 0.01) //If vdw energy greater than overlap criteria or too close
      {
        Overlap = true;
        return 1e6; //device_New.HugeEnergyForRejection; //Assign a huge energy that is never going to be accepted, may cause bug//
      }
      E += result;
    }
    if(rr_dot < Sim.CutoffCoulombSq)
    {
      const double r = sqrt(rr_dot);
      const double chargeA = Sim.Confcharge[atom_idx];
      const double chargeB = Sim.charge[framework_idx];
      double Prefactor = Sim.Prefactor;
      double Alpha = Sim.Alpha;
      CoulombReal(chargeA, chargeB, r, 1.0, result, Prefactor, Alpha);
      E += result;
    }
  }
  return E;
}

//1block, 1configuration, 1framework(sim)//
__global__ void Framework_Adsorbate_VDW_Wrapper(device_atom& Sim, unsigned int offset)
{
  extern __shared__ double sdata[];
  unsigned short N_Per_Thread  = Sim.NFrameworkAtoms / blockDim.x;
  const unsigned short Residue = Sim.NFrameworkAtoms % blockDim.x;
  if(Residue > 0) N_Per_Thread ++;
  unsigned int ConfIdx = blockIdx.x + offset;
  __shared__ bool Overlap = false;
  double E = 0.0;
  for(unsigned int j = 0; j < N_Per_Thread; j++) //Loop over Atoms in Sims//
  {
    unsigned int framework_idx = N_Per_Thread * threadIdx.x + j;
    if(framework_idx >= Sim.NFrameworkAtoms) continue;
    //for(unsigned int ads_idx = 0; ads_idx < Sim.Molsize; ads_idx++)
    E += Compute_VDW(Sim, ConfIdx, framework_idx, Overlap);
  }
  sdata[threadIdx.x] = E;
  __syncthreads();
  if(!Overlap)
  {
    Parallel_Reduction(sdata);
  }
  __syncthreads();
  if(threadIdx.x == 0)
  {
    if(Overlap) sdata[0] = 1e8;
    Sim.ConfE[ConfIdx] = sdata[0];
    Sim.ConfOverlap[ConfIdx] = Overlap;
  }
}

__host__ __device__ void Generate_Ads_Insertion_Locations(double3* ads, double3* Vec, unsigned int& ads_idx, unsigned int& Molsize, double3 RANDOM, double3 abc, double* Charge, int* Type, double* Template_Charge, int* Template_Type)
{
  unsigned int atom_idx = ads_idx * Molsize;
  double3 ads_pos = abc * RANDOM;
  //double3 Change = (RANDOM - 0.5) * 0.5; //radian, not degree

  double3 r0, r1, r2;
  Generate_RotMat_From_Quat_three(RANDOM, r0, r1, r2);
  for(unsigned int i = 0; i < Molsize; i++)
  {
    Charge[atom_idx + i]=Template_Charge[i];
    Type[atom_idx + i] =Template_Type[i];
    if(i == 0)
    {
      ads[atom_idx + i] = ads_pos;
      continue;
    }
    double3 VEC = Vec[i];
    //double3 VEC = Sim.RotatedDistances[atom_idx + i];
    //RotateVectorAboutX(VEC, Change.x);
    //RotateVectorAboutY(VEC, Change.y);
    //RotateVectorAboutZ(VEC, Change.z);
    Rotate_Quaternions(VEC, r0, r1, r2);
    ads[atom_idx + i] = VEC + ads_pos;
  }
  //for(unsigned int i = 0; i < Molsize; i++) printf("molecule %lu, atom %lu, pos: %.5f %.5f %.5f\n", ads_idx, i, ads[atom_idx + i].x, ads[atom_idx + i].y, ads[atom_idx + i].z);
}

__host__ __device__ void Generate_Ads_Canonical_Locations(double3* ads, double3* Vec, unsigned int& read_ads_idx, unsigned int& ads_idx, unsigned int& Molsize, double3 RANDOM, /*double3 abc,*/ double* Charge, int* Type, double* Template_Charge, int* Template_Type, int& MoveType)
{
  unsigned int read_atom_idx = read_ads_idx * Molsize;
  unsigned int write_atom_idx = ads_idx * Molsize;
  double3 MaxChange = {1.0, 1.0, 1.0}; 
  if(MoveType == ROTATION) MaxChange = {0.166667, 0.166667, 0.166667};
  MaxChange *= 2.0;
  double3 Change = (RANDOM - 0.5) * MaxChange * 2.0;
  for(unsigned int i = 0; i < Molsize; i++)
  {
    Charge[write_atom_idx + i]=Template_Charge[i];
    Type[write_atom_idx + i] =Template_Type[i];
   
    if(MoveType == TRANSLATION) 
    {
      ads[write_atom_idx + i] = ads[read_atom_idx + i] + Change;
    }
    else if (MoveType == ROTATION)
    {
      if(i == 0)
      {
        ads[write_atom_idx + i] = ads[read_atom_idx];
        continue;
      }
      double3 VEC = Vec[i];
      PI_RotateVectorAboutX(VEC, Change.x);
      PI_RotateVectorAboutY(VEC, Change.y);
      PI_RotateVectorAboutZ(VEC, Change.z);
      ads[write_atom_idx + i] = VEC + ads[read_atom_idx];
    }
  }
  //for(unsigned int i = 0; i < Molsize; i++) printf("molecule %lu, atom %lu, pos: %.5f %.5f %.5f\n", ads_idx, i, ads[atom_idx + i].x, ads[atom_idx + i].y, ads[atom_idx + i].z);
}
void Calculate_Config_Energy(device_atom& Sim, double3* ads, double* Charge, int* Type, double* HostConfE, bool* HostConfOverlap, unsigned int NMol, unsigned int Molsize, unsigned int offset)
{
  //offset = offset in NMol, also the offset in blockID
    unsigned int size = NMol * Molsize;
    printf("Memcpy offset: %zu, copy size: %zu, NMol: %zu\n", offset, size, NMol);
    cudaMemcpy(&Sim.Confpos[offset * Molsize],
               &ads[offset * Molsize],
               size*sizeof(double3), cudaMemcpyHostToDevice);
    cudaMemcpy(&Sim.Confcharge[offset * Molsize],
               &Charge[offset * Molsize],
               size*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(&Sim.ConfType[offset * Molsize],
               &Type[offset * Molsize],
               size*sizeof(int), cudaMemcpyHostToDevice);
    /*
    cudaMemcpy(&Sim.ConfE[offset],
               &HostConfE[offset],
               NMol*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(&Sim.ConfOverlap[offset],
               &HostConfOverlap[offset],
               NMol*sizeof(bool), cudaMemcpyHostToDevice);
    */
    unsigned int NThread = 128;
    Framework_Adsorbate_VDW_Wrapper<<<NMol, NThread, NThread * sizeof(double)>>>(Sim, offset);
    cudaMemcpy(&HostConfE[offset],
               &Sim.ConfE[offset],
               NMol*sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&HostConfOverlap[offset],
               &Sim.ConfOverlap[offset],
               NMol*sizeof(bool), cudaMemcpyDeviceToHost);
}

void Count_Config_Overlap(unsigned int start_NMol, unsigned int end_NMol, unsigned int Molsize, std::vector<unsigned int>& NonOverlapConfig, double3* ads, double* HostConfE, bool* HostConfOverlap, unsigned int& OverlapCount)
{
  for(unsigned int conf = start_NMol; conf < end_NMol; conf++)
  {
    if(conf < (start_NMol + 3))
    {
      for(unsigned int atom = 0; atom < Molsize; atom++)
        printf("Conf %zu, atom %zu, pos: %.5f %.5f %.5f\n", conf, atom, ads[atom + conf * Molsize].x, ads[atom + conf * Molsize].y, ads[atom + conf * Molsize].z);
        printf("ConfE: %.5f\n", HostConfE[conf]);
    }
    if(HostConfOverlap[conf])
    { OverlapCount ++; }
    else {NonOverlapConfig.push_back(conf);}
    //printf("ConfE: %.5f, %s\n", HostConfE[conf], HostConfOverlap[conf] ? "Overlap!" : "Not Overlap!");
  }
}

void Generate_Canonical_Config_based_on_Existed_Config(device_atom& Sim, unsigned int Seed_Start, unsigned int NMol, unsigned int Seed_NMol, unsigned int Need_NMol, double3* ads, std::vector<double3>& Distance, unsigned int Molsize, /*double3 abc, */double* Charge, int* Type, std::vector<double>& MolCharge, std::vector<int>& MolType, double* HostConfE, bool* HostConfOverlap)
{
    unsigned int Moves = Need_NMol / Seed_NMol; if(Need_NMol % Seed_NMol > 0) Moves++;
    unsigned int Generated_NMol = NMol - Need_NMol;
    printf("Generated_NMol = %zu, Seed: %zu, Need_NMol: %zu\n", Generated_NMol, Seed_NMol, Need_NMol);

    printf("Need to perform %zu moves for each non-overlap config!\n", Moves); //throw std::runtime_error("BREAK!!!!!");
    unsigned int new_count = 0;
    for(unsigned int mol = 0; mol < Seed_NMol; mol++)
    {
      for(unsigned int move = 0; move < Moves; move++)
      {
        unsigned int current_conf =  + new_count; //location to write to new conf//
        unsigned int from = current_conf - 1;
        if(move == 0) from = Seed_Start + mol;
        if(new_count >= Need_NMol) continue;

        double3 RANDOM = {Get_Uniform_Random(), Get_Uniform_Random(), Get_Uniform_Random()};
        int MoveType = TRANSLATION;
        if(Get_Uniform_Random() > 0.5) MoveType = ROTATION;
        Generate_Ads_Canonical_Locations(ads, Distance.data(), from, current_conf, Molsize, RANDOM, /*abc,*/ Charge, Type, MolCharge.data(), MolType.data(), MoveType);
        new_count ++;
      }
    }
    Calculate_Config_Energy(Sim, ads, Charge, Type, HostConfE, HostConfOverlap, Need_NMol, Molsize, Generated_NMol);
}

void Move_To_Generate_Config(unsigned int step, device_atom& Sim, unsigned int Insertion_NMol, unsigned int Canonical_NMol, unsigned int NMol, double3* ads, std::vector<double3>& Distance, unsigned int Molsize, double* Charge, int* Type, std::vector<double>& MolCharge, std::vector<int>& MolType, double* HostConfE, bool* HostConfOverlap, std::vector<unsigned int>& NonOverlapConfig)
{
    unsigned int counter = Insertion_NMol;
    unsigned int Attractive_counter = 0;
    for(unsigned int mol = 0; mol < Canonical_NMol; mol++)
    {
      unsigned int current_conf = Insertion_NMol + mol;
      if(HostConfE[current_conf] < -1000.0 && !HostConfOverlap[current_conf])
      {
        //Write them to ads, overwrite the canonical configs//
        //AttractiveE.push_back(HostConfE[current_conf]);
        Attractive_counter ++;
        HostConfE[counter] = HostConfE[current_conf];
        HostConfOverlap[counter] = HostConfOverlap[current_conf];
        for(unsigned int atom = 0; atom < Molsize; atom++)
        {
          //AttractiveConfig.push_back(ads[current_conf * Molsize + atom]);
          ads[counter * Molsize + atom] = ads[current_conf * Molsize + atom];

        }
        counter ++;
      }
    }

    cudaMemcpy(&Sim.Confpos[Insertion_NMol * Molsize],
               &ads[Insertion_NMol * Molsize],
               Attractive_counter*Molsize*sizeof(double3), cudaMemcpyHostToDevice);

    cudaMemcpy(&Sim.ConfE[Insertion_NMol],
               &HostConfE[Insertion_NMol],
               Attractive_counter*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(&Sim.ConfOverlap[Insertion_NMol],
               &HostConfOverlap[Insertion_NMol],
               Attractive_counter*sizeof(bool), cudaMemcpyHostToDevice);

    printf("There are %zu canonical configs with attractive energies\n", Attractive_counter);
    printf("Step %zu: Regenerate configs\n", step);
    unsigned int Attractive_Canonical_NMol = Attractive_counter;
    unsigned int Generated_NMol = Insertion_NMol + Attractive_Canonical_NMol;
    unsigned int OverlapCount = 0;
    Count_Config_Overlap(Insertion_NMol, Generated_NMol, Molsize, NonOverlapConfig, ads, HostConfE, HostConfOverlap, OverlapCount);
    printf("Step %zu: There are %zu Overlaps for the newly copied canonical NMol\n", step, OverlapCount);

    unsigned int Need_NMol = NMol - Generated_NMol;
    unsigned int Seed_NMol = Attractive_Canonical_NMol;
    Generate_Canonical_Config_based_on_Existed_Config(Sim, Insertion_NMol, NMol, Seed_NMol, Need_NMol, ads, Distance, Molsize, Charge, Type, MolCharge, MolType, HostConfE, HostConfOverlap);
    OverlapCount = 0;
    Count_Config_Overlap(0, NMol, Molsize, NonOverlapConfig, ads, HostConfE, HostConfOverlap, OverlapCount);
    printf("Step %zu: There are %zu Overlaps for total_NMol\n", step, OverlapCount);
}
__global__ void CopyConfValues(device_atom& Sim_to, device_atom& Sim_from, unsigned int Molsize, unsigned int TotalMol)
{
  unsigned int Mol = blockIdx.x * blockDim.x + threadIdx.x;
  if(Mol < TotalMol)
  {
    for(unsigned int atom = 0; atom < Molsize; atom++)
      Sim_to.Confpos[Mol * Molsize + atom] = Sim_from.Confpos[Mol * Molsize + atom];
    Sim_to.ConfE[Mol] = Sim_from.ConfE[Mol];
    Sim_to.ConfOverlap[Mol] = Sim_from.ConfOverlap[Mol];
  }
}
//Sort energy and apply to positions//

static inline void Prepare_ADS_Config(std::vector<host_atom>& Host_system, device_atom*& Sims, unsigned int PRE_SIZE)
{
  double start = omp_get_wtime();
  std::vector<std::string>ComputedFrameworks;
  std::vector<unsigned int>ComputedSystem;
  for(unsigned int i = 0; i < Host_system.size(); i++)
  {
    unsigned int NMol = PRE_SIZE;
    double Insertion_Ratio = 0.5; //Insertion divided total//
    unsigned int Molsize = Host_system[i].Template_pos[1].size();
    unsigned int totalsize = NMol * Molsize;
    
    double3* ads; ads = (double3*) malloc(totalsize * sizeof(double3));
    double* Charge; Charge = (double*) malloc(totalsize * sizeof(double));
    int* Type; Type = (int*) malloc(totalsize * sizeof(int));
    double* HostConfE; HostConfE = (double*) malloc(NMol* sizeof(double));
    bool* HostConfOverlap; HostConfOverlap = (bool*) malloc(NMol* sizeof(bool));

    std::string CurrentFramework = Host_system[i].Framework;
    auto it = std::find(ComputedFrameworks.begin(), ComputedFrameworks.end(), CurrentFramework);
    if(it != ComputedFrameworks.end())
    {
      unsigned int list_index = it - ComputedFrameworks.begin();
      unsigned int From_index = ComputedSystem[list_index];

      cudaMalloc(&Sims[i].Confpos, totalsize*sizeof(double3));
      cudaMalloc(&Sims[i].Confcharge, totalsize*sizeof(double));
      cudaMalloc(&Sims[i].ConfType, totalsize*sizeof(int));
      cudaMalloc(&Sims[i].ConfE, NMol*sizeof(double));
      cudaMalloc(&Sims[i].ConfOverlap, NMol*sizeof(bool));
      unsigned int NBLOCK = 1;
      unsigned int NTHREAD= 128;
      Setup_threadblock(NMol, &NBLOCK, &NTHREAD);
      printf("%s found, using %zu blocks and %zu threads\n", CurrentFramework.c_str(), NBLOCK, NTHREAD);
      CopyConfValues<<<NBLOCK, NTHREAD>>>(Sims[i], Sims[From_index], Molsize, NMol);
      Sims[i].Insertion_NMol = Sims[From_index].Insertion_NMol;
      Sims[i].Canonical_NMol = Sims[From_index].Canonical_NMol;
      continue;
    }
    ComputedFrameworks.push_back(CurrentFramework);
    ComputedSystem.push_back(i);

    std::vector<double3>Distance(Molsize);
    std::vector<double>MolCharge(Molsize);
    std::vector<int>MolType(Molsize);
    for(unsigned int j = 0; j < Molsize; j++)
    {
      Distance[j] = Host_system[i].Template_pos[1][j] - Host_system[i].Template_pos[1][0];
      MolCharge[j]= Host_system[i].Template_Charge[1][j];
      MolType[j]  = Host_system[i].Template_Type[1][j];
      printf("atom: %zu, Distance: %.5f\n", j, Distance[j]);
    }
    double3 abc = {Host_system[i].Cell[0], Host_system[i].Cell[4], Host_system[i].Cell[8]};
    //First step, generate half of NMol for insertion configurations//
    //Get the non-overlapping ones//
    unsigned int Insertion_NMol = (unsigned int) NMol * Insertion_Ratio;
    Sims[i].Insertion_NMol = Insertion_NMol;
    Sims[i].Canonical_NMol = NMol - Insertion_NMol;
    for(unsigned int j = 0; j < Insertion_NMol; j++)
    {
      double3 RANDOM = {Get_Uniform_Random(), Get_Uniform_Random(), Get_Uniform_Random()};
      //Generate_Ads_Locations(double3* ads, double3* Vec, unsigned int& ads_idx, unsigned int& Molsize, double3 RANDOM, double3 abc, double* Charge, int* Type, double* Template_Charge, int* Template_Type)
      Generate_Ads_Insertion_Locations(ads, Distance.data(), j, Molsize, RANDOM, abc, Charge, Type, MolCharge.data(), MolType.data());
      //printf("Generating config for molecule %d\n", j);
    }
    cudaMalloc(&Sims[i].Confpos, totalsize*sizeof(double3));
    cudaMalloc(&Sims[i].Confcharge, totalsize*sizeof(double));
    cudaMalloc(&Sims[i].ConfType, totalsize*sizeof(int));
    cudaMalloc(&Sims[i].ConfE, NMol*sizeof(double));
    cudaMalloc(&Sims[i].ConfOverlap, NMol*sizeof(bool));

    Calculate_Config_Energy(Sims[i], ads, Charge, Type, HostConfE, HostConfOverlap, Insertion_NMol, Molsize, 0);
    unsigned int OverlapCount = 0;
    std::vector<unsigned int>NonOverlapConfig;

    Count_Config_Overlap(0, Insertion_NMol, Molsize, NonOverlapConfig, ads, HostConfE, HostConfOverlap, OverlapCount);
    printf("There are %zu Overlaps for Insertion_NMol\n", OverlapCount);
    unsigned int InsertionOverlap = OverlapCount;
    ///////////////
    //Second Step//
    ///////////////
    // generate some translation/rotation configs from the non-overlap insertion configs //
    unsigned int Canonical_NMol = NMol - Insertion_NMol;
    unsigned int Non_Overlap = Insertion_NMol - OverlapCount;
    unsigned int Moves = Canonical_NMol / Non_Overlap; if(Canonical_NMol % Non_Overlap > 0) Moves++;
    printf("Need to perform %zu moves for each non-overlap config!\n", Moves);
    unsigned int Canonical_count = 0;
    for(unsigned int mol = 0; mol < NonOverlapConfig.size(); mol++)
    {
      for(unsigned int move = 0; move < Moves; move++)
      {
        unsigned int current_conf = Insertion_NMol + Canonical_count; //location to write to new conf//
        unsigned int from = current_conf - 1;
        if(move == 0) from = NonOverlapConfig[mol];
        if(Canonical_count >= Canonical_NMol) continue;

        double3 RANDOM = {Get_Uniform_Random(), Get_Uniform_Random(), Get_Uniform_Random()};
        int MoveType = TRANSLATION;
        if(Get_Uniform_Random() > 0.5) MoveType = ROTATION;
        Generate_Ads_Canonical_Locations(ads, Distance.data(), from, current_conf, Molsize, RANDOM, /*abc, */Charge, Type, MolCharge.data(), MolType.data(), MoveType);
        if(mol == 999)
        {
          std::string MOVE = "TRANSLATION";
          if(MoveType == ROTATION) MOVE = "ROTATION";
          printf("MoveType: %s\n", MOVE.c_str());
          for(unsigned int atom = 0; atom < Molsize; atom++)
          printf("from %zu, to %zu, atom %zu, pos: %.5f %.5f %.5f\n", from, current_conf, atom, ads[atom + current_conf * Molsize].x, ads[atom + current_conf * Molsize].y, ads[atom + current_conf * Molsize].z);
        }
        Canonical_count ++;
      }
    }
    //Calculate energy//
    Calculate_Config_Energy(Sims[i], ads, Charge, Type, HostConfE, HostConfOverlap, Canonical_NMol, Molsize, Insertion_NMol);
    //OverlapCount = 0;
    Count_Config_Overlap(0, NMol, Molsize, NonOverlapConfig, ads, HostConfE, HostConfOverlap, OverlapCount);
    printf("Step 2: There are %zu Overlaps for total_NMol\n", OverlapCount);

    //For the canonical moves, get the non-zero configs//
    std::vector<double>AttractiveE;
    std::vector<double3>AttractiveConfig;
    unsigned int counter = Insertion_NMol;
    for(unsigned int mol = 0; mol < Canonical_NMol; mol++)
    {
      unsigned int current_conf = Insertion_NMol + mol;
      if(HostConfE[current_conf] < -1000.0 && !HostConfOverlap[current_conf]) 
      {
        //Write them to ads, overwrite the canonical configs//
        AttractiveE.push_back(HostConfE[current_conf]);
        HostConfE[counter] = HostConfE[current_conf];
        HostConfOverlap[counter] = HostConfOverlap[current_conf];
        for(unsigned int atom = 0; atom < Molsize; atom++) 
        {
          AttractiveConfig.push_back(ads[current_conf * Molsize + atom]);
          ads[counter * Molsize + atom] = ads[current_conf * Molsize + atom];
         
        }
        counter ++;
      }
    }
    cudaMemcpy(&Sims[i].Confpos[Insertion_NMol * Molsize],
               &ads[Insertion_NMol * Molsize],
               AttractiveE.size() *Molsize*sizeof(double3), cudaMemcpyHostToDevice);
    cudaMemcpy(&Sims[i].ConfE[Insertion_NMol],
               &HostConfE[Insertion_NMol],
               AttractiveE.size()*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(&Sims[i].ConfOverlap[Insertion_NMol],
               &HostConfOverlap[Insertion_NMol],
               AttractiveE.size()*sizeof(bool), cudaMemcpyHostToDevice);

    printf("There are %zu canonical configs with attractive energies\n", AttractiveE.size());
    printf("Step 3: Regenerate configs\n");
    unsigned int Attractive_Canonical_NMol = AttractiveE.size();
    unsigned int Generated_NMol = Insertion_NMol + Attractive_Canonical_NMol;
    OverlapCount = 0;
    Count_Config_Overlap(Insertion_NMol, Generated_NMol, Molsize, NonOverlapConfig, ads, HostConfE, HostConfOverlap, OverlapCount);
    printf("Step 3: There are %zu Overlaps for the newly copied canonical NMol\n", OverlapCount);

    //Recalculate canonical configs//

    unsigned int Need_NMol = NMol - Generated_NMol;
    unsigned int Seed_NMol = Attractive_Canonical_NMol;
    Generate_Canonical_Config_based_on_Existed_Config(Sims[i], Insertion_NMol, NMol, Seed_NMol, Need_NMol, ads, Distance, Molsize, Charge, Type, MolCharge, MolType, HostConfE, HostConfOverlap);
    OverlapCount = InsertionOverlap;
    Count_Config_Overlap(Insertion_NMol, NMol, Molsize, NonOverlapConfig, ads, HostConfE, HostConfOverlap, OverlapCount);
    printf("Step 3: There are %zu Overlaps for total_NMol\n", OverlapCount);

    //Step 4//
    
    for(unsigned int step = 4; step < 8; step++)
    Move_To_Generate_Config(step, Sims[i], Insertion_NMol, Canonical_NMol, NMol, ads, Distance, Molsize, Charge, Type, MolCharge, MolType, HostConfE, HostConfOverlap, NonOverlapConfig);
  
     
    cudaMemcpy(&HostConfE[0],
               &Sims[i].ConfE[0],
               NMol*sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&HostConfOverlap[0],
               &Sims[i].ConfOverlap[0],
               NMol*sizeof(bool), cudaMemcpyDeviceToHost);
 
    OverlapCount = 0;
    Count_Config_Overlap(Insertion_NMol, NMol, Molsize, NonOverlapConfig, ads, HostConfE, HostConfOverlap, OverlapCount);
    printf("Canonical Move has %zu overlaps!\n", OverlapCount);
    unsigned int total_overlap = 0;
    for(unsigned int CONFIG = Insertion_NMol; CONFIG < NMol; CONFIG++)
    {
      if(HostConfOverlap[CONFIG])
      {
        printf("%zu in canonical configs has overlap\n", CONFIG); total_overlap ++;
      }
      if(HostConfE[CONFIG] == 100000000.00000)
        printf("%zu config has overlapping E\n", CONFIG);
    }
    
    printf("There are %zu overlaps in %zu configs\n", total_overlap, NMol);
  }
  double Program_end   = omp_get_wtime() - start;
  printf("Prepare Config took %.5f secs\n", Program_end);
}
