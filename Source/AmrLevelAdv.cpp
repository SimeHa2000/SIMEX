#include <AMReX_VisMF.H>
#include <AMReX_TagBox.H>
#include <AMReX_ParmParse.H>
#include <AMReX_GpuMemory.H>

#include "AmrLevelAdv.H"
#include "Src_K/tagging_K.H"
#include "System/Euler.H"
#include "FluxMethods/HLLC.H"
#include "FluxMethods/IMEX.H"
#include "FluxMethods/Reconstruction.H"
#include "BoundaryConditions.H"
#include "Prob.H"
#include "System/Viscous.H"
#include "method.H"


using namespace amrex;

int      AmrLevelAdv::verbose         = 0;
Real     AmrLevelAdv::cfl             = 0.9;  // Default value - can be overwritten in settings file
int      AmrLevelAdv::do_reflux       = 1;

Real      AmrLevelAdv::Gamma       = 1.4;  // Default value - can be overwritten in settings file

int      AmrLevelAdv::NUM_GROW        = 2;  // number of ghost cells

// Mechanism for getting code to work on GPU
ProbParm* AmrLevelAdv::h_prob_parm = nullptr;
ProbParm* AmrLevelAdv::d_prob_parm = nullptr;

// Parameters for mesh refinement
int      AmrLevelAdv::max_phierr_lev  = -1;
int      AmrLevelAdv::max_phigrad_lev = -1;
Vector<Real> AmrLevelAdv::phierr;
Vector<Real> AmrLevelAdv::phigrad;

//Method 
method    AmrLevelAdv::numMethod;
int   AmrLevelAdv::reconstruct = 0;
int AmrLevelAdv::viscous = 0; // Default value for viscous term, can be set in settings file

externalBC AmrLevelAdv::externalBCtype = transmissive; // Default boundary condition type

/**
 * Default constructor.  Builds invalid object.
 */
AmrLevelAdv::AmrLevelAdv () = default;

/**
 * The basic constructor.
 */
AmrLevelAdv::AmrLevelAdv (Amr&            papa,
                          int             lev,
                          const Geometry& level_geom,
                          const BoxArray& bl,
                          const DistributionMapping& dm,
                          Real            time)
    :
    AmrLevel(papa,lev,level_geom,bl,dm,time)
{
    if (level > 0 && do_reflux) {
      // Flux registers store fluxes at patch boundaries to ensure fluxes are conservative between AMR levels
      // Flux registers are only required if AMR is actually used, and if flux fix up is being done (recommended)
        flux_reg = std::make_unique<FluxRegister>(grids,dmap,crse_ratio,level,NUM_STATE);
    }
}

/**
 * The destructor.
 */
AmrLevelAdv::~AmrLevelAdv () = default;

/**
 * Restart from a checkpoint file.
 */
// AMReX can save simultion state such that if the code crashes, it
// can be restarted, from the last checkpoint output (i.e. hhalfway
// through the simulation) with different settings files parameters if
// necessary (e.g. you might change the final time to output at the
// point of the crash, and investigate what is happening).
void
AmrLevelAdv::restart (Amr&          papa,
                      std::istream& is,
                      bool          bReadSpecial)
{
    AmrLevel::restart(papa,is,bReadSpecial);

    if (level > 0 && do_reflux) {
        flux_reg = std::make_unique<FluxRegister>(grids,dmap,crse_ratio,level,NUM_STATE);
    }
}

/**
 * Write a checkpoint file.
 */
void
AmrLevelAdv::checkPoint (const std::string& dir,
                         std::ostream&      os,
                         VisMF::How         how,
                         bool               dump_old)
{
    AmrLevel::checkPoint(dir, os, how, dump_old);
}

/**
 * Write a plotfile to specified directory.
 */
// Default output format is handled automatically by AMReX, and is well parallelised
void
AmrLevelAdv::writePlotFile (const std::string& dir,
                             std::ostream&      os,
                            VisMF::How         how)
{

    AmrLevel::writePlotFile (dir,os,how);

}

/**
 * Define data descriptors.
 */
// This is how the variables in a simulation are defined.  In the case
// of the advection equation, a single variable, phi, is defined.
void
AmrLevelAdv::variableSetUp ()
{
  BL_ASSERT(desc_lst.size() == 0);
  
  // Initialize struct containing problem-specific variables
  h_prob_parm = new ProbParm{};
  d_prob_parm = (ProbParm*)The_Arena()->alloc(sizeof(ProbParm));
  
  // A function which contains all processing of the settings file,
  // setting up initial data, choice of numerical methods and
  // boundary conditions
  read_params();

  const int storedGhostZones = 0;

  //fetch method 
  ParmParse pp("num");
  std::string method, externalBC;
  pp.get("method", method);
  pp.query("externalBC", externalBC);
  
  pp.query("viscous", viscous);

  numMethod = methodNameString(method);
  externalBCtype = externalBCNameString(externalBC);

  pp.query("reconstruction", reconstruct);


  // Setting up a container for a variable, or vector of variables:
  // cons_Type: Enumerator for this variable type
  // IndexType::TheCellType(): AMReX can support cell-centred and vertex-centred variables (cell centred here)
  // StateDescriptor::Point: Data can be a point in time, or an interval over time (point here)
  // storedGhostZones: Ghost zones can be stored (e.g. for output).  Generally set to zero.
  // NUM_STATE: Number of variables in the variable vector (1 in the case of advection equation)
  // cell_cons_interp: Controls interpolation between levels - cons_interp is good for finite volume
  desc_lst.addDescriptor(cons_Type,IndexType::TheCellType(),
			 StateDescriptor::Point,storedGhostZones,NUM_STATE,
			 &cell_cons_interp);
  
  if (numMethod == IMEX){
  desc_lst.addDescriptor(picard_Type,IndexType::TheCellType(),
         StateDescriptor::Point,storedGhostZones,NUM_STATE+1,
         &cell_cons_interp);
  }

  // if (viscous == 1){
  //   desc_lst.addDescriptor(viscous_Type,IndexType::TheCellType(),
  //          StateDescriptor::Point,storedGhostZones,3,
  //          &cell_cons_interp);
  //   } // visc terms: 

  
  //Set up boundary conditions, all boundaries can be set
  //independently, including for individual variables, but lo (left) and hi (right) are useful ways to
  //store them, for consistent access notation for the boundary
  //locations
  int lo_bc[BL_SPACEDIM];
  int hi_bc[BL_SPACEDIM];

  if(externalBCtype == transmissive or
    externalBCtype == compressibleMixingLayer)
  {
   // AMReX has pre-set BCs, including periodic (int_dir) and transmissive (foextrap)
   for (int i = 0; i < BL_SPACEDIM; ++i) 
   {
    lo_bc[i] = hi_bc[i] = BCType::foextrap;   // transmissive boundaries
   }
  }

  else if(externalBCtype == periodic)
  {
   for (int i = 0; i < BL_SPACEDIM; ++i) 
    {
      lo_bc[i] = hi_bc[i] = BCType::int_dir;
    }

  }

  else if(externalBCtype == transXperY)
  {
   lo_bc[0] = hi_bc[0] = BCType::foextrap;
   lo_bc[1] = hi_bc[1] = BCType::int_dir;
  }


  else if(externalBCtype == gresho)
  {
    // Gresho and compressible mixing layer problems require Dirichlet BCs
    for (int i = 0; i < BL_SPACEDIM; ++i) 
    {
      lo_bc[i] = hi_bc[i] = BCType::ext_dir; // external Dirichlet boundaries
    }
  }


  // Object for storing all the boundary conditions
  BCRec bc(lo_bc, hi_bc);

  // BndryFunc: Function for setting boundary conditions.  For basic
  // BCs, AMReX can handle these automatically; nullfill means that
  // nothing unusual is happening, which is fine for transmissive,
  // periodic and reflective conditions, but if Dirichlet or other
  // complex boundaries are required, this will be replaced with a
  // boundary condition function you have written
  StateDescriptor::BndryFunc bndryfunc(nullfill);
  // Make sure that the GPU is happy
  bndryfunc.setRunOnGPU(true);  // I promise the bc function will launch gpu kernels.
  
  // Set up variable-specific information; needs to be done for each variable in NUM_STATE
  // cons_Type: Enumerator for the variable type being set
  // 0: Position of the variable in the variable vector.  Single variable for advection.
  // phi: Name of the variable - appears in output to identify what is being plotted
  // bc: Boundary condition object for this variable (defined above)
  // bndryfunc: The boundary condition function set above

  #if (AMREX_SPACEDIM == 1)
  desc_lst.setComponent(cons_Type, 0, "rho", bc,
      bndryfunc);
  desc_lst.setComponent(cons_Type, 1, "momX", bc,
      bndryfunc);
  desc_lst.setComponent(cons_Type, 2, "E", bc,
      bndryfunc);
  #endif

  #if (AMREX_SPACEDIM == 2)
  desc_lst.setComponent(cons_Type, 0, "rho", bc,
			bndryfunc);
  desc_lst.setComponent(cons_Type, 1, "momX", bc,
      bndryfunc);
  desc_lst.setComponent(cons_Type, 2, "momY", bc,
      bndryfunc);
  desc_lst.setComponent(cons_Type, 3, "E", bc,
      bndryfunc);
  #endif

  #if (AMREX_SPACEDIM == 3)
  desc_lst.setComponent(cons_Type, 0, "rho", bc,
			bndryfunc);
  desc_lst.setComponent(cons_Type, 1, "momX", bc,
      bndryfunc);
  desc_lst.setComponent(cons_Type, 2, "momY", bc,
      bndryfunc);
  desc_lst.setComponent(cons_Type, 3, "momZ", bc,
      bndryfunc);
  desc_lst.setComponent(cons_Type, 4, "E", bc,
      bndryfunc);
  #endif

  if(numMethod == IMEX)
  {
    // Set up the picard variables
    #if (AMREX_SPACEDIM == 1)
    desc_lst.setComponent(picard_Type, 0, "picardPressure", bc,
      bndryfunc);
    desc_lst.setComponent(picard_Type, 1, "picardMomentumX", bc,
      bndryfunc);
    desc_lst.setComponent(picard_Type, 2, "picardKE", bc,
      bndryfunc);
    desc_lst.setComponent(picard_Type, 3, "picardEnthalpy", bc,
      bndryfunc);
    #endif

    #if (AMREX_SPACEDIM == 2)
    desc_lst.setComponent(picard_Type, 0, "picardPressure", bc,
      bndryfunc);
    desc_lst.setComponent(picard_Type, 1, "picardMomentumX", bc,
      bndryfunc);
    desc_lst.setComponent(picard_Type, 2, "picardMomentumY", bc,
      bndryfunc);
    desc_lst.setComponent(picard_Type, 3, "picardKE", bc,
      bndryfunc);
    desc_lst.setComponent(picard_Type, 4, "picardEnthalpy", bc,
      bndryfunc);
    #endif

    #if (AMREX_SPACEDIM == 3)
    desc_lst.setComponent(picard_Type, 0, "picardPressure", bc,
      bndryfunc);
    desc_lst.setComponent(picard_Type, 1, "picardMomentumX", bc,
      bndryfunc);
    desc_lst.setComponent(picard_Type, 2, "picardMomentumY", bc,
      bndryfunc);
    desc_lst.setComponent(picard_Type, 3, "picardMomentumY", bc,
      bndryfunc);
    desc_lst.setComponent(picard_Type, 4, "picardKE", bc,
      bndryfunc);
    desc_lst.setComponent(picard_Type, 5, "picardEnthalpy", bc,
      bndryfunc);
    #endif
  }

}

/**
 * Cleanup data descriptors at end of run.
 */
void
AmrLevelAdv::variableCleanUp ()
{
    desc_lst.clear();

    // Delete structs containing problem-specific parameters
    delete h_prob_parm;
    // This relates to freeing parameters on the GPU too
    The_Arena()->free(d_prob_parm);
}

/**
 * Initialize grid data at problem start-up.
 */
void
AmrLevelAdv::initData ()
{
  // amrex::Print works like std::cout, but in parallel only prints
  // from the root processor
  if (verbose) {
    amrex::Print() << "Initializing the data at level " << level << std::endl;
  }

  // GpuArrays are fixed size vectors which can be used on GPU
  // The geom object contains a lot of information about the grid, including dx...
  const GpuArray<Real, AMREX_SPACEDIM> dx = geom.CellSizeArray();
  // ... and ProbLoArray - the physical coordinates of the start of the domain
  const GpuArray<Real, AMREX_SPACEDIM> prob_lo = geom.ProbLoArray();

  ParmParse pp("prob");
  pp.query("adiabatic", Gamma);

  // Create a local multifab which can store the initial data, and set
  // it as the global 'new_data' (i.e. data at the current time level)
  MultiFab& S_new = get_new_data(cons_Type);

  const Real cur_time_in = state[cons_Type].curTime();

  //initdata(S_new, geom, Gamma);
  initdata_timedependent(S_new, geom, Gamma, cur_time_in);
  AMREX_ASSERT(!S_new.contains_nan());


  if (verbose) {
    amrex::Print() << "Done initializing the level " << level
		   << " data " << std::endl;
  }
}

/**
 * Initialize data on this level from another AmrLevelAdv (during regrid).
 */
// These are standard AMReX commands which are unlikely to need altering
void
AmrLevelAdv::init (AmrLevel &old)
{
  auto* oldlev = (AmrLevelAdv*) &old;

  //
  // Create new grid data by fillpatching from old.
  //
  Real dt_new    = parent->dtLevel(level);
  Real cur_time  = oldlev->state[cons_Type].curTime();
  Real prev_time = oldlev->state[cons_Type].prevTime();
  Real dt_old    = cur_time - prev_time;
  setTimeLevel(cur_time,dt_old,dt_new);

  MultiFab& S_new = get_new_data(cons_Type);

  const int zeroGhosts = 0;
  // FillPatch takes the data from the first argument (which contains
  // all patches at a refinement level) and fills (copies) the
  // appropriate data onto the patch specified by the second argument:
  // old: Source data
  // S_new: destination data
  // zeroGhosts: If this is non-zero, ghost zones could be filled too - not needed for init routines
  // cur_time: AMReX can attempt interpolation if a different time is specified - not recommended for advection eq.
  // cons_Type: Specify the type of data being set
  // 0: This is the first data index that is to be copied
  // NUM_STATE: This is the number of states to be copied
    FillPatch(old, S_new, zeroGhosts, cur_time, cons_Type, 0, NUM_STATE);

  // Note: In this example above, the all states in cons_Type (which is
  // only 1 to start with) are being copied.  However, the FillPatch
  // command could be used to create a velocity vector from a
  // primitive variable vector.  In this case, the `0' argument is
  // replaced with the position of the first velocity component in the
  // primitive variable vector, and the NUM_STATE arguement with the
  // dimensionality - this argument is the number of variables that
  // are being filled/copied, and NOT the position of the final
  // component in e.g. the primitive variable vector.
}


/**
 * Initialize data on this level after regridding if old level did not previously exist
 */
// These are standard AMReX commands which are unlikely to need altering

void
AmrLevelAdv::init ()
{
  Real dt        = parent->dtLevel(level);
  Real cur_time  = getLevel(level-1).state[cons_Type].curTime();
  Real prev_time = getLevel(level-1).state[cons_Type].prevTime();

  Real dt_old = (cur_time - prev_time)/(Real)parent->MaxRefRatio(level-1);

  setTimeLevel(cur_time,dt_old,dt);
  MultiFab& S_new = get_new_data(cons_Type);

  const int zeroGhosts = 0;
  // See first init function for documentation
  // Only difference is that because the patch didn't previously exist, there is no
  // 'old' entry (instead the function will interpolate from the coarse level)
  FillCoarsePatch(S_new, zeroGhosts, cur_time, cons_Type, 0, NUM_STATE);
}

/**
 * Advance grids at this level in time.
 */
//  This function is the one that actually calls the flux functions.
Real
AmrLevelAdv::advance (Real time,
                      Real dt,
                      int  iteration,
                      int  /*ncycle*/)
{
  MultiFab& S_mm = get_new_data(cons_Type);

  // Note that some useful commands exist - the maximum and minumum
  // values on the current level can be computed directly - here the
  // max and min of variable 0 are being calculated, and output.
  Real maxval = S_mm.max(0);
  Real minval = S_mm.min(0);
  amrex::Print() << "phi max = " << maxval << ", min = " << minval  << std::endl;

  // This ensures that all data computed last time step is moved from
  // `new' data to `old data' - this should not need changing If more
  // than one type of data were declared in variableSetUp(), then the
  // loop ensures that all of it is updated appropriately
  for (int k = 0; k < NUM_STATE_TYPE; k++) {

    if (k == picard_Type)
            continue;

    state[k].allocOldData();
    state[k].swapTimeLevels(dt);
  }

  MultiFab& S_new = get_new_data(cons_Type);

  const Real prev_time = state[cons_Type].prevTime();
  const Real cur_time = state[cons_Type].curTime();
  const Real ctr_time = 0.5*(prev_time + cur_time);

  GpuArray<Real,AMREX_SPACEDIM> dx = geom.CellSizeArray();
  GpuArray<Real,AMREX_SPACEDIM> prob_lo = geom.ProbLoArray();

  //
  // Get pointers to Flux registers, or set pointer to zero if not there.
  //
  FluxRegister *fine    = nullptr;
  FluxRegister *current = nullptr;

  int finest_level = parent->finestLevel();

  // If we are not on the finest level, fluxes may need correcting
  // from those from finer levels.  To start this process, we set the
  // flux register values to zero
  if (do_reflux && level < finest_level) {
    fine = &getFluxReg(level+1);
    fine->setVal(0.0);
  }

  // If we are not on the coarsest level, the fluxes are going to be
  // used to correct those on coarser levels.  We get the appropriate
  // flux level to include our fluxes within
  if (do_reflux && level > 0) {
    current = &getFluxReg(level);
  }

  // Set up a dimensional multifab that will contain the fluxes
  //MultiFab fluxes[BL_SPACEDIM];
  Array<MultiFab, AMREX_SPACEDIM> fluxes;
  // Define the appropriate size for the flux MultiFab.
  // Fluxes are defined at cell faces - this is taken care of by the
  // surroundingNodes(j) command, ensuring the size of the flux
  // storage is increased by 1 cell in the direction of the flux.
  // This is only needed if refluxing is happening, otherwise fluxes
  // don't need to be stored, just used
  for (int j = 0; j < AMREX_SPACEDIM; j++)
  {
    BoxArray ba = S_new.boxArray();
    ba.surroundingNodes(j);
    fluxes[j].define(ba, dmap, NUM_STATE, 0);
  }

 
  // State with ghost cells - this is used to compute fluxes and perform the update.
  MultiFab Sborder(grids, dmap, NUM_STATE, NUM_GROW);
  const int   ncomp     = Sborder.nComp();
  // We use FillPatcher to do fillpatch here if we can
  // This is similar to the FillPatch function documented in init(), but takes care
  // of boundary conditions too
  FillPatcherFill(Sborder, 0, NUM_STATE, NUM_GROW, time, cons_Type, 0);

  if(numMethod == HLLC)
  {
    explicitAdvance(Sborder, S_new, fluxes, dt, dx, time);
  }

  else if(numMethod == IMEX)
  {
    //Setting up the picard variables
    MultiFab& picardVars = get_new_data(picard_Type);
    
    auto bc = get_state_data(cons_Type).descriptor()->getBCs();
    const int picard_ncomp = picardVars.nComp();

    MultiFab expSborder(grids, dmap, NUM_STATE, NUM_GROW);
    MultiFab picardSborder(grids, dmap, picard_ncomp, NUM_GROW);
    
    FillPatcherFill(expSborder, 0, NUM_STATE, NUM_GROW, time, cons_Type, 0);
    FillPatcherFill(picardSborder, 0, picard_ncomp, NUM_GROW, time, picard_Type, 0);

    //Reconstruction variables
    MultiFab SborderReconsL(grids, dmap, NUM_STATE, NUM_GROW);
    MultiFab SborderReconsR(grids, dmap, NUM_STATE, NUM_GROW);
  
    FillPatcherFill(SborderReconsL, 0, NUM_STATE, NUM_GROW, time, cons_Type, 0);
    FillPatcherFill(SborderReconsR, 0, NUM_STATE, NUM_GROW, time, cons_Type, 0);

    if(externalBCtype == gresho)
    {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        AMREX_SPACEDIM >= 2,
        "Gresho vortex requires AMREX_SPACEDIM to be at least 2!"
      );
      
      // Apply Gresho boundary conditions (Dirichlet)
      ApplyGreshoBC_2D(Sborder, geom, Gamma);
      ApplyGreshoBC_2D(expSborder, geom, Gamma);
    }
    

    if (reconstruct == 1) 
    {
      for( int d = 0; d < AMREX_SPACEDIM; ++d)
      {
        // Reconstruct the data at the cell edges
        // This is a function that reconstructs the data at the cell edges, using the
        // appropriate reconstruction method (e.g. linear, minmod, etc.)
        
        linearReconstruct(expSborder, SborderReconsL, SborderReconsR, d);
      }

      SborderReconsL.FillBoundary(geom.periodicity());
      SborderReconsR.FillBoundary(geom.periodicity());

      amrex::FillDomainBoundary(SborderReconsL, geom, bc);
      amrex::FillDomainBoundary(SborderReconsR, geom, bc);

      if(externalBCtype == gresho)
      {
        AMREX_ASSERT(AMREX_SPACEDIM >= 2);
        
        // Apply Gresho boundary conditions (Dirichlet)
        ApplyGreshoBC_2D(SborderReconsL, geom, Gamma);
        ApplyGreshoBC_2D(SborderReconsR, geom, Gamma);
      }

      if(externalBCtype == compressibleMixingLayer)
      {
        AMREX_ASSERT(AMREX_SPACEDIM >= 2);
        
        // Apply compressible mixing layer boundary conditions
        CompressibleMixingLayer_BC(SborderReconsL, geom, Gamma,time);
        CompressibleMixingLayer_BC(SborderReconsR, geom, Gamma,time);
      }


      halfTimeStep(SborderReconsL, SborderReconsR, Gamma, dx[0], dt);

      for (MFIter mfi(Sborder); mfi.isValid(); ++mfi)
      {
    
        const Box& bxNodal = mfi.tilebox(); //this extends the edges 
        const auto& consArrReconsL = SborderReconsL.array(mfi);
        const auto& consArrReconsR = SborderReconsR.array(mfi);
        
        
        AMREX_D_TERM(
          const auto& FfluxArr = fluxes[0].array(mfi);,
          const auto& GfluxArr = fluxes[1].array(mfi);,
          const auto& WfluxArr = fluxes[2].array(mfi);
        );
        
        AMREX_D_TERM(
          getExplicitRusanovFluxRecons(bxNodal, FfluxArr, consArrReconsL, consArrReconsR, Gamma, 0);, //last int is dim direction
          getExplicitRusanovFluxRecons(bxNodal, GfluxArr, consArrReconsL, consArrReconsR, Gamma, 1);,
          getExplicitRusanovFluxRecons(bxNodal, WfluxArr, consArrReconsL, consArrReconsR, Gamma, 2);
        );
      }     
    }

    else{ //First order reconstruction
      
      for (MFIter mfi(Sborder); mfi.isValid(); ++mfi)
      {
        const Box& bxNodal = mfi.tilebox();
        
        const auto& consArr = Sborder.array(mfi);
        const auto& expArr = expSborder.array(mfi);
        
        AMREX_D_TERM(
          const auto& FfluxArr = fluxes[0].array(mfi);,
          const auto& GfluxArr = fluxes[1].array(mfi);,
          const auto& WfluxArr = fluxes[2].array(mfi);
        );
        
        AMREX_D_TERM(
          getExplicitRusanovFlux(bxNodal, FfluxArr, consArr, Gamma, 0);, //last int is dim direction
          getExplicitRusanovFlux(bxNodal, GfluxArr, consArr, Gamma, 1);,
          getExplicitRusanovFlux(bxNodal, WfluxArr, consArr, Gamma, 2);
        );
      }
    }
      

    // Update the solution with the computed fluxes
    for (MFIter mfi(expSborder); mfi.isValid(); ++mfi)
    {
      const Box& bx = mfi.validbox();
      
      const auto& consArr = Sborder.array(mfi);
      const auto& expArr = expSborder.array(mfi);
      
      AMREX_D_TERM(
        const auto& FfluxArr = fluxes[0].array(mfi);,
        const auto& GfluxArr = fluxes[1].array(mfi);,
        const auto& WfluxArr = fluxes[2].array(mfi);
      );


      ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
      {
        // Conservative update formula
        expArr(i,j,k,n) = consArr(i,j,k,n) +
                          AMREX_D_TERM
                          (
                          - dt/dx[0] * (FfluxArr(i+1, j, k, n) - FfluxArr(i,j,k,n)),
                          - dt/dx[1] * (GfluxArr(i, j+1, k, n) - GfluxArr(i,j,k,n)),
                          - dt/dx[2] * (WfluxArr(i, j, k+1, n) - WfluxArr(i,j,k,n))
                          );
      });
    }
    
    expSborder.FillBoundary(geom.periodicity());
    FillDomainBoundary(expSborder, geom, bc);

    Sborder.FillBoundary(geom.periodicity());
    FillDomainBoundary(Sborder, geom, bc);


    if(do_reflux)
    {
      for (int d = 0; d < AMREX_SPACEDIM; ++d)
      {
        Real scaleFactor = dt;
        for(int scaledir = 0; scaledir < amrex::SpaceDim; ++scaledir)
        {
          scaleFactor *= dx[scaledir];
        }
        // The mult function automatically multiplies entries in a multifab by a scalar
        // scaleFactor: The scalar to multiply by
        // 0: The first data index in the multifab to multiply
        // NUM_STATE:  The total number of data indices that will be multiplied
        
        fluxes[d].mult(scaleFactor, 0, NUM_STATE);
        
      }
    }



    // ++++++++++++++++++++++++++ Implicit update now begins ++++++++++++++++++++++++++++++++++
    
    Array<MultiFab, AMREX_SPACEDIM> enthOnFace;
    auto bcPicard = get_state_data(picard_Type).descriptor()->getBCs();

    picardSborder.FillBoundary(geom.periodicity());
    FillDomainBoundary(picardSborder, geom, bcPicard);

  
    //computing viscous terms: stress tensor (tau) and work done (phi)
    MultiFab viscousTerms(grids, dmap, NUM_STATE, 5); //0 - tau_xx, 1 - tau_xy, 2 - tau_yy, 3 - phi_x, 4 - phi_y
    //getViscousTerms(Sborder, expSborder, viscousTerms, dx, dmap);
    viscousTerms.FillBoundary(geom.periodicity());
    FillDomainBoundary(viscousTerms, geom, bc);
  
    




    if(externalBCtype == gresho)
    {
      AMREX_ASSERT(AMREX_SPACEDIM >= 2);
      ApplyGreshoBC_Picard(picardSborder, geom, Gamma);
    }
    
    // Picard iteration for implicit variables
    solvePicardVariables(Sborder, expSborder, picardSborder, Gamma, dt, geom, grids, dmap, bcPicard, finest_level, level, externalBCtype);
    


    picardSborder.FillBoundary(geom.periodicity());
    FillDomainBoundary(picardSborder, geom, bcPicard);

    // Final update 
    for (MFIter mfi(Sborder); mfi.isValid(); ++mfi)
      {
        const Box& bx = mfi.tilebox();
        
        const auto& consArr = Sborder.array(mfi);
        const auto& expArr = expSborder.array(mfi);
        const auto& picardArr = picardSborder.array(mfi);


        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
          // Density update
          consArr(i,j,k,0) = expArr(i,j,k,0); 

          // Momentum update
          AMREX_D_TERM 
          (
          consArr(i,j,k,1) = picardArr(i,j,k,1);,
          consArr(i,j,k,2) = picardArr(i,j,k,2);, 
          consArr(i,j,k,3) = picardArr(i,j,k,3);
          );

          // Energy update
          consArr(i,j,k,1+AMREX_SPACEDIM) = picardArr(i,j,k,0)/(Gamma-1.0) + picardArr(i,j,k,1+AMREX_SPACEDIM);
        });
      }

      
      Sborder.FillBoundary(geom.periodicity());
      FillDomainBoundary(Sborder, geom, bc);

      picardSborder.FillBoundary(geom.periodicity());
      FillDomainBoundary(picardSborder, geom, bcPicard);

      expSborder.FillBoundary(geom.periodicity());
      FillDomainBoundary(expSborder, geom, bc);

    // +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


    // The updated data is now copied to the S_new multifab.  This means
    // it is now accessible through the get_new_data command, and AMReX
    // can automatically interpolate or extrapolate between layers etc.
    // S_new: Destination
    // Sborder: Source
    // Third entry: Starting variable in the source array to be copied (the zeroth variable in this case)
    // Fourth entry: Starting variable in the destination array to receive the copy (again zeroth here)
    // NUM_STATE: Total number of variables being copied
    // Sixth entry: Number of ghost cells to be included in the copy (zero in this case, since only real
    //              data is needed for S_new)
    MultiFab::Copy(S_new, Sborder, 0, 0, NUM_STATE, 0);
    MultiFab::Copy(picardVars, picardSborder, 0, 0, NUM_STATE+1, 0);
  } //end of IMEX 

  // Refluxing at patch boundaries.  Amrex automatically does this
  // where needed, but you need to state a few things to make sure it
  // happens correctly:
  // FineAdd: If we are not on the coarsest level, the fluxes at this level will form part of the correction
  //          to a coarse level
  // CrseInit:  If we are not the finest level, the fluxes at patch boundaries need correcting.  Since we
  //            know that the coarse level happens first, we initialise the boundary fluxes through this
  //            function, and subsequently FineAdd will modify things ready for the correction
  // Both functions have the same arguments:
  // First: Name of the flux MultiFab (this is done dimension-by-dimension
  // Second: Direction, to ensure the correct vertices are being corrected
  // Third: Source component - the first entry of the flux MultiFab that is to be copied (it is possible that
  //        some variables will not need refluxing, or will be computed elsewhere (not in this example though)
  // Fourth: Destinatinon component - the first entry of the flux register that this call to FineAdd sends to
  // Fifth: NUM_STATE - number of states being added to the flux register
  // Sixth: Multiplier - in general, the least accurate (coarsest) flux is subtracted (-1) and the most
  //        accurate (finest) flux is added (+1)


  if (do_reflux) {
    if (current) {
      for (int i = 0; i < AMREX_SPACEDIM ; i++) {
	current->FineAdd(fluxes[i],i,0,0,NUM_STATE,1.);
      }
    }
    if (fine) {
      for (int i = 0; i < AMREX_SPACEDIM ; i++) {
	fine->CrseInit(fluxes[i],i,0,0,NUM_STATE,-1.);
      }
    }
  }

  return dt;
}




Real
AmrLevelAdv::explicitAdvance(MultiFab& Sborder,
                            MultiFab& S_new,
                            Array<MultiFab, AMREX_SPACEDIM>& fluxes,
                            Real dt,
                            GpuArray<Real,BL_SPACEDIM> dx, Real time)
{
  // This function is called by the advance function to perform the
  // explicit time step.  It is not called directly by the user.
  // The function is called for each level of the AMR hierarchy, and
  // the data is passed to it from the advance function.

  // Set up a dimensional multifab that will contain the fluxes
  //MultiFab fluxes[BL_SPACEDIM];
  Array<MultiFab, AMREX_SPACEDIM> viscFluxes;
  // Define the appropriate size for the flux MultiFab.
  // Fluxes are defined at cell faces - this is taken care of by the
  // surroundingNodes(j) command, ensuring the size of the flux
  // storage is increased by 1 cell in the direction of the flux.
  // This is only needed if refluxing is happening, otherwise fluxes
  // don't need to be stored, just used
  for (int j = 0; j < AMREX_SPACEDIM; j++)
  {
    BoxArray ba = S_new.boxArray();
    ba.surroundingNodes(j);
    viscFluxes[j].define(ba, dmap, NUM_STATE, 0);
  }

  MultiFab SborderReconsL(grids, dmap, NUM_STATE, NUM_GROW);
  MultiFab SborderReconsR(grids, dmap, NUM_STATE, NUM_GROW);

  FillPatcherFill(SborderReconsL, 0, NUM_STATE, NUM_GROW, time, cons_Type, 0);
  FillPatcherFill(SborderReconsR, 0, NUM_STATE, NUM_GROW, time, cons_Type, 0);


  if(externalBCtype == gresho)
  {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      AMREX_SPACEDIM >= 2,
      "Gresho boundary conditions require AMREX_SPACEDIM to be at least 2!"
    );

    // Apply Gresho boundary conditions (Dirichlet)
    ApplyGreshoBC_2D(Sborder, geom, Gamma);
  }

  if(externalBCtype == compressibleMixingLayer)
  {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      AMREX_SPACEDIM >= 2,
      "compressible mixing layer requires AMREX_SPACEDIM to be at least 2!"
    );

    CompressibleMixingLayer_BC(Sborder, geom, Gamma, time);
  }

  if(viscous == 1){
    getViscousFlux(Sborder, viscFluxes, dx, Gamma);
  }
  

  auto bc = get_state_data(cons_Type).descriptor()->getBCs();
  
  for (int d = 0; d < AMREX_SPACEDIM; d++)   
  {
    
    const int iOffset = ( d == 0 ? 1 : 0);
    const int jOffset = ( d == 1 ? 1 : 0);
    const int kOffset = ( d == 2 ? 1 : 0);

    const int   ncomp     = Sborder.nComp();

    if (reconstruct == 1) 
    {
      linearReconstruct(Sborder, SborderReconsL, SborderReconsR, d);

      SborderReconsL.FillBoundary(geom.periodicity()); //TODO: investigate if this is necessary
      SborderReconsR.FillBoundary(geom.periodicity());

      amrex::FillDomainBoundary(SborderReconsL, geom, bc);
      amrex::FillDomainBoundary(SborderReconsR, geom, bc);

      halfTimeStep(SborderReconsL, SborderReconsR, Gamma, dx[d], dt);

      for (MFIter mfi(Sborder); mfi.isValid(); ++mfi)
      {
    
        const Box& bxNodal = mfi.tilebox(); //this extends the edges 
        const auto& consArrReconsL = SborderReconsL.array(mfi);
        const auto& consArrReconsR = SborderReconsR.array(mfi);
        
        const auto& fluxArr = fluxes[d].array(mfi);

        getHLLCFluxRecon(bxNodal, fluxArr, consArrReconsL, consArrReconsR, Gamma, d);
      }     
    }

    else
    {
      // Loop over all the patches at this level
      for (MFIter mfi(Sborder); mfi.isValid(); ++mfi)
      {
        const Box& bxNodal = mfi.nodaltilebox(d); //this extends the edges 

        // Indexable arrays for the data, and the directional flux
        // Based on the vertex-centred definition of the flux array, the
        // data array runs from e.g. [0,N] and the flux array from [0,N+1]
        const auto& consArr = Sborder.array(mfi);
        const auto& fluxArr = fluxes[d].array(mfi);

        getHLLCFlux(bxNodal, fluxArr, consArr, Gamma, d);
      }
    }

    // Now we have fluxes, we can update data
  

    if(viscous == 1){
      // we have viscous fluxes, we can update data
      for (MFIter mfi(Sborder); mfi.isValid(); ++mfi)
      {
        const Box& bx = mfi.validbox();
      
        // Indexable arrays for the data, and the directional flux
        // Based on the vertex-centred definition of the flux array, the
        // data array runs from e.g. [0,N] and the flux array from [0,N+1]
        const auto& arr = Sborder.array(mfi);
        const auto& fluxArr = fluxes[d].array(mfi);
        const auto& viscFluxArr = viscFluxes[d].array(mfi);

        ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
          // Conservative update formula
          arr(i,j,k,n) = arr(i,j,k,n) - (dt / dx[d]) 
                  * ((fluxArr(i+iOffset, j+jOffset, k+kOffset, n)) - fluxArr(i,j,k,n));

          arr(i,j,k,n) = arr(i,j,k,n) - (dt / dx[d]) 
                  * (viscFluxArr(i+iOffset, j+jOffset, k+kOffset, n) - viscFluxArr(i,j,k,n));
        });
      }
    }

    else{
      for (MFIter mfi(Sborder); mfi.isValid(); ++mfi)
      {
        const Box& bx = mfi.validbox();
      
        // Indexable arrays for the data, and the directional flux
        // Based on the vertex-centred definition of the flux array, the
        // data array runs from e.g. [0,N] and the flux array from [0,N+1]
        const auto& arr = Sborder.array(mfi);
        const auto& fluxArr = fluxes[d].array(mfi);

        ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
          // Conservative update formula
          arr(i,j,k,n) = arr(i,j,k,n) - (dt / dx[d]) * (fluxArr(i+iOffset, j+jOffset, k+kOffset, n) - fluxArr(i,j,k,n));
        });
      }
    }
    
    // We need to compute boundary conditions again after each update
    Sborder.FillBoundary(geom.periodicity());
    amrex::FillDomainBoundary(Sborder, geom, bc);

    // The fluxes now need scaling for the reflux command.
    // This scaling is by the size of the boundary through which the flux passes, e.g. the x-flux needs scaling by the dy, dz and dt
    if(do_reflux)
    {
      Real scaleFactor = dt;
      for(int scaledir = 0; scaledir < amrex::SpaceDim; ++scaledir)
      {
        // Fluxes don't need scaling by dx[d]
        if(scaledir == d)
        {
          continue;
        }
        scaleFactor *= dx[scaledir];
      }
        // The mult function automatically multiplies entries in a multifab by a scalar
        // scaleFactor: The scalar to multiply by
        // 0: The first data index in the multifab to multiply
        // NUM_STATE:  The total number of data indices that will be multiplied
        fluxes[d].mult(scaleFactor, 0, NUM_STATE);
    }
  }


  // The updated data is now copied to the S_new multifab.  This means
  // it is now accessible through the get_new_data command, and AMReX
  // can automatically interpolate or extrapolate between layers etc.
  // S_new: Destination
  // Sborder: Source
  // Third entry: Starting variable in the source array to be copied (the zeroth variable in this case)
  // Fourth entry: Starting variable in the destination array to receive the copy (again zeroth here)
  // NUM_STATE: Total number of variables being copied
  // Sixth entry: Number of ghost cells to be included in the copy (zero in this case, since only real
  //              data is needed for S_new)
  MultiFab::Copy(S_new, Sborder, 0, 0, NUM_STATE, 0);

  return dt;
}
/**
 * Estimate time step.
 */
// This function is called by all of the other time step functions in AMReX, and is the only one that should
// need modifying
//
Real
AmrLevelAdv::estTimeStep (Real)
{
  // time step computations are specified in the System's cpp files 
  // e.g the dt calculation (IMEX and explicit) for the Euler equations 
  // is in the Euler.cpp file


  // This is just a dummy value to start with
  Real dt_est  = 1.0e+20;
  

  GpuArray<Real,BL_SPACEDIM> dx = geom.CellSizeArray();
  GpuArray<Real,BL_SPACEDIM> prob_lo = geom.ProbLoArray();
  const Real cur_time = state[cons_Type].curTime();
  const MultiFab& S_new = get_new_data(cons_Type);
  
  Real dtAcousticEnd = 0.0;
  ParmParse pp("imex");
  pp.query("dt_acoustic_end", dtAcousticEnd);

  Real maxVel = 1e-10;

  // get the maximum velocity of the system 

  if(viscous == 1)
  {
    // If we are using viscous terms, we need to compute the maximum
    // wave speed from the viscous max vel
    dt_est = getViscousDt(S_new, dx, Gamma);
    maxVel = dt_est/(dx[0]*dx[0]); // just to print something reasonable
  }
  else
  {
    if (numMethod == HLLC){  
      maxVel = getMaxWaveSpeed(S_new, Gamma);

      for (int d = 0; d < AMREX_SPACEDIM; d++) {
      dt_est = std::min(dt_est, dx[d] / maxVel);
    }

    }
    else if (numMethod == IMEX)
    {
      if(cur_time < dtAcousticEnd){
        maxVel = getMaxWaveSpeed(S_new, Gamma);
      }
      else{
        maxVel = getMaxIMEXSpeed(S_new, Gamma);
      }

      for (int d = 0; d < AMREX_SPACEDIM; d++) {
        dt_est = std::min(dt_est, dx[d] / maxVel);
      }

    }
  }

  amrex::Print() << "Max wave velocity = " << maxVel << std::endl;

  // Ensure that we really do have the minimum across all processors
    ParallelDescriptor::ReduceRealMin(dt_est);
    dt_est *= cfl;

    if (verbose) {
        amrex::Print() << "AmrLevelAdv::estTimeStep at level " << level
                       << ":  dt_est = " << dt_est << std::endl;
    }

    return dt_est;
}

/**
 * Compute initial time step.
 */
Real
AmrLevelAdv::initialTimeStep ()
{
  return estTimeStep(0.0);
}

/**
 * Compute initial `dt'.
 */
void
AmrLevelAdv::computeInitialDt (int                   finest_level,
                               int                   /*sub_cycle*/,
                               Vector<int>&           n_cycle,
                               const Vector<IntVect>& /*ref_ratio*/,
                               Vector<Real>&          dt_level,
                               Real                  stop_time)
{
  //
  // Grids have been constructed, compute dt for all levels.
  //
  // AMReX's AMR Level mode assumes that the time step only needs
  // calculating on the coarsest level - all subsequent time steps are
  // reduced by the refinement factor
  if (level > 0) {
    return;
  }

  Real dt_0 = 1.0e+100;
  int n_factor = 1;
  for (int i = 0; i <= finest_level; i++)
  {
    dt_level[i] = getLevel(i).initialTimeStep();
    n_factor   *= n_cycle[i];
    dt_0 = std::min(dt_0,n_factor*dt_level[i]);
  }
  
  //
  // Limit dt's by the value of stop_time.
  //
  const Real eps = 0.001*dt_0;
  Real cur_time  = state[cons_Type].curTime();
  if (stop_time >= 0.0) {
    if ((cur_time + dt_0) > (stop_time - eps)) {
      dt_0 = stop_time - cur_time;
    }
  }
  
  n_factor = 1;
  for (int i = 0; i <= finest_level; i++)
  {
    n_factor *= n_cycle[i];
    dt_level[i] = dt_0/n_factor;
  }
}

/**
 * Compute new `dt'.
 */
void
AmrLevelAdv::computeNewDt (int                   finest_level,
                           int                   /*sub_cycle*/,
                           Vector<int>&           n_cycle,
                           const Vector<IntVect>& /*ref_ratio*/,
                           Vector<Real>&          dt_min,
                           Vector<Real>&          dt_level,
                           Real                  stop_time,
                           int                   post_regrid_flag)
{
  //
  // We are at the end of a coarse grid timecycle.
  // Compute the timesteps for the next iteration.
  //
  if (level > 0) {
    return;
  }

  // Although we only compute the time step on the finest level, we
  // need to take information from all levels into account.  The
  // sharpest features may be smeared out on coarse levels, so not
  // using finer levels could cause instability
  for (int i = 0; i <= finest_level; i++)
  {
    AmrLevelAdv& adv_level = getLevel(i);
    dt_min[i] = adv_level.estTimeStep(dt_level[i]);
  }

  // A couple of things are implemented to ensure that time step's
  // don't suddenly grow by a lot, as this could lead to errors - for
  // sensible mesh refinement choices, these shouldn't really change
  // anything
  if (post_regrid_flag == 1)
  {
    //
    // Limit dt's by pre-regrid dt
    //
    for (int i = 0; i <= finest_level; i++)
    {
      dt_min[i] = std::min(dt_min[i],dt_level[i]);
    }
  }
  else
  {
    //
    // Limit dt's by change_max * old dt
    //
    static Real change_max = 1.1;
    for (int i = 0; i <= finest_level; i++)
    {
      dt_min[i] = std::min(dt_min[i],change_max*dt_level[i]);
    }
  }

  //
  // Find the minimum over all levels
  //
  Real dt_0 = 1.0e+100;
  int n_factor = 1;
  for (int i = 0; i <= finest_level; i++)
  {
    n_factor *= n_cycle[i];
    dt_0 = std::min(dt_0,n_factor*dt_min[i]);
  }

  //
  // Limit dt's by the value of stop_time.
  //
  const Real eps = 0.001*dt_0;
  Real cur_time  = state[cons_Type].curTime();
  if (stop_time >= 0.0) {
    if ((cur_time + dt_0) > (stop_time - eps)) {
      dt_0 = stop_time - cur_time;
    }
  }

  n_factor = 1;
  for (int i = 0; i <= finest_level; i++)
  {
    n_factor *= n_cycle[i];
    dt_level[i] = dt_0/n_factor;
  }
}

/**
 * Do work after timestep().
 */
// If something has to wait until all processors have done their advance function, the post_timestep function
// is the place to put it.  Refluxing and averaging down are two standard examples for AMR
//
void
AmrLevelAdv::post_timestep (int iteration)
{
  //
  // Integration cycle on fine level grids is complete
  // do post_timestep stuff here.
  //
  int finest_level = parent->finestLevel();

  if (do_reflux && level < finest_level) {
    reflux();
  }

  if (level < finest_level) {
    avgDown();
  }

  if (level < finest_level) {
    // fillpatcher on level+1 needs to be reset because data on this
    // level have changed.
    getLevel(level+1).resetFillPatcher();
  }

}

/**
 * Do work after regrid().
 */
// Nothing normally needs doing here, but if something was calculated on a per-patch basis, new patches might
// this to be calcuated immediately
//
void
AmrLevelAdv::post_regrid (int lbase, int /*new_finest*/) {
  // Prevent warnings about unused variables
  amrex::ignore_unused(lbase);
}

/**
 * Do work after a restart().
 */
void
AmrLevelAdv::post_restart()
{
}

/**
 * Do work after init().
 */
// Once new patches have been initialised, work may need to be done to ensure consistency, for example,
// averaging down - though for linear interpolation, this probably won't change anything
void
AmrLevelAdv::post_init (Real /*stop_time*/)
{
  if (level > 0) {
    return;
  }
  //
  // Average data down from finer levels
  // so that conserved data is consistent between levels.
  //
  int finest_level = parent->finestLevel();
  for (int k = finest_level-1; k>= 0; k--) {
    getLevel(k).avgDown();
  }
}

/**
 * Error estimation for regridding.
 */
//  Determine which parts of the domain need refinement
void
AmrLevelAdv::errorEst (TagBoxArray& tags,
                       int          /*clearval*/,
                       int          /*tagval*/,
                       Real         /*time*/,
                       int          /*n_error_buf*/,
                       int          /*ngrow*/)
{
  MultiFab& S_new = get_new_data(cons_Type);
  
  // Properly fill patches and ghost cells for phi gradient check
  // (i.e. make sure there is at least one ghost cell defined)
  const int oneGhost = 1;
  MultiFab phitmp;
  if (level < max_phigrad_lev)
  {
    // Only do this if we actually compute errors based on gradient at this level
    const Real cur_time = state[cons_Type].curTime();
    phitmp.define(S_new.boxArray(), S_new.DistributionMap(), NUM_STATE, 1);
    FillPatch(*this, phitmp, oneGhost, cur_time, cons_Type, 0, NUM_STATE);
  }
  MultiFab const& phi = (level < max_phigrad_lev) ? phitmp : S_new;
  
  const char   tagval = TagBox::SET;
  // const char clearval = TagBox::CLEAR;
  
#ifdef AMREX_USE_OMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
      for (MFIter mfi(phi,TilingIfNotGPU()); mfi.isValid(); ++mfi)
      {
	const Box& tilebx  = mfi.tilebox();
	const auto phiarr  = phi.array(mfi);
	auto       tagarr  = tags.array(mfi);
	
	// Tag cells with high phi.
	if (level < max_phierr_lev) {
	  const Real phierr_lev  = phierr[level];
	  amrex::ParallelFor(tilebx,
			     [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
			     {
			       state_error(i, j, k, tagarr, phiarr, phierr_lev, tagval);
			     });
	}
	
	// Tag cells with high phi gradient.
	if (level < max_phigrad_lev) {
	  const Real phigrad_lev = phigrad[level];
	  amrex::ParallelFor(tilebx,
			     [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
			     {
			       grad_error(i, j, k, tagarr, phiarr, phigrad_lev, tagval);
			     });
	}
      }
    }
}

/**
 * Read parameters from input file.
 */
void
AmrLevelAdv::read_params ()
{
  // Make sure that this is only done once
  static bool done = false;

  if (done) { return; }

  done = true;

  // A ParmParse object allows settings, with the correct prefix, to be read in from the settings file
  // The prefix can help identify what a settings parameter is used for
  // AMReX has some default ParmParse names, amr and geometry are two commonly needed ones
  ParmParse pp("adv");

  // A ParmParse object allows settings, with the correct prefix, to be read in from the settings file
  // The prefix can help identify what a settings parameter is used for
  // AMReX has some default ParmParse names, amr and geometry are two commonly needed ones
  pp.query("v",verbose);
  pp.query("cfl",cfl);
  pp.query("do_reflux",do_reflux);

  // Vector variables can be read in; these require e.g.\ pp.queryarr
  // and pp.getarr, so that the ParmParse object knows to look for
  // more than one variable

  // Geometries can be Cartesian, cylindrical or spherical - some
  // functions (e.g. divergence in linear solvers) are coded with this
  // geometric dependency
  Geometry const* gg = AMReX::top()->getDefaultGeometry();

  // This tutorial code only supports Cartesian coordinates.
  if (! gg->IsCartesian()) {
    amrex::Abort("Please set geom.coord_sys = 0");
  }

  // This tutorial code only supports periodic boundaries.
  // The periodicity is read from the settings file in AMReX source code, but can be accessed here
  // if (! gg->isAllPeriodic()) {
  //   amrex::Abort("Please set geom.is_periodic = 1 1 1");
  // }

  // Read tagging parameters from tagging block in the input file.
  // See Src_nd/Tagging_params.cpp for the function implementation.
  get_tagging_params();
}


//
// AMReX has an inbuilt reflux command, but we still have the freedom
// to decide what goes into it (for example, which variables are
// actually refluxed).  This also gives a little flexibility as to
// where flux registers are stored.  In this example, they are stored
// on levels [1,fine] but not level 0.  
//
void
AmrLevelAdv::reflux ()
{
  BL_ASSERT(level<parent->finestLevel());

  const auto strt = amrex::second();

  // Call the reflux command with the appropriate data.  Because there
  // are no flux registers on the coarse level, they start from the
  // first level.  But the coarse level to the (n-1)^th are the ones
  // that need refluxing, hence the `level+1'.  
  getFluxReg(level+1).Reflux(get_new_data(cons_Type),1.0,0,0,NUM_STATE,geom);

  if (verbose)
  {
    const int IOProc = ParallelDescriptor::IOProcessorNumber();
    auto      end    = amrex::second() - strt;

    ParallelDescriptor::ReduceRealMax(end,IOProc);

    amrex::Print() << "AmrLevelAdv::reflux() at level " << level
		   << " : time = " << end << std::endl;
  }
}

//
// Generic function for averaging down - in this case it just makes sure it doesn't happen on the finest level
//
void
AmrLevelAdv::avgDown ()
{
  if (level == parent->finestLevel()) { return; }
  // Can select which variables averaging down will happen on - only one to choose from in this case!
  avgDown(cons_Type);
}

//
// Setting up the call to the AMReX-implemented average down function
//
void
AmrLevelAdv::avgDown (int state_indx)
{
  // For safety, again make sure this only happens if a finer level exists
  if (level == parent->finestLevel()) { return; }
  
  // You can access data at other refinement levels, use this to
  // specify your current data, and the finer data that is to be
  // averaged down
  AmrLevelAdv& fine_lev = getLevel(level+1);
  MultiFab&  S_fine   = fine_lev.get_new_data(state_indx);
  MultiFab&  S_crse   = get_new_data(state_indx);
  
  // Call the AMReX average down function:
  // S_fine: Multifab with the fine data to be averaged down
  // S_crse: Multifab with the coarse data to receive the fine data where necessary
  // fine_lev.geom:  Geometric information (cell size etc.) for the fine level
  // geom: Geometric information for the coarse level (i.e. this level)
  // 0: First variable to be averaged (as not all variables need averaging down
  // S_fine.nComp(): Number of variables to average - this can be computed automatically from a multifab
  // refRatio: The refinement ratio between this level and the finer level
  amrex::average_down(S_fine,S_crse,
		      fine_lev.geom,geom,
		      0,S_fine.nComp(),parent->refRatio(level));
}

