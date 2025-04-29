#include "IMEX.H"

#include <AMReX_MLABecLaplacian.H>
#include <AMReX_MLMG.H>
#include <AMReX_AmrLevel.H>

template void getExplicitRusanovFlux_dim<0>(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
                            const amrex::Array4<amrex::Real> &consArray, amrex::Real Gamma);

template void getExplicitRusanovFlux_dim<1>(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
                            const amrex::Array4<amrex::Real> &consArray, amrex::Real Gamma);

template void getExplicitRusanovFlux_dim<2>(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
                            const amrex::Array4<amrex::Real> &consArray, amrex::Real Gamma);

template <int dir>
void getExplicitRusanovFlux_dim(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
    const amrex::Array4<amrex::Real> &consArray, amrex::Real Gamma)
{

const int i_off = (dir == 0) ? 1 : 0;
const int j_off = (dir == 1) ? 1 : 0;
const int k_off = (dir == 2) ? 1 : 0;

const auto &flux_bx = surroundingNodes(bx, dir);

// Get the wave speed estimate (from Toro)
ParallelFor(flux_bx,[=] AMREX_GPU_DEVICE(int i, int j, int k)
{
    amrex::Real aMax;

    amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> consState_L, consState_R;

    for (int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
    {
        consState_L[n] = consArray(i - i_off, j - j_off, k - k_off, n);
        consState_R[n] = consArray(i, j, k, n);
    }

    aMax = amrex::max(consState_L[1 + dir] / consState_L[0], consState_R[1 + dir] / consState_R[0]);

    const auto expEulerFluxL = getExplicitIMEXFlux<dir>(consState_L, Gamma);
    const auto expEulerFluxR = getExplicitIMEXFlux<dir>(consState_R, Gamma);

    // Get the fluxes
    for(int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
    {
        fluxArr(i,j,k,n) = 0.5 * (expEulerFluxR[n] + expEulerFluxL[n]) 
                              - 0.5 * aMax * (consState_R[n] - consState_L[n]);
    }
    });
}

void solvePicardVariables(const amrex::MultiFab &cons, const amrex::MultiFab &expCons, 
                          amrex::MultiFab &picardVars, amrex::Real Gamma, amrex::Real dt,
                          const amrex::Geometry &geom, const amrex::BoxArray &grids ,const amrex::DistributionMapping &dmap,
                          const amrex::Vector<amrex::BCRec> &bc)
{                           
    amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> dx = geom.CellSizeArray();


    // initialise relevant picard variables 
    for (amrex::MFIter mfi(picardVars); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.tilebox();
        
        const auto& picardArr = picardVars.array(mfi);
        const auto& consArr = cons.array(mfi);
        const auto& expArr = expCons.array(mfi);

        amrex::GpuArray<amrex::Real,  AmrLevelAdv::NUM_STATE> prims;

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
          // initialise picard vairables
          amrex::Real velSquared = AMREX_D_TERM(expArr(i,j,k,1)/expArr(i,j,k,0) * expArr(i,j,k,1)/expArr(i,j,k,0), 
                                  +expArr(i,j,k,2)/expArr(i,j,k,0) * expArr(i,j,k,2)/expArr(i,j,k,0), 
                                  +expArr(i,j,k,3)/expArr(i,j,k,0) * expArr(i,j,k,3)/expArr(i,j,k,0));
          amrex::Real kineticEnergy = 0.5*expArr(i,j,k,0)*velSquared; //TODO: Look into

          // initial pressure 
          picardArr(i,j,k,0) = (Gamma - 1.0) * (expArr(i,j,k,1+AMREX_SPACEDIM) - kineticEnergy);

          // initial momentum
          AMREX_D_TERM(picardArr(i,j,k,1) = expArr(i,j,k,1);,
                       picardArr(i,j,k,2) = expArr(i,j,k,2);,
                       picardArr(i,j,k,3) = expArr(i,j,k,3););  

          // initial kinetic energy
          picardArr(i,j,k,1+AMREX_SPACEDIM) = expArr(i,j,k,1+AMREX_SPACEDIM) - (expArr(i,j,k,1+AMREX_SPACEDIM) - kineticEnergy); //kinetic Energy
          
          // initial enthalpy
          picardArr(i,j,k,2+AMREX_SPACEDIM) = Gamma/(Gamma-1.0) * picardArr(i,j,k,0) / expArr(i,j,k,0); // enthalpy
        });
    }

    picardVars.FillBoundary(geom.periodicity());
    amrex::FillDomainBoundary(picardVars, geom, bc);
    AMREX_ASSERT(!picardVars.contains_nan());

    const int nlevels = 1;

    // amrex::Vector<amrex::Geometry> geom(nlevels);
    // amrex::Vector<amrex::BoxArray> grids(nlevels);
    // amrex::Vector<amrex::DistributionMapping> dmap(nlevels);

    amrex::Vector<amrex::MultiFab> solution(nlevels);
    amrex::Vector<amrex::MultiFab> rhs(nlevels);
    amrex::Vector<amrex::MultiFab> bcoef(nlevels);
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> face_enthalpy; //this is beta coefficient

    amrex::LPInfo info;

    int verbose = 1;
    int bottom_verbose = 1;
    int max_iter = 200;
    int max_fmg_iter = 20;     // of F-cycles before switching to V.  To do pure V-cycle, set to 0
    int linop_maxorder = 1;
    int agglomeration = 1;    // Do agglomeration on AMR Level 0?
    int consolidation = 1; 

    info.setAgglomeration(agglomeration);
    info.setConsolidation(consolidation);
    // info.setSemicoarsening(semicoarsening);
    // info.setMaxCoarseningLevel(max_coarsening_level);
    // info.setMaxSemicoarseningLevel(0);

    const amrex::Real tol_rel = 1.e-10;
    const amrex::Real tol_abs = 1.e-10;

    // The standed form of the equations is 
    // (A * alpha - B * ∇ • beta ∇) pressure = RHS 
    // where A and B are scalars, alpha is the scalar coefficient 
    // and beta is the enthalpy on the faces 
    amrex::Real Ascalar = 1.0;
    amrex::Real Bscalar = dt*dt; //This is the time step size of the refinement level? 
    
    for(int r = 0; r < 2; ++r)
    {
        // for (int ilev = 0; ilev < nlevels; ++ilev)
            for(int ilev = 0; ilev < nlevels; ++ilev)
            {
                // Define solution MultiFab with same layout
                solution[ilev].define(grids, dmap, 1, 1);
                amrex::MultiFab::Copy(solution[ilev], picardVars, 0, 0, 1, 1); //setting initial guess to pressure at t=n

                bcoef[ilev].define(grids, dmap, 1, 1);
                amrex::MultiFab::Copy(bcoef[ilev], picardVars, 2+AMREX_SPACEDIM, 0, 1, 1); //set to enthalpy

                rhs[ilev].define(grids, dmap, 1, 0);
            }

            AMREX_ASSERT(!bcoef[0].contains_nan());
            
            // composite solve
            amrex::MLABecLaplacian mlabec({geom}, {grids}, {dmap}, info);

            mlabec.setMaxOrder(0);

            // This is a 3d problem with homogeneous Neumann BC
            mlabec.setDomainBC({AMREX_D_DECL(amrex::LinOpBCType::Neumann,
                                             amrex::LinOpBCType::Neumann,
                                             amrex::LinOpBCType::Neumann)},
                               {AMREX_D_DECL(amrex::LinOpBCType::Neumann,
                                             amrex::LinOpBCType::Neumann,
                                             amrex::LinOpBCType::Neumann)});

            for (int ilev = 0; ilev < nlevels; ++ilev)
            {
                // for problem with pure homogeneous Neumann BC, we could pass a nullptr
                mlabec.setLevelBC(ilev, nullptr);
            }

            // if (ilev > 0) {
            //     mlabec.setCoarseFineBC(&solution[ilev-1], ref_ratio);
            // }

            mlabec.setScalars(Ascalar, Bscalar);
 
            //alpha is a Real and beta a MultiFab
            amrex::Real alpha = 1.0 / (Gamma - 1.0);

            for (int ilev = 0; ilev < nlevels; ++ilev)
            {
                mlabec.setACoeffs(ilev, alpha);

                for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
                {
                    const amrex::BoxArray& ba = amrex::convert(bcoef[ilev].boxArray(),
                                                        amrex::IntVect::TheDimensionVector(idim));
                    face_enthalpy[idim].define(ba, bcoef[ilev].DistributionMap(), 1, 0);
                }
                amrex::average_cellcenter_to_face(GetArrOfPtrs(face_enthalpy),
                                                bcoef[ilev], geom, 1);
                mlabec.setBCoeffs(ilev, amrex::GetArrOfConstPtrs(face_enthalpy));
            }

            
            amrex::MLMG mlmg(mlabec);
            mlmg.setMaxIter(max_iter);
            mlmg.setMaxFmgIter(max_fmg_iter);
            mlmg.setVerbose(verbose);
            mlmg.setBottomVerbose(bottom_verbose);
            
            //construct RHS
            for (int ilev = 0; ilev < nlevels; ++ilev)
            {
                for (amrex::MFIter mfi(picardVars); mfi.isValid(); ++mfi)
                {
                    const amrex::Box& bx = mfi.validbox();
                    auto const& rhs_arr = rhs[0].array(mfi);

                    const auto dx = geom.CellSizeArray();
                    const auto prob_lo = geom.ProbLoArray();

                    const auto& picardArr = picardVars.array(mfi);
                    const auto& consArr = cons.array(mfi);
                    const auto& expArr = expCons.array(mfi);

                    AMREX_D_TERM
                    (
                    auto const& enthArrX = face_enthalpy[0].const_array(mfi);,
                    auto const& enthArrY = face_enthalpy[1].const_array(mfi);,
                    auto const& enthArrZ = face_enthalpy[2].const_array(mfi);
                    );

                    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k)
                    {
                        rhs_arr(i,j,k) = expArr(i,j,k,1+AMREX_SPACEDIM) - picardArr(i,j,k,1+AMREX_SPACEDIM) +
                                        AMREX_D_TERM
                                        (
                                            - 0.5 * dt/dx[0] * (enthArrX(i+1,j,k) * expArr(i+1,j,k,1) 
                                        + (enthArrX(i+1,j,k) - enthArrX(i,j,k)) * expArr(i,j,k,1)
                                        - enthArrX(i,j,k) * expArr(i-1,j,k,1)), // dimension 1

                                            - 0.5*dt/dx[1]*(enthArrY(i,j+1,k)*expArr(i,j+1,k,2)
                                        + (enthArrY(i,j+1,k) - enthArrY(i,j,k))*expArr(i,j,k,2)
                                        - enthArrY(i,j,k)*expArr(i,j-1,k,2)), // dimension 2

                                            - 0.5*dt/dx[2]*( enthArrZ(i,j,k+1)*expArr(i,j,k+1,3)
                                        + (enthArrZ(i,j,k+1) - enthArrZ(i,j,k))*expArr(i,j,k,3)
                                        - enthArrZ(i,j,k)*expArr(i,j,k-1,3)); // dimension 3
                                        );
                    });
                }
            }

            //SOLVING COMMAND
            mlmg.solve(GetVecOfPtrs(solution), GetVecOfConstPtrs(rhs), tol_rel, tol_abs);
            AMREX_ASSERT(!solution[0].contains_nan());
        

        for (amrex::MFIter mfi(picardVars); mfi.isValid(); ++mfi)
        {
            const amrex::Box& bx = mfi.validbox();
            const auto& solArr = solution[0].array(mfi);

            const auto& picardArr = picardVars.array(mfi);
            const auto& consArr = cons.array(mfi);
            const auto& expArr = expCons.array(mfi);
        
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) 
            {
                picardArr(i,j,k,0) = solArr(i,j,k); //updates pressure
                
                AMREX_D_TERM(
                    picardArr(i,j,k,1) = expArr(i,j,k,1) - 0.5* dt/dx[0] *(solArr(i+1,j,k) - solArr(i-1,j,k));, //updates picardMom x
                    picardArr(i,j,k,2) = expArr(i,j,k,2) - 0.5* dt/dx[1] *(solArr(i,j+1,k) - solArr(i,j-1,k));,  //updates picardMom y
                    picardArr(i,j,k,3) = expArr(i,j,k,3) - 0.5* dt/dx[2] *(solArr(i,j,k+1) - solArr(i,j,k-1)); //updates picardMom z
                );

                amrex::Real velSquared = AMREX_D_TERM(expArr(i,j,k,1)/expArr(i,j,k,0) * expArr(i,j,k,1)/expArr(i,j,k,0), 
                                  +expArr(i,j,k,2)/expArr(i,j,k,0) * expArr(i,j,k,2)/expArr(i,j,k,0), 
                                  +expArr(i,j,k,3)/expArr(i,j,k,0) * expArr(i,j,k,3)/expArr(i,j,k,0));
                
                picardArr(i,j,k,1+AMREX_SPACEDIM) = 0.5 * expArr(i,j,k,0) * velSquared; //updates picardKE

                picardArr(i,j,k,2+AMREX_SPACEDIM) = Gamma/(Gamma - 1.0) * (picardArr(i,j,k,0) / expArr(i,j,k,0)); //updates picardEnthalpy
            
            });
        }

        picardVars.FillBoundary(geom.periodicity());
        amrex::FillDomainBoundary(picardVars, geom, bc);
    
    } // end of picard iterations - All variables updated in loop
}


     // Setting boundary conditions -- to 1.0
            // for (int ilev = 0; ilev < nlevels; ++ilev)
            // {
            //     for (amrex::MFIter mfi(solution[ilev]); mfi.isValid(); ++mfi)
            //     {
            //         const amrex::Box& bx = mfi.validbox();
            //         const auto& arr = solution[ilev].array(mfi);
                
            //         const amrex::Box& domain = geom.Domain();
                
            //         amrex::ParallelFor(solution[ilev][mfi].box(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            //         // only setting cells on the boundary and not inside the domain
            //             if (!domain.contains(amrex::IntVect(AMREX_D_DECL(i,j,k)))) {
            //                 arr(i,j,k) = 1.0;
            //             }
            //         });
            //     }
            // }


