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
                              - 0.5 * fabs(aMax) * (consState_R[n] - consState_L[n]);
    }
    });
}

template void getExplicitRusanovFluxRecons_dim<0>(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
    const amrex::Array4<amrex::Real> &consArrayReconsL, const amrex::Array4<amrex::Real> &consArrayReconsR, amrex::Real Gamma);

template void getExplicitRusanovFluxRecons_dim<1>(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
    const amrex::Array4<amrex::Real> &consArrayReconsL, const amrex::Array4<amrex::Real> &consArrayReconsR, amrex::Real Gamma);

template void getExplicitRusanovFluxRecons_dim<2>(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
    const amrex::Array4<amrex::Real> &consArrayReconsL, const amrex::Array4<amrex::Real> &consArrayReconsR, amrex::Real Gamma);

template <int dir>
void getExplicitRusanovFluxRecons_dim(const amrex::Box &bx, const amrex::Array4<amrex::Real> &fluxArr,
    const amrex::Array4<amrex::Real> &consArrayReconsL, const amrex::Array4<amrex::Real> &consArrayReconsR, amrex::Real Gamma)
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
        consState_L[n] = consArrayReconsR(i-i_off, j-j_off, k-k_off, n);
        consState_R[n] = consArrayReconsL(i, j, k, n);
    }

    aMax = amrex::max(consState_L[1 + dir] / consState_L[0], consState_R[1 + dir] / consState_R[0]);

    const auto expEulerFluxL = getExplicitIMEXFlux<dir>(consState_L, Gamma);
    const auto expEulerFluxR = getExplicitIMEXFlux<dir>(consState_R, Gamma);

    // Get the fluxes
    for(int n = 0; n <  AmrLevelAdv::NUM_STATE; ++n)
    {
        fluxArr(i,j,k,n) = 0.5 * (expEulerFluxR[n] + expEulerFluxL[n]) 
                              - 0.5 * fabs(aMax) * (consState_R[n] - consState_L[n]);
    }
    });
}


void initialisePicardVars(const amrex::MultiFab &cons, const amrex::MultiFab &expCons, 
    amrex::MultiFab &picardVars, amrex::Real Gamma, amrex::Real dt,
    const amrex::Geometry &geom, const amrex::Vector<amrex::BCRec> &bc)
{
    for (amrex::MFIter mfi(picardVars); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();

        const auto& picardArr = picardVars.array(mfi);
        const auto& consArr = cons.array(mfi);
        const auto& expArr = expCons.array(mfi);

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
        // initialise picard vairables
        amrex::Real velSquared = AMREX_D_TERM(expArr(i,j,k,1)/expArr(i,j,k,0) * expArr(i,j,k,1)/expArr(i,j,k,0), 
                    +expArr(i,j,k,2)/expArr(i,j,k,0) * expArr(i,j,k,2)/expArr(i,j,k,0), 
                    +expArr(i,j,k,3)/expArr(i,j,k,0) * expArr(i,j,k,3)/expArr(i,j,k,0));
        amrex::Real kineticEnergy = 0.5*expArr(i,j,k,0)*velSquared; //TODO: Look into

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
}

void solvePicardVariables(const amrex::MultiFab &cons, const amrex::MultiFab &expCons, 
                          amrex::MultiFab &picardVars, amrex::Real Gamma, amrex::Real dt,
                          const amrex::Geometry &geom, const amrex::BoxArray &grids ,const amrex::DistributionMapping &dmap,
                          const amrex::Vector<amrex::BCRec> &bc, int finest_level, int amrlev, externalBC externalBCtype)
{                           
    amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> dx = geom.CellSizeArray();

    //initialising picard variables
    initialisePicardVars(cons, expCons, picardVars, Gamma, dt, geom, bc);



    const int nlevels = finest_level + 1;
   
    amrex::Print() << "Number of levels: " << nlevels << std::endl;

    
    // amrex::Vector<amrex::Geometry> geom(nlevels);
    // amrex::Vector<amrex::BoxArray> grids(nlevels);
    // amrex::Vector<amrex::DistributionMapping> dmap(nlevels);

    amrex::Vector<amrex::MultiFab> solution(nlevels);
    amrex::Vector<amrex::MultiFab> rhs(nlevels);
    amrex::Vector<amrex::MultiFab> bcoef(nlevels);
    amrex::Vector<amrex::MultiFab> acoef;
    amrex::Array<amrex::MultiFab, AMREX_SPACEDIM> face_enthalpy; //this is beta coefficient

    acoef.resize(nlevels);


    amrex::LPInfo info;

    int verbose = 1;
    int bottom_verbose = 1;
    int max_iter = 200;
    int max_fmg_iter = 100;     // of F-cycles before switching to V.  To do pure V-cycle, set to 0
    int linop_maxorder = 1;
    int agglomeration = 0;    // Do agglomeration on AMR Level 0?
    int consolidation = 1; 

    info.setAgglomeration(agglomeration);
    info.setConsolidation(consolidation);
    // info.setSemicoarsening(semicoarsening);
    // info.setMaxCoarseningLevel(max_coarsening_level);
    // info.setMaxSemicoarseningLevel(0);

    const amrex::Real tol_rel = 1.e-12;
    const amrex::Real tol_abs = 1.e-12;

    // The standed form of the equations is 
    // (A * alpha - B * ∇ • beta ∇) pressure = RHS 
    // where A and B are scalars, alpha is the scalar coefficient 
    // and beta is the enthalpy on the faces 
    amrex::Real Ascalar = 1.0;
    
    amrex::Real Bscalar = dt*dt; //This is the time step size of the refinement level? 

    
    // Define solution MultiFab with same layout
    solution[amrlev].define(grids, dmap, 1, 1);

    bcoef[amrlev].define(grids, dmap, 1, 1);
    acoef[amrlev].define(grids, dmap, 1, 1);

    rhs[amrlev].define(grids, dmap, 1, 0);

    
    for(int r = 0; r < 2; ++r)
    {
        
        amrex::MultiFab::Copy(solution[amrlev], picardVars, 0, 0, 1, 1); //setting initial guess to pressure at t=n
        amrex::MultiFab::Copy(bcoef[amrlev], picardVars, 2+AMREX_SPACEDIM, 0, 1, 1); //set to enthalpy
        acoef[amrlev].setVal(1.0 / (Gamma - 1.0)); //set to 1.0
        
        // apply boundary conditions to solution -- Does this need to be split into two loops?
        solution[amrlev].FillBoundary(geom.periodicity());
        amrex::FillDomainBoundary(solution[amrlev], geom, bc);

        // bcoef[amrlev].FillBoundary(geom.periodicity());
        // amrex::FillDomainBoundary(bcoef[amrlev], geom, bc);

        // AMREX_ASSERT(!bcoef[amrlev].contains_nan());

        
        
        // composite solve
        amrex::MLABecLaplacian mlabec({geom}, {grids}, {dmap}, info);

        mlabec.setMaxOrder(2);

        if(externalBCtype == transmissive)
        {
            mlabec.setDomainBC({AMREX_D_DECL(amrex::LinOpBCType::Dirichlet,
                                            amrex::LinOpBCType::Dirichlet,
                                            amrex::LinOpBCType::Dirichlet)},
                               {AMREX_D_DECL(amrex::LinOpBCType::Dirichlet,
                                            amrex::LinOpBCType::Dirichlet,
                                            amrex::LinOpBCType::Dirichlet)});

            // for problem with pure homogeneous Neumann BC, we could pass a nullptr
            mlabec.setLevelBC(0, nullptr);
        }

        else if(externalBCtype == gresho)
        {
        // This is a 3d problem with homogeneous Neumann BC
            mlabec.setDomainBC({AMREX_D_DECL(amrex::LinOpBCType::Dirichlet,
                                            amrex::LinOpBCType::Dirichlet,
                                            amrex::LinOpBCType::Dirichlet)},
                            {AMREX_D_DECL(amrex::LinOpBCType::Dirichlet,
                                            amrex::LinOpBCType::Dirichlet,
                                            amrex::LinOpBCType::Dirichlet)});
            
            
            amrex::Real rho = 1.0;
            amrex::Real M; // Mach number
                                            
            amrex::MultiFab dirichlet_bc(grids, dmap, 1, 2);
            dirichlet_bc.setVal(0.0);
        
            //Fill in the ghost cells
            const amrex::Box& domain_box = geom.Domain();

            amrex::ParmParse pp("init");
            pp.get("rho", rho);
            pp.get("MachNumber", M);
        
            amrex::Real p_0 = rho/(Gamma * M * M);
        
            amrex::Real pressureBC = p_0 - 2.0 + 4.0*log(2.0);
        
            for (amrex::MFIter mfi(dirichlet_bc); mfi.isValid(); ++mfi)
            {
                const amrex::Box& bx = mfi.validbox();
                const auto& arr = dirichlet_bc.array(mfi);
        
                const amrex::Box& domain = geom.Domain();
        
                amrex::ParallelFor(dirichlet_bc[mfi].box(), [=] AMREX_GPU_DEVICE(int i, int j, int k) 
                {
                    // only setting cells on the boundary and not inside the domain
                    if (!domain.contains(amrex::IntVect(AMREX_D_DECL(i,j,k)))) 
                        {
                            arr(i,j,k,0) = pressureBC;
                        }
                    
                });
            }
        
            mlabec.setLevelBC(0, &dirichlet_bc);
        }

        int ref_ratio = 2;

        if (amrlev > 0) 
        {
                mlabec.setCoarseFineBC(&solution[amrlev-1], ref_ratio);
        }
        

        mlabec.setScalars(Ascalar, Bscalar);

        mlabec.setACoeffs(0, acoef[amrlev]);

        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
        {
        const amrex::BoxArray& ba = amrex::convert(bcoef[amrlev].boxArray(), amrex::IntVect::TheDimensionVector(idim));
        
        face_enthalpy[idim].define(ba, bcoef[amrlev].DistributionMap(), 1, 0);
        }
        amrex::average_cellcenter_to_face(GetArrOfPtrs(face_enthalpy),
                                        bcoef[amrlev], geom);
        mlabec.setBCoeffs(0, amrex::GetArrOfConstPtrs(face_enthalpy));
        

        //manual averaging for debugging reasons
        // for (int idim = 0; idim < AMREX_SPACEDIM; ++idim)
        // {
        //     for (amrex::MFIter mfi(picardVars); mfi.isValid(); ++mfi)
        //     {

        //         const int i_off = (idim == 0) ? 1 : 0;
        //         const int j_off = (idim == 1) ? 1 : 0;
        //         const int k_off = (idim == 2) ? 1 : 0;

        //         const amrex::Box& bx = mfi.nodaltilebox(idim);
        //         const auto& enthArr = face_enthalpy[idim].array(mfi);
        //         const auto& picardArr = picardVars.array(mfi);

        //         ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k)
        //         {
        //             enthArr(i,j,k) = 0.5 * (picardArr(i - i_off, j - j_off, k - k_off, AMREX_SPACEDIM+2) +
        //                                     picardArr(i, j, k, AMREX_SPACEDIM+2));
                
        //         });

        //     }
        // }

        // mlabec.setBCoeffs(0, amrex::GetArrOfConstPtrs(face_enthalpy));

        amrex::MLMG mlmg(mlabec);

        if(AMREX_SPACEDIM >= 2)
        {
            //amrex::MLMG::BottomSolver::hypre; // use hypre as the bottom solver
            mlmg.setBottomSolver(amrex::MLMG::BottomSolver::hypre);
        }

        mlmg.setMaxIter(max_iter);
        mlmg.setMaxFmgIter(max_fmg_iter);
        mlmg.setVerbose(verbose);
        mlmg.setBottomVerbose(bottom_verbose);
        
        //construct RHS
        
        for (amrex::MFIter mfi(rhs[amrlev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box& bx = mfi.validbox();
            auto const& rhs_arr = rhs[amrlev].array(mfi);

            const auto dx = geom.CellSizeArray();


            const auto& picardArr = picardVars.array(mfi);
            const auto& consArr = cons.array(mfi);
            const auto& expArr = expCons.array(mfi);

            AMREX_D_TERM
            (
            const auto& enthArrX = face_enthalpy[0].array(mfi);,
            const auto& enthArrY = face_enthalpy[1].array(mfi);,
            const auto& enthArrZ = face_enthalpy[2].array(mfi);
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

         // apply boundary conditions to rhs
        
        rhs[amrlev].FillBoundary(geom.periodicity());
        amrex::FillDomainBoundary(rhs[amrlev], geom, bc);
        AMREX_ASSERT(!rhs[amrlev].contains_nan());

        if(amrlev > 0)
        {
            amrex::Print() << "sol fab before solve : "<< std::endl;
            for (amrex::MFIter mfi(solution[amrlev]); mfi.isValid(); ++mfi)
            {
                const amrex::Box& bx = mfi.validbox();
                const auto& solArr = solution[amrlev].array(mfi);

                ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) 
                {
                    amrex::Print() << solArr(i,j,k) << " ";  
                });
                amrex::Print() << std::endl;
            }
        }
    

        //SOLVING 
        mlmg.solve({&solution[amrlev]}, {&rhs[amrlev]}, tol_rel, tol_abs);

        if(amrlev > 0)
        {
            amrex::Print() << "solution fab: "<< std::endl;
            for (amrex::MFIter mfi(solution[amrlev]); mfi.isValid(); ++mfi)
            {
                const amrex::Box& bx = mfi.validbox();
                const auto& solArr = solution[amrlev].array(mfi);

                ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) 
                {
                    amrex::Print() << solArr(i,j,k) << " ";  
                });
                amrex::Print() << std::endl;
            }
        }
        
    
        // apply boundary conditions to solution
        
        solution[amrlev].FillBoundary(geom.periodicity());
        amrex::FillDomainBoundary(solution[amrlev], geom, bc);
        AMREX_ASSERT(!solution[amrlev].contains_nan());

        amrex::Print() << "at level: " << amrlev << std::endl;
        

        
            
        for (amrex::MFIter mfi(solution[amrlev]); mfi.isValid(); ++mfi)
        {
            const amrex::Box& bx = mfi.validbox();
            const auto& solArr = solution[amrlev].array(mfi);

            const auto& picardArr = picardVars.array(mfi);
            const auto& consArr = cons.array(mfi);
            const auto& expArr = expCons.array(mfi);
        
            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) 
            {
                picardArr(i,j,k,0) = solArr(i,j,k); //updates pressure
                
                AMREX_D_TERM(
                    picardArr(i,j,k,1) = expArr(i,j,k,1) - 0.5 * dt/dx[0] * (solArr(i+1,j,k) - solArr(i-1,j,k));, //updates picardMom x
                    picardArr(i,j,k,2) = expArr(i,j,k,2) - 0.5 * dt/dx[1] * (solArr(i,j+1,k) - solArr(i,j-1,k));,  //updates picardMom y
                    picardArr(i,j,k,3) = expArr(i,j,k,3) - 0.5 * dt/dx[2] * (solArr(i,j,k+1) - solArr(i,j,k-1)); //updates picardMom z
                );

                amrex::Real velSquared = AMREX_D_TERM(expArr(i,j,k,1)/expArr(i,j,k,0) * expArr(i,j,k,1)/expArr(i,j,k,0), 
                                +expArr(i,j,k,2)/expArr(i,j,k,0) * expArr(i,j,k,2)/expArr(i,j,k,0), 
                                +expArr(i,j,k,3)/expArr(i,j,k,0) * expArr(i,j,k,3)/expArr(i,j,k,0));
                
                picardArr(i,j,k,1+AMREX_SPACEDIM) = 0.5 * expArr(i,j,k,0) * fabs(velSquared); //updates picardKE

                picardArr(i,j,k,2+AMREX_SPACEDIM) = Gamma/(Gamma - 1.0) * (picardArr(i,j,k,0) / expArr(i,j,k,0)); //updates picardEnthalpy
            
            });
        }
    

        picardVars.FillBoundary(geom.periodicity());
        amrex::FillDomainBoundary(picardVars, geom, bc);
     
    } // end of picard iterations - All variables updated in loop
}

void picardIterate(const amrex::MultiFab &cons, const amrex::MultiFab &expCons, 
                          amrex::MultiFab &picardVars, amrex::Real Gamma, amrex::Real dt,
                          const amrex::Geometry &geom, const amrex::BoxArray &grids ,const amrex::DistributionMapping &dmap,
                          const amrex::Vector<amrex::BCRec> &bc)
{
    
}


// void ViscousPicardSolver(const amrex::MultiFab &cons, const amrex::MultiFab &expCons, 
//     amrex::MultiFab &picardVars, amrex::Real Gamma, amrex::Real dt,
//     const amrex::Geometry &geom, const amrex::BoxArray &grids ,const amrex::DistributionMapping &dmap,
//     const amrex::Vector<amrex::BCRec> &bc, int finest_level, int amrlev, externalBC externalBCtype)
//     {

//     amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> dx = geom.CellSizeArray();

//     //initialising picard variables
//     initialisePicardVars(cons, expCons, picardVars, Gamma, dt, geom, bc);

//     getCornerGradients(expCons, cornerGradients, );


//     //gradients 
//     Real dudx = 
//     Real dvdy = 
//     Real dudy = 
//     Real dvdx =

    
//     }



