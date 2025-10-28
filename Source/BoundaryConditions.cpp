#include <AMReX_MultiFab.H>
#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParmParse.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_Extension.H>
#include <AMReX_Math.H>
#include <AMReX_ParmParse.H>
#include <AMReX_PlotFileUtil.H>

#include "BoundaryConditions.H"
#include "AmrLevelAdv.H"
#include "System/Euler.H"

void ApplyDirichletBC_2D(amrex::MultiFab& mf, const amrex::Geometry& geom, amrex::Real bc_value)
{
    const amrex::Box& domain_box = geom.Domain();
    const int ncomp = mf.nComp();


    // for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    // {
    //     const amrex::Box& gbx = amrex::grow(mfi.validbox(), mf.nGrow()); // full box including ghost cells
    //     auto const& fab = mf.array(mfi);

    //     ParallelFor(gbx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n)
    //     {
    //         amrex::IntVect iv(AMREX_D_DECL(i,j,k));

    //         if (!domain_box.contains(iv)) {
    //             fab(i,j,n) = bc_value;
    //         }
    //     });
    // }


    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        const auto& arr = mf.array(mfi);

        const amrex::Box& domain = geom.Domain();

        amrex::ParallelFor(mf[mfi].box(), [=] AMREX_GPU_DEVICE(int i, int j, int k) 
        {
            // only setting cells on the boundary and not inside the domain
            for (int n = 0; n < ncomp; ++n) 
            {
                if (!domain.contains(amrex::IntVect(AMREX_D_DECL(i,j,k)))) 
                {
                    arr(i,j,k,n) = bc_value;
                }
            }
        });
    }
}


void ApplyGreshoBC_2D(amrex::MultiFab& mf, const amrex::Geometry& geom, amrex::Real Gamma)
{
    const amrex::Box& domain_box = geom.Domain();

    amrex::Real rho = 1.0;
    amrex::Real M; // Mach number

    amrex::ParmParse pp("init");
    pp.get("rho", rho);
    pp.get("MachNumber", M);

    amrex::Real p_0 = rho/(Gamma * M * M);

    amrex::Real pressure = p_0 - 2.0 + 4.0*log(2.0);
    amrex::Real E = pressure / (Gamma - 1.0);

    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        const auto& arr = mf.array(mfi);

        const amrex::Box& domain = geom.Domain();

        amrex::ParallelFor(mf[mfi].box(), [=] AMREX_GPU_DEVICE(int i, int j, int k) 
        {
            // only setting cells on the boundary and not inside the domain
            if (!domain.contains(amrex::IntVect(AMREX_D_DECL(i,j,k)))) 
                {
                    arr(i,j,k,0) = 1.0;
                    arr(i,j,k,1) = 0.0;
                    arr(i,j,k,2) = 0.0;
                    arr(i,j,k,3) = E;
                }
            
        });
    }
}

void ApplyGreshoBC_Picard(amrex::MultiFab& mf, const amrex::Geometry& geom, amrex::Real Gamma)
{
    const amrex::Box& domain_box = geom.Domain();

    amrex::Real rho = 1.0;
    amrex::Real M; // Mach number

    amrex::ParmParse pp("init");
    pp.get("rho", rho);
    pp.get("MachNumber", M);

    amrex::Real p_0 = rho/(Gamma * M * M);

    amrex::Real pressure = p_0 - 2.0 + 4.0*log(2.0);
    amrex::Real e = pressure / (Gamma - 1.0);
    amrex::Real enthalpy = pressure + e; // Enthalpy

    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        const auto& arr = mf.array(mfi);

        const amrex::Box& domain = geom.Domain();

        amrex::ParallelFor(mf[mfi].box(), [=] AMREX_GPU_DEVICE(int i, int j, int k) 
        {
            // only setting cells on the boundary and not inside the domain
            if (!domain.contains(amrex::IntVect(AMREX_D_DECL(i,j,k)))) 
            {
                arr(i,j,k,0) = pressure;
                arr(i,j,k,1) = 0.0;
                arr(i,j,k,2) = 0.0;
                arr(i,j,k,3) = 0.0;
                arr(i,j,k,4) = enthalpy; // Enthalpy
            }
            
        });
    }
}
amrex::Real placeholder()
{
    return 1.0;
}

amrex::Real initDelta(amrex::Real y, amrex::Real time)
{
    amrex::Real omega = 0.3147876;
    amrex::Real delta = pow(-10.0, -3) * exp(-0.25*y*y) * (cos(omega*time) + cos(0.5*omega*time - 0.028) + cos(0.25*omega*time + 0.141) + cos(0.125*omega*time + 0.391));
    return delta;
}


// Boundary conditions for the Compressible mixing layer problem
// Inflow instability set on the LHS 
// transmissive boundaries at the edges
void CompressibleMixingLayer_BC(amrex::MultiFab& mf, const amrex::Geometry& geom, amrex::Real Gamma, amrex::Real time)
{

    amrex::Real rho0, v0, p0;

    amrex::ParmParse pp("init");
    pp.get("rho0", rho0);
    pp.get("v0", v0);
    pp.get("p0", p0);

    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> dx = geom.CellSizeArray();
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_lo = geom.ProbLoArray();
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> prob_hi = geom.ProbHiArray();

    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.validbox();
        const auto& arr = mf.array(mfi);
    
        const amrex::Box& domain = geom.Domain();
        const auto dom_lo = amrex::lbound(domain);
        const auto dom_hi = amrex::ubound(domain);
    
        const int lo_x = prob_lo[0];
        const int lo_y = prob_lo[1];

        const int hi_x = prob_hi[0];
        const int hi_y = prob_hi[1];

    
        amrex::ParallelFor(mf[mfi].box(), [=] AMREX_GPU_DEVICE(int i, int j, int k)
        {

            
            if (domain.contains(amrex::IntVect(AMREX_D_DECL(i,j,k)))) return;


            // // Only set Dirichlet on the left boundary
            // if (i < dom_lo.x) // cell just outside domain on LHS
            // {

            //     amrex::Real y = prob_lo[1] + (j + amrex::Real(0.5)) * dx[1];
            //     amrex::Real x = prob_lo[0] + (i + amrex::Real(0.5)) * dx[0];

            //     amrex::Real u0 = (1.0/8.0) * tanh(2*y) + 3.0/8.0;
            
            //     arr(i,j,k,0) = rho0 + 0.05 * delta(y,time);  // Density

            //     arr(i,j,k,1) = (u0 + 1.0 * delta(y,time)) * arr(i,j,k,0); // Momentum in x-direction
            //     arr(i,j,k,2) = (v0 + 0.6 * delta(y,time)) * arr(i,j,k,0); // Momentum in y-direction
        
            //     amrex::Real pressure = p0 + 0.2 * delta(y,time); // Pressure
            //     arr(i,j,k,3) = (pressure / arr(i,j,k,0)) * (Gamma - 1.0) + 0.5 * (arr(i,j,k,1) * arr(i,j,k,1) + arr(i,j,k,2) * arr(i,j,k,2)) / arr(i,j,k,0); //Energy
            // }

            // else 
            // {

            //     amrex::Real y = prob_lo[1] + (j + amrex::Real(0.5)) * dx[1];
            //     amrex::Real x = prob_lo[0] + (i + amrex::Real(0.5)) * dx[0];

            //     // Transmissive: copy from nearest in-domain cell
            //     int ii = amrex::max(lo_x, amrex::min(i, hi_x));
            //     int jj = amrex::max(lo_y, amrex::min(j, hi_y));
                
            //     arr(i,j,k,0) = arr(ii,jj,0,0);


            //     if(y >= 0.0 && x < dom_hi.x)
            //     {
            //         arr(i,j,k,1) = 0.5;
            //     }
            //     else
            //     {
            //         arr(i,j,k,1) = 0.25;
            //     }

            //     arr(i,j,k,2) = arr(ii,jj,0,2);
            //     arr(i,j,k,3) = arr(ii,jj,0,3);
            // }


            amrex::Real y = prob_lo[1] + (j + amrex::Real(0.5)) * dx[1];
            amrex::Real x = prob_lo[0] + (i + amrex::Real(0.5)) * dx[0];

            if (i < dom_lo.x) // cell just outside domain on LHS
            {
                amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> inflowPrims;
                amrex::GpuArray<amrex::Real, AmrLevelAdv::NUM_STATE> inflowCons;

                //Extrapolate rho 
                amrex::Real rhoGiven = rho0 + 0.05 * initDelta(y,time); //Density from paper
                inflowPrims[0] = arr(dom_lo.x,j,k,0);

                //Fix momenetum based on inflow profile
                amrex::Real u0 = (1.0/8.0) * tanh(2*y) + 3.0/8.0;
                inflowPrims[1] = rhoGiven * (u0 + 1.0 * initDelta(y,time)) / inflowPrims[0];
                inflowPrims[2] = rhoGiven * (v0 + 0.6 * initDelta(y,time)) / inflowPrims[0];
        
                //Fix pressure
                amrex::Real pressureGiven = p0 + 0.2 * initDelta(y,time); // Pressure from paper
                amrex::Real entropyGiven = pressureGiven / pow(rhoGiven, Gamma);
                amrex::Real pressureBdry = entropyGiven * pow(inflowPrims[0], Gamma);

                inflowCons = primsToCons(inflowPrims, Gamma);

                arr(i,j,k,0) = inflowCons[0];  // Density
                arr(i,j,k,1) = inflowCons[1]; // Momentum in x-direction
                arr(i,j,k,2) = inflowCons[2]; // Momentum in y-direction
                arr(i,j,k,3) = inflowCons[3]; //Energy
    

            }

            if (i > dom_hi.x)
            {

                arr(i,j,k,0) = arr(dom_hi.x,j,k,0);  // Density
                arr(i,j,k,1) = arr(dom_hi.x,j,k,1); // Momentum in x-direction
                arr(i,j,k,2) = arr(dom_hi.x,j,k,2); // Momentum in y-direction
                arr(i,j,k,3) = arr(dom_hi.x,j,k,3); //Energy
            }

            if(j > dom_hi.y && i > dom_lo.x)
            {
                arr(i,j,k,0) = arr(i,dom_hi.y,k,0);  // Density
                arr(i,j,k,1) = 0.5; // Momentum in x-direction
                arr(i,j,k,2) = arr(i,dom_hi.y,k,2); // Momentum in y-direction
                arr(i,j,k,3) = arr(i,dom_hi.y,k,3); //Energy
            }

            if(j < dom_lo.y && i > dom_lo.x)
            {
                arr(i,j,k,0) = arr(i,dom_lo.y,k,0);  // Density
                arr(i,j,k,1) = 0.25; // Momentum in x-direction
                arr(i,j,k,2) = arr(i,dom_lo.y,k,2); // Momentum in y-direction
                arr(i,j,k,3) = arr(i,dom_lo.y,k,3); //Energy
            }

            // else 
            // {
            //     int ii = amrex::max(lo_x, amrex::min(i, hi_x));
            //     int jj = amrex::max(lo_y, amrex::min(j, hi_y));
                
            //     arr(i,j,k,0) = arr(ii,jj,0,0);


            //     if(y >= 0.0 && x < dom_hi.x)
            //     {
            //         arr(i,j,k,1) = 0.5;
            //     }
            //     else
            //     {
            //         arr(i,j,k,1) = 0.25;
            //     }

            //     arr(i,j,k,2) = arr(ii,jj,0,2);
            //     arr(i,j,k,3) = arr(ii,jj,0,3);


            // }

        });
    }
}
