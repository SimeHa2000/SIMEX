
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_PlotFileUtil.H>
#include <cmath>

#include "AmrLevelAdv.H"
#include "Prob.H"
#include "System/Euler.H"

/**
 * Initialize Data on Multifab for 1D Riemann problems
 *
 * \param S_tmp Pointer to Multifab where data is to be initialized.
 * \param geom Pointer to Multifab's geometry data.
 *
 */

using namespace amrex;

void initdata(MultiFab& S_tmp, const Geometry& geom, Real Gamma){

    const GpuArray<Real, AMREX_SPACEDIM> dx = geom.CellSizeArray();
    const GpuArray<Real, AMREX_SPACEDIM> prob_lo = geom.ProbLoArray();
    const GpuArray<Real, AMREX_SPACEDIM> prob_hi = geom.ProbHiArray();

    Real rho0, u0_positive, u0_negative, v0, p0;
    
        ParmParse pp("init");
        pp.get("rho0", rho0);
        pp.get("u0_positive", u0_positive);
        pp.get("u0_negative", u0_negative);
        pp.get("v0", v0);
        pp.get("p0", p0);


        GpuArray<Real,  AmrLevelAdv::NUM_STATE> prims_positive{rho0,
            AMREX_D_DECL(u0_positive, v0, 0),
            p0 };

        GpuArray<Real,  AmrLevelAdv::NUM_STATE> prims_negative{rho0,
            AMREX_D_DECL(u0_negative, v0, 0),
            p0 };

        GpuArray<Real,  AmrLevelAdv::NUM_STATE> consPos = primsToCons(prims_positive, Gamma);
        GpuArray<Real,  AmrLevelAdv::NUM_STATE> consNeg = primsToCons(prims_negative, Gamma);

    for (MFIter mfi(S_tmp); mfi.isValid(); ++mfi)
    {
        const Box& box = mfi.validbox();
        const Array4<Real>& consArr = S_tmp.array(mfi);
        
        // Populate MultiFab data
        ParallelFor(box, [=] ( int i, int j, int k) noexcept
        {
            const Real x_mid = (prob_lo[0] + prob_hi[0]) * 0.5;
            Real x = prob_lo[0] + (i + Real(0.5)) * dx[0];
            Real y = prob_lo[1] + (j + Real(0.5)) * dx[1];

            amrex::Real u0 = 1.0/8.0 * tanh(2*y) + 3.0/8.0;

            
                if (y < 0.0)
                {
                    consArr(i,j,k,0) = rho0;
                    consArr(i,j,k,1) = u0*rho0; // Momentum in x-direction
                    consArr(i,j,k,2) = v0*rho0; // Momentum in y-direction
                    consArr(i,j,k,3) = (p0 / rho0) * (Gamma - 1.0) + 0.5 * (u0 * u0 + v0 * v0); // Energy

                }
                else
                {
                    consArr(i,j,k,0) = rho0;
                    consArr(i,j,k,1) = u0*rho0; // Momentum in x-direction
                    consArr(i,j,k,2) = v0*rho0; // Momentum in y-direction
                    consArr(i,j,k,3) = (p0 / rho0) * (Gamma - 1.0) + 0.5 * (u0 * u0 + v0 * v0); // Energy
                }
            
        });
    }

}

